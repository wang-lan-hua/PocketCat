import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torchmetrics import MeanAbsoluteError, MeanSquaredError, PearsonCorrCoef, SpearmanCorrCoef
from torchmetrics.regression import R2Score
from torch_scatter import scatter

from .structure import Graph
from .common import MLP
from .data.utils import ATOM_FEATURE_DIM 

# =========================================================
# [新增] 1. 协同进化注意力块 (The DICAN Block)
# =========================================================
class CoAttentionBlock(nn.Module):
    """
    DICAN 核心模块
    """
    def __init__(self, hidden_dim, num_heads, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # --- 组件 A: Ligand -> Enzyme ---
        self.norm_l1 = nn.LayerNorm(hidden_dim)
        self.attn_l2e = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=dropout)
        self.norm_l2 = nn.LayerNorm(hidden_dim)
        self.ffn_l = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 4, hidden_dim)
        )
        
        # --- 组件 B: Enzyme -> Ligand ---
        self.norm_e1 = nn.LayerNorm(hidden_dim)
        self.attn_e2l = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=dropout)
        self.norm_e2 = nn.LayerNorm(hidden_dim)
        self.ffn_e = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 4, hidden_dim)
        )
        
        self.dropout = nn.Dropout(dropout)

    # [Debug修改] 新增 return_attn 参数
    def forward(self, x_ligand, x_enzyme, enzyme_padding_mask=None, lig_padding_mask=None, pocket_bias=None, return_attn=False):
        B, N_atom, _ = x_ligand.shape
        _, L_seq, _ = x_enzyme.shape

        # === Step 1: Ligand Stream Update ===
        res_l = x_ligand
        q_l = self.norm_l1(x_ligand)
        k_e = v_e = self.norm_e1(x_enzyme)

        attn_mask = None
        if pocket_bias is not None:
            pb_log = torch.log(pocket_bias.clamp(min=1e-6))
            pb_expanded = pb_log.view(B, 1, 1, L_seq).expand(B, self.num_heads, N_atom, L_seq)
            attn_mask = pb_expanded.reshape(B * self.num_heads, N_atom, L_seq)

        # [Debug修改] 根据 return_attn 决定是否计算权重
        # attn_l2e 返回: (output, attn_weights)
        out_l, attn_l_weights = self.attn_l2e(
            q_l, k_e, v_e,
            key_padding_mask=enzyme_padding_mask,
            attn_mask=attn_mask, 
            need_weights=return_attn # 关键：平时为False节省显存，分析时为True
        )
        
        x_ligand = res_l + self.dropout(out_l)
        x_ligand = x_ligand + self.dropout(self.ffn_l(self.norm_l2(x_ligand)))

        # === Step 2: Enzyme Stream Update ===
        res_e = x_enzyme
        q_e = self.norm_e1(x_enzyme)
        k_l = v_l = self.norm_l1(x_ligand)
        
        out_e, attn_e_weights = self.attn_e2l(
            q_e, k_l, v_l,
            key_padding_mask=lig_padding_mask,
            need_weights=return_attn
        )
        
        x_enzyme = res_e + self.dropout(out_e)
        x_enzyme = x_enzyme + self.dropout(self.ffn_e(self.norm_e2(x_enzyme)))

        if return_attn:
            # 返回: (底物特征, 酶特征, (底物看酶的权重, 酶看底物的权重))
            return x_ligand, x_enzyme, (attn_l_weights, attn_e_weights)
        
        return x_ligand, x_enzyme


# =========================================================
# Aggregator (Header) - 保持不变
# =========================================================
class Aggregator(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, num_layer=2, norm="layer", act_fn="relu"):
        super().__init__()
        self.mlp = MLP(
            in_dim=input_dim,
            out_dim=output_dim,
            hidden_dim=hidden_dim,
            num_layer=num_layer,
            norm=norm,
            act_last=False,
            act_fn=act_fn,
        )

    def forward(self, xs):
        x = torch.cat(xs, dim=-1)
        return self.mlp(x)


# =========================================================
# Kcat Model (Main)
# =========================================================
class KcatModel(pl.LightningModule):
    def __init__(self, config, sequence_encoder):
        super().__init__()
        self.config = config
        self.sequence_encoder = sequence_encoder

        mcfg = config["model"]
        gcfg = mcfg["graph"]
        hcfg = mcfg["header"]

        self.hidden_dim = int(mcfg["hidden_dim"])
        self.dropout_p = float(mcfg.get("dropout", 0.1))
        self.pocket_alpha = float(mcfg.get("pocket_alpha", 1.0))

        # ESM Proj
        self.esm_proj = nn.Sequential(
            nn.Linear(sequence_encoder.embed_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim), nn.GELU(), nn.Dropout(self.dropout_p)
        )

        # Graph Init
        self.atom_embedding = nn.Sequential(
            nn.Linear(ATOM_FEATURE_DIM, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim), nn.ReLU()
        )
        self.graph_net = Graph(gcfg)

        # DICAN Stack
        self.n_co_layers = int(mcfg.get("n_co_layers", 2))
        self.co_attention_stack = nn.ModuleList([
            CoAttentionBlock(
                hidden_dim=self.hidden_dim,
                num_heads=int(mcfg["cross_attention"]["n_head"]),
                dropout=float(mcfg["cross_attention"].get("dropout", 0.0))
            ) for _ in range(self.n_co_layers)
        ])

        self.fusion_norm = nn.LayerNorm(self.hidden_dim * 2)
        self.head = Aggregator(
            input_dim=self.hidden_dim * 2, output_dim=1, hidden_dim=self.hidden_dim,
            num_layer=int(hcfg["num_layers"]), norm=hcfg["norm"], act_fn=hcfg["act_fn"]
        )

        # Metrics
        self.train_mse = MeanSquaredError(); self.val_mse = MeanSquaredError(); self.test_mse = MeanSquaredError()
        self.train_mae = MeanAbsoluteError(); self.val_mae = MeanAbsoluteError(); self.test_mae = MeanAbsoluteError()
        self.train_r2 = R2Score(); self.val_r2 = R2Score(); self.test_r2 = R2Score()
        self.test_pcc = PearsonCorrCoef(); self.test_scc = SpearmanCorrCoef()
        self.save_hyperparameters(ignore=["sequence_encoder"])

    def _infer_has_ligand(self, batch, B, device):
        if hasattr(batch, "has_ligand"): return batch.has_ligand.to(device)
        return torch.ones(B, dtype=torch.bool, device=device)

    # [Debug修改] 增加 return_alphas 参数
    def forward(self, batch, return_alphas=False):
        B = batch.embedding.size(0)
        device = self.device

        # --- 1. 酶特征提取 ---
        embedding = batch.embedding.to(device)
        enzyme_mask = batch.enzyme_padding_mask.to(device)
        
        x_pro = self.sequence_encoder(embedding, padding_mask=enzyme_mask)
        x_pro = self.esm_proj(x_pro) 
        
        epm = enzyme_mask[:, 1:-1]
        L = x_pro.size(1)
        if epm.size(1) > L: epm = epm[:, :L]
        
        # [AdaLN Prep]
        enz_mask_bool = ~epm
        x_pro_global = (x_pro * enz_mask_bool.unsqueeze(-1)).sum(1) / enz_mask_bool.sum(1).clamp(min=1).unsqueeze(-1)
        x_pro_global = x_pro_global.squeeze(1)

        # --- 2. 准备 Pocket Weights ---
        pw_full = batch.pocket_weights.to(device=device, dtype=x_pro.dtype)
        pw = pw_full[:, 1:-1]
        if pw.size(1) > L: pw = pw[:, :L]
        
        # [Debug探针 1] 检查 Mask 逻辑
        # 只在训练初期检查：确保 padding 区域的 pocket weight 确实被 mask 掉了
        # 这能防止模型偷看 padding 里的 0
        if self.training and self.global_step < 5 and batch.has_ligand[0]:
            # 取第一条数据
            check_pw = pw[0]
            check_mask = epm[0] # True 是 pad
            # 如果 pad 区域有非 0 权重 (误差容忍 1e-5)，则报警
            leaked_weight = check_pw[check_mask].sum()
            if leaked_weight > 1e-5:
                print(f"[WARNING] Pocket weights leaking into padding area! Sum: {leaked_weight}")

        pw = pw * self.pocket_alpha

        # --- 3. 底物特征提取 ---
        has_ligand = self._infer_has_ligand(batch, B, device)
        A = int(self.config["data"]["max_substrate_atoms"])
        x_ligand_stream = torch.zeros(B, A, self.hidden_dim, device=device, dtype=x_pro.dtype)
        ligand_padding_mask = torch.ones(B, A, device=device, dtype=torch.bool)

        if has_ligand.any():
            G = batch.graph.to(device)
            G.x = self.atom_embedding(G.x)
            
            """
            # GINE Update (Reverted to standard GINE without context)
            _, (h, b, idx) = self.graph_net(G) 
            """
            # GINE Update with Enzyme Context Injection
            _, (h, b, idx) = self.graph_net(G, enzyme_context=x_pro_global)

            valid_mask = idx < A
            x_ligand_stream[b[valid_mask], idx[valid_mask]] = h[valid_mask]
            ligand_padding_mask[b[valid_mask], idx[valid_mask]] = False

        # --- 4. 迭代协同进化 (DICAN) ---
        curr_enzyme = x_pro
        curr_ligand = x_ligand_stream
        
        # [分析探针] 存储 Attention 权重
        all_attentions = [] 
        
        for layer in self.co_attention_stack:
            if return_alphas:
                # 开启权重返回
                curr_ligand, curr_enzyme, attns = layer(
                    curr_ligand, curr_enzyme,
                    enzyme_padding_mask=epm,
                    lig_padding_mask=ligand_padding_mask,
                    pocket_bias=pw,
                    return_attn=True
                )
                all_attentions.append(attns)
            else:
                curr_ligand, curr_enzyme = layer(
                    curr_ligand, curr_enzyme,
                    enzyme_padding_mask=epm,
                    lig_padding_mask=ligand_padding_mask,
                    pocket_bias=pw,
                    return_attn=False
                )

        # --- 5. 最终融合 ---
        enzyme_final = (curr_enzyme * enz_mask_bool.unsqueeze(-1)).sum(1) / enz_mask_bool.sum(1).clamp(min=1).unsqueeze(-1)
        lig_mask_bool = ~ligand_padding_mask
        ligand_final = (curr_ligand * lig_mask_bool.unsqueeze(-1)).sum(1) / lig_mask_bool.sum(1).clamp(min=1).unsqueeze(-1)

        fusion = torch.cat([enzyme_final, ligand_final], dim=-1)
        output = self.head([self.fusion_norm(fusion)]).squeeze(-1)
        
        if return_alphas:
            return output, all_attentions
        return output

    # -----------------------------------------------------
    # Debug & Steps
    # -----------------------------------------------------
    
    # [Debug探针 2] 梯度监控
    # 在 Optimizer 更新参数之前，检查梯度，防止梯度爆炸/消失
    def on_before_optimizer_step(self, optimizer, optimizer_idx=0): 
        # 每 500 个 step 检查一次，避免刷屏
        if self.global_step % 500 == 0:
            # 检查第一层 CoAttentionBlock 的梯度范数
            # 如果这里的梯度是 0，说明底物和酶的交互断了
            layer0_grad = 0.0
            count = 0
            for name, p in self.co_attention_stack[0].named_parameters():
                if p.grad is not None:
                    layer0_grad += p.grad.norm().item()
                    count += 1
            
            if count > 0:
                avg_grad = layer0_grad / count
                print(f"[Debug] Step {self.global_step} | Layer 0 Avg Grad Norm: {avg_grad:.6f}")
                if avg_grad < 1e-6:
                    print(f"[WARNING] Vanishing Gradient detected at Layer 0!")
                if avg_grad > 10.0:
                    print(f"[WARNING] Exploding Gradient detected at Layer 0!")

    # -----------------------------------------------------
    # Standard Step Logic (保持不变)
    # -----------------------------------------------------
    def training_step(self, batch, _):
        pred = self(batch)
        y = batch.label.to(pred.device)
        loss = F.mse_loss(pred, y)
        self.train_mse(pred, y); self.train_mae(pred, y); self.train_r2.update(pred, y)
        self.log("train_mse", self.train_mse, on_epoch=True, prog_bar=True, batch_size=y.size(0))
        self.log("train_r2", self.train_r2, on_step=False, on_epoch=True, prog_bar=False, batch_size=y.size(0))
        return loss

    def validation_step(self, batch, _):
        pred = self(batch)
        y = batch.label.to(pred.device)
        self.val_mse(pred, y); self.val_mae(pred, y); self.val_r2(pred, y)
        self.log("val_mse", self.val_mse, on_epoch=True, prog_bar=True, batch_size=y.size(0))

    def test_step(self, batch, _):
        pred = self(batch)
        y = batch.label.to(pred.device)
        self.test_mse(pred, y); self.test_mae(pred, y); self.test_r2(pred, y)
        self.test_pcc(pred, y); self.test_scc(pred, y)
        self.log("test_pcc", self.test_pcc, on_epoch=True, prog_bar=True, batch_size=y.size(0))

    def configure_optimizers(self):
        # 保持你原有的 Optimizer 逻辑
        train_cfg = self.config["training"]
        esm_cfg = self.config["model"].get("esm_config", {})
        
        esm_params = [p for n, p in self.named_parameters() if "esm_model" in n and p.requires_grad]
        other_params = [p for n, p in self.named_parameters() if "esm_model" not in n and p.requires_grad]

        base_lr = float(train_cfg["lr"])
        esm_lr = float(esm_cfg.get("esm_lr", base_lr * 0.1))

        optimizer = torch.optim.AdamW([
            {"params": esm_params, "lr": esm_lr},
            {"params": other_params, "lr": base_lr}
        ], weight_decay=train_cfg["weight_decay"])

        if str(train_cfg.get("scheduler", "plateau")).lower() != "plateau":
            raise ValueError("Restored training protocol supports scheduler='plateau' only")

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_mse"}
        }