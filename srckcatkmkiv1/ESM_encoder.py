# encoder.py

import torch
import torch.nn as nn
from esm import pretrained

# ============================================================================
# 1. 保留原有的 Encoder (作为备份，万一想切回全量训练可以用)
# ============================================================================
class ESMSequenceEncoder(nn.Module):
    """
    通用 ESM Encoder (全量模型模式)
    - 输入：tokens [B, L]
    - 输出：embedding [B, L-2, H]
    """
    def __init__(self, model_name="esm2_t33_650M_UR50D", device="cuda", esm_cfg=None):
        super().__init__()
        
        if esm_cfg is None:
            esm_cfg = {"finetune": False, "unfreeze_layers": 0}
            
        self.device = device
        self.finetune = esm_cfg.get("finetune", False)
        unfreeze_layers = esm_cfg.get("unfreeze_layers", 6)

        esm_model, alphabet = pretrained.load_model_and_alphabet(model_name)
        self.esm_model = esm_model.to(device)
        self.alphabet = alphabet
        
        total_layers = len(self.esm_model.layers)
        self.repr_layer = total_layers
        self.embed_dim = self.esm_model.embed_dim

        # 冻结所有
        for p in self.esm_model.parameters():
            p.requires_grad = False

        # 解冻指定层
        if self.finetune and unfreeze_layers > 0:
            start_layer = max(0, total_layers - unfreeze_layers)
            for i in range(start_layer, total_layers):
                for p in self.esm_model.layers[i].parameters():
                    p.requires_grad = True
            for p in self.esm_model.emb_layer_norm_after.parameters():
                p.requires_grad = True
            print(f"[Encoder] Fine-tuning ON: Unfrozen last {unfreeze_layers} layers.")
        else:
            print("[Encoder] Fine-tuning OFF: ESM weights frozen.")

    def forward(self, tokens: torch.Tensor):
        tokens = tokens.to(self.device)
        if self.finetune:
            out = self.esm_model(tokens, repr_layers=[self.repr_layer])
        else:
            with torch.no_grad():
                out = self.esm_model(tokens, repr_layers=[self.repr_layer])

        rep = out["representations"][self.repr_layer]
        rep = rep[:, 1:-1, :] 
        return rep


# ============================================================================
# 2. 【新增】Cached Encoder (用于你的新流程)
# ============================================================================

import torch
import torch.nn as nn

class CachedESMEncoder(nn.Module):
    """
    【极简全冻结版】配合 Layer 33 缓存使用
    - 既然缓存已经是 ESM 的最终输出 (Layer 33)，这里就不需要加载 ESM 模型了。
    - 这里的逻辑非常简单：输入特征 -> 线性投影 -> 下游任务。
    """
    def __init__(
        self,
        hidden_dim=256,
        dropout=0.1,
        #以此往下是为了兼容 train.py 的传参，避免报错，但在本类中不实际使用
        model_name="esm2_t33_650M_UR50D", 
        unfreeze_layers=0,
        freeze_esm_layers=True, 
    ):
        super().__init__()
        
        print(f"[CachedEncoder] 🚀 FAST MODE: Using pre-computed Layer 33 features.")
        print(f"[CachedEncoder] No ESM model loaded. Pure Linear Projection.")

        # ESM2-650M 的输出维度固定是 1280
        self.input_dim = 1280
        self.embed_dim = hidden_dim

        # 只需要一个投影层把 1280 变成 256
        self.proj = nn.Linear(self.input_dim, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, protein_emb, padding_mask=None):
        """
        protein_emb: [B, L+2, 1280]  <-- 这是你从缓存读出来的
        """
        x = protein_emb

        # 1. 去掉 CLS 和 EOS (从 [B, L+2, D] -> [B, L, D])
        # 你的缓存里保留了首尾token，这里去掉它们只留序列本身
        x = x[:, 1:-1, :]

        # 2. 投影 (1280 -> 256)
        x = self.proj(x)
        x = self.out_norm(x)
        x = self.dropout(x)

        return x