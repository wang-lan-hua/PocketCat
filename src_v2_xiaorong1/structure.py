import torch
import torch.nn as nn
from torch_scatter import scatter
"""
class GINEConvLayer(nn.Module):
    def init(self, hidden_dim):
        super().init()
        self.hidden_dim = hidden_dim
        # 5种键型 * 2种环状态 = 10个组合索引 (0-9)
        self.edge_embedding = nn.Embedding(12, hidden_dim) 

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.eps = nn.Parameter(torch.Tensor([0.0]))

    def forward(self, x, edge_index, edge_attr):
        row, col = edge_index

        # 组合特征：键型 * 2 + 环信息
        combined_idx = edge_attr[:, 0] * 2 + edge_attr[:, 1]
        e_feat = self.edge_embedding(combined_idx) 

        out = torch.relu(x[row] + e_feat)
        out = scatter(out, col, dim=0, dim_size=x.size(0), reduce="sum")

        out = out + (1 + self.eps) * x
        return self.mlp(out)
"""
class GINEConvLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_embedding = nn.Embedding(12, hidden_dim)
        
        # 标准 GIN 的 MLP
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.eps = nn.Parameter(torch.Tensor([0.0]))

        # --- [关键修改] Context 投影层 ---
        # 这一步是为了把酶特征 "翻译" 成和化学键特征同一个语境
        # 比如：把酶的"疏水性"翻译成对"碳-碳键"的影响力
        self.context_proj = nn.Linear(hidden_dim, hidden_dim)
        # 初始化为0，让训练初期不干扰正常的原子交互
        nn.init.zeros_(self.context_proj.weight)
        nn.init.zeros_(self.context_proj.bias)

    def forward(self, x, edge_index, edge_attr, context=None):
        row, col = edge_index
        
        # 1. 准备边特征
        combined_idx = edge_attr[:, 0] * 2 + edge_attr[:, 1]
        e_feat = self.edge_embedding(combined_idx) 
        
        # 2. 准备原子特征
        x_j = x[row] # 邻居(Source)的特征
        
        # --- [核心修改点] 注入酶环境 ---
        # 原始公式: msg = ReLU(x_j + e_feat)
        # 修改公式: msg = ReLU(x_j + e_feat + projected_context)
        
        if context is not None:
            # context 是 [Num_Atoms, Dim]
            # 我们需要把它映射到 [Num_Edges, Dim]
            # row 是源节点索引，表示消息是从 row 发出的
            # context[row] 意味着：我们在计算这条消息时，考虑了源原子所处的环境
            ctx_signal = self.context_proj(context[row])
            
            # 【解释性高光时刻】
            # 在进入 ReLU 之前相加。
            # 这意味着 Context 可以把原本 <0 的信号推到 >0 (激活)，
            # 也可以把原本 >0 的信号压到 <0 (抑制/沉默)。
            # 这就是酶对化学键的"调控"作用。
            out = torch.relu(x_j + e_feat + ctx_signal)
        else:
            out = torch.relu(x_j + e_feat)

        # 3. 聚合 (Aggregation)
        out = scatter(out, col, dim=0, dim_size=x.size(0), reduce="sum")
        
        # 4. 更新 (Update)
        out = self.mlp(out + (1 + self.eps) * x)
        
        return out

class Graph(nn.Module):
    """
    底物图编码器 (Modified for CatPred SOTA Alignment)
    """
    def __init__(self, config):
        super().__init__()
        self.hidden_dim = config.get("hidden_dim", 256)
        num_layers = config.get("num_layers", 4)
        dropout = config.get("dropout", 0.1)

        self.layers = nn.ModuleList([
            GINEConvLayer(self.hidden_dim) for _ in range(num_layers)
        ])
        
        self.norms = nn.ModuleList([
            nn.LayerNorm(self.hidden_dim) for _ in range(num_layers)
        ])
        
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    """
    # 原始 forward
    def forward(self, G):
        x = G.x  # [N, H]
        ei = G.edge_index
        ea = G.edge_attr

        # 保护逻辑：如果没有边（单原子分子）
        if ei.numel() == 0:
            h = self.dropout(self.out_norm(x))
            # 单原子分子也要用 sum (虽然只有一个原子 mean=sum，但逻辑要统一)
            mol_repr = scatter(h, G.batch, dim=0, reduce="sum", dim_size=G.batch.max()+1)
            return mol_repr, (h, G.batch, G.index)

        # 多层卷积更新
        for conv, norm in zip(self.layers, self.norms):
            h_new = conv(x, ei, ea)
            x = norm(x + h_new) 

        h = self.dropout(self.out_norm(x))
        
        mol_repr = scatter(h, G.batch, dim=0, reduce="sum")

        return mol_repr, (h, G.batch, G.index)
    """

    def forward(self, G, enzyme_context=None):
        """
        G: GraphBatch 对象
        enzyme_context: [B, H] 酶的全局特征，用于调制图卷积
        Returns:
            mol_repr: [B, H] (Global Sum Pooling)
            (h, batch, index): 节点级特征
        """
        x = G.x  # [N, H]
        ei = G.edge_index
        ea = G.edge_attr
        batch_idx = G.batch # [N]

        # --- Context Expansion ---
        # 如果提供了 Context，将其扩展到原子级别 [Num_Atoms, H]
        ctx_expanded = None
        if enzyme_context is not None:
            ctx_expanded = enzyme_context[batch_idx]

        # 保护逻辑：如果没有边（单原子分子）
        if ei.numel() == 0:
            h = self.dropout(self.out_norm(x))
            mol_repr = scatter(h, G.batch, dim=0, reduce="sum", dim_size=G.batch.max()+1)
            return mol_repr, (h, G.batch, G.index)

        # 多层卷积更新
        for conv, norm in zip(self.layers, self.norms):
            # 传递 Context 到 GINE 层
            h_new = conv(x, ei, ea, context=ctx_expanded)
            x = norm(x + h_new) 

        h = self.dropout(self.out_norm(x))
        
        mol_repr = scatter(h, G.batch, dim=0, reduce="sum")

        return mol_repr, (h, G.batch, G.index)
