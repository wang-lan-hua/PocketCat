import torch
from torch.nn.utils.rnn import pad_sequence
from .utils import build_graph_batch, SimpleGraph

class Batch:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

def kcat_collate(batch, max_ligand_atoms=280):
    """
    修改后的 Collate Function (适配 Cached Dataset)
    不再进行 tokenization，而是直接对 Tensor 进行 Padding。
    """
    
    # --- 1. 提取数据列表 ---
    # batch[i]["embedding"]      -> [L+2, 1280]
    # batch[i]["pocket_weights"] -> [L+2]
    emb_list = [item["embedding"] for item in batch]
    pw_list = [item["pocket_weights"] for item in batch]

    # --- 2. 动态 Padding (核心) ---
    # pad_sequence 会自动把 batch 里所有 tensor 补齐到【当前 batch 最长】的长度
    # batch_first=True -> [B, Max_L, 1280]
    padded_embedding = pad_sequence(emb_list, batch_first=True, padding_value=0.0)
    
    # [B, Max_L]
    padded_pocket_weights = pad_sequence(pw_list, batch_first=True, padding_value=0.0)

    # --- 3. 生成 Enzyme Padding Mask ---
    # 我们需要告诉模型哪些位置是补上去的 0
    B, Max_L, _ = padded_embedding.shape
    
    # 获取每条数据的真实长度
    lengths = torch.tensor([x.size(0) for x in emb_list])
    
    # 生成 Mask: [B, Max_L]，True 表示是 Padding 区域
    # 原理：如果位置索引 >= 真实长度，就是 Padding
    enzyme_padding_mask = torch.arange(Max_L).expand(B, Max_L) >= lengths.unsqueeze(1)

    # --- 4. Ligand Graphs (保持原逻辑不变) ---
    ligand_graphs = []
    has_ligand_flags = []
    
    for item in batch:
        g = item["ligand_graph"]
        # 注意：这里直接用 item["has_ligand"]，因为 Dataset 里已经处理好了
        has_ligand = item["has_ligand"]

        if g is None:
            # 空图占位符
            g = SimpleGraph(
                x=torch.zeros((1, 1), dtype=torch.float), 
                edge_index=torch.zeros((2, 0), dtype=torch.long),
                edge_attr=torch.zeros((0, 2), dtype=torch.long),
            )
        ligand_graphs.append(g)
        has_ligand_flags.append(has_ligand)

    # 拼成大图 Batch
    graph = build_graph_batch(ligand_graphs, max_atoms=max_ligand_atoms)

    # --- 5. Reaction Padding Mask (保持原逻辑不变) ---
    reaction_padding_mask = []
    for i, has_ligand in enumerate(has_ligand_flags):
        if has_ligand:
            n_atoms = ligand_graphs[i].num_nodes
            n = min(n_atoms, max_ligand_atoms)
        else:
            n = 0
        
        mask = torch.ones(max_ligand_atoms, dtype=torch.bool)
        if n > 0:
            mask[:n] = False 
        reaction_padding_mask.append(mask)

    reaction_padding_mask = torch.stack(reaction_padding_mask)

    # --- 6. 组装 Labels ---
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.float)
    has_ligand_tensor = torch.tensor(has_ligand_flags, dtype=torch.bool)

    return Batch(
        embedding=padded_embedding,               # [B, Dynamic_L, 1280]
        pocket_weights=padded_pocket_weights,     # [B, Dynamic_L]
        enzyme_padding_mask=enzyme_padding_mask,  # [B, Dynamic_L]
        reaction_padding_mask=reaction_padding_mask,
        graph=graph,
        label=labels,
        has_ligand=has_ligand_tensor,
    )