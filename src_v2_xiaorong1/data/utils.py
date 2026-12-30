import importlib.util
from typing import List, Optional
import torch
from rdkit import Chem
from rdkit.Chem import rdchem

# =============================================================================
# 1. 定义原子特征的允许值 (参考 CatPred/Chemprop 标准)
# =============================================================================
# 常见原子类型
ATOM_LIST = [
    'C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe',
    'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co',
    'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr',
    'Cr', 'Pt', 'Hg', 'Pb', 'Unknown'
]
# 杂化类型 
HYBRIDIZATION_LIST = [
    Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2, Chem.rdchem.HybridizationType.S,
    "Other"
]
# 手性标签 
CHIRALITY_LIST = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    "Other"
]
# 形式电荷 (Formal Charge)
CHARGE_LIST = [-3, -2, -1, 0, 1, 2, 3, "Other"]
# 连接数 (Degree/Number of Bonds) 
DEGREE_LIST = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "Other"]
# 氢原子数量 
NUM_H_LIST = [0, 1, 2, 3, 4, 5, 6, 7, 8, "Other"]

# 键型定义
BOND_TYPES = {
    Chem.rdchem.BondType.SINGLE: 1,
    Chem.rdchem.BondType.DOUBLE: 2,
    Chem.rdchem.BondType.TRIPLE: 3,
    Chem.rdchem.BondType.AROMATIC: 4
}

# 计算特征总维度 (用于 model.py 初始化 Linear 层)
ATOM_FEATURE_DIM = (
    len(ATOM_LIST) + 
    len(DEGREE_LIST) + 
    len(CHARGE_LIST) + 
    len(HYBRIDIZATION_LIST) + 
    1 + # Aromaticity (Boolean treated as float)
    1 + # Mass (Scaled float)
    len(NUM_H_LIST) + 
    len(CHIRALITY_LIST)
)

# =============================================================================
# 2. 辅助函数
# =============================================================================
def one_hot_encoding(value, choices):
    """创建一个 One-Hot 向量"""
    encoding = [0] * (len(choices))
    index = choices.index(value) if value in choices else choices.index("Unknown") if "Unknown" in choices else len(choices) - 1
    encoding[index] = 1
    return encoding

def get_atom_features(atom):
    """提取 CatPred 所需的所有原子特征"""
    features = []
    
    # 1. Atomic Number / Symbol
    features += one_hot_encoding(atom.GetSymbol(), ATOM_LIST)
    
    # 2. Number of Bonds (Degree)
    features += one_hot_encoding(atom.GetDegree(), DEGREE_LIST)
    
    # 3. Formal Charge
    features += one_hot_encoding(atom.GetFormalCharge(), CHARGE_LIST)
    
    # 4. Hybridization
    features += one_hot_encoding(atom.GetHybridization(), HYBRIDIZATION_LIST)
    
    # 5. Aromaticity (Boolean -> [0/1])
    features += [1 if atom.GetIsAromatic() else 0]
    
    # 6. Atomic Mass (Scaled by 100 to keep roughly in 0-1 range)
    features += [atom.GetMass() * 0.01]
    
    # 7. Number of Hydrogens
    features += one_hot_encoding(atom.GetTotalNumHs(), NUM_H_LIST)
    
    # 8. Chirality (Chiral Tag)
    try:
        features += one_hot_encoding(atom.GetChiralTag(), CHIRALITY_LIST)
    except:
        features += one_hot_encoding("Other", CHIRALITY_LIST)

    return features

# =============================================================================
# 3. 核心转换函数
# =============================================================================
def _rdkit_available() -> bool:
    return importlib.util.find_spec("rdkit") is not None

class SimpleGraph:
    """带边特征的小分子图结构"""
    def __init__(self, 
                 x: torch.Tensor,   # [N, ATOM_FEATURE_DIM] FloatTensor
                 edge_index: torch.Tensor, 
                 edge_attr: torch.Tensor):
        self.x = x 
        self.edge_index = edge_index 
        self.edge_attr = edge_attr 

    @property
    def num_nodes(self):
        return self.x.size(0)

class GraphBatch:
    """用于 DataModule 输出的批处理容器"""
    def __init__(self, x, edge_index, batch, index, edge_attr):
        self.x = x
        self.edge_index = edge_index
        self.batch = batch
        self.index = index
        self.edge_attr = edge_attr

    def to(self, device):
        self.x = self.x.to(device)
        self.edge_index = self.edge_index.to(device)
        self.batch = self.batch.to(device)
        self.index = self.index.to(device)
        self.edge_attr = self.edge_attr.to(device)
        return self

def safe_smiles_to_graph(smiles: str) -> Optional[SimpleGraph]:
    """将 SMILES 转换为包含丰富原子特征的图"""
    if not smiles or not isinstance(smiles, str) or len(smiles.strip()) == 0:
        return None

    if not _rdkit_available():
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    # 1. 原子特征抽取 (Rich Features)
    atom_features_list = []
    for atom in mol.GetAtoms():
        feats = get_atom_features(atom)
        atom_features_list.append(feats)
    
    # 转为 FloatTensor [N, Feature_Dim]
    x = torch.tensor(atom_features_list, dtype=torch.float)

    # 2. 化学键特征抽取
    edges = []
    edge_attrs = []
    
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        
        # 特征定义：[键型ID, 是否在环中]
        b_type = BOND_TYPES.get(bond.GetBondType(), 0)
        in_ring = 1 if bond.IsInRing() else 0
        attr = [b_type, in_ring]

        # 无向图
        edges.append((i, j))
        edge_attrs.append(attr)
        edges.append((j, i))
        edge_attrs.append(attr)

    if len(edges) > 0:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 2), dtype=torch.long)

    return SimpleGraph(x, edge_index, edge_attr)

def build_graph_batch(graph_list: List[SimpleGraph], max_atoms: int = 280) -> GraphBatch:
    """将 SimpleGraph 列表拼装为大图批次"""
    xs, eis, eats, batches, indices = [], [], [], [], []
    offset = 0

    for i, g in enumerate(graph_list):
        n = min(g.num_nodes, max_atoms)
        
        # 修改点：这里直接取 g.x (FloatTensor)
        xs.append(g.x[:n]) 
        batches.append(torch.full((n,), i, dtype=torch.long))
        indices.append(torch.arange(n))

        ei = g.edge_index
        ea = g.edge_attr
        if ei.numel() > 0:
            mask = (ei[0] < n) & (ei[1] < n)
            ei_filtered = ei[:, mask] + offset
            ea_filtered = ea[mask]
            
            eis.append(ei_filtered)
            eats.append(ea_filtered)

        offset += n

    if len(xs) == 0:
        # 空 Batch 处理，注意维度，直接使用全局变量 ATOM_FEATURE_DIM
        return GraphBatch(
            x=torch.zeros((1, ATOM_FEATURE_DIM), dtype=torch.float), # Float
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            batch=torch.zeros((1,), dtype=torch.long),
            index=torch.zeros((1,), dtype=torch.long),
            edge_attr=torch.zeros((0, 2), dtype=torch.long)
        )

    return GraphBatch(
        x=torch.cat(xs, dim=0), # FloatTensor [Total_N, Dim]
        edge_index=torch.cat(eis, dim=1) if eis else torch.zeros((2, 0), dtype=torch.long),
        batch=torch.cat(batches, dim=0),
        index=torch.cat(indices, dim=0),
        edge_attr=torch.cat(eats, dim=0) if eats else torch.zeros((0, 2), dtype=torch.long)
    )

def pad_pocket_weights(weights: torch.Tensor, L: int) -> torch.Tensor:
    """对 Pocket 权重进行 Padding/Truncate 并归一化"""
    if weights.numel() >= L:
        w = weights[:L]
    else:
        pad = torch.zeros(L - weights.numel(), device=weights.device)
        w = torch.cat([weights, pad])
    
    # 平滑归一化防止除零
    w = w + 1e-8
    return w / w.sum()

def is_catpred_valid_smiles(smi: str) -> bool:
    """
    CatPred-style SMILES filtering:
    1. non-empty
    2. RDKit-parsable
    3. at least one heavy atom
    """
    if smi is None:
        return False

    smi = smi.strip()
    if smi == "" or smi.lower() == "nan":
        return False

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False

    if mol.GetNumHeavyAtoms() <= 0:
        return False

    return True