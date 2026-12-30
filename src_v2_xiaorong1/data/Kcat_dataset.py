import csv
import json
import torch
import os
from torch.utils.data import Dataset
from .utils import safe_smiles_to_graph, is_catpred_valid_smiles

class KcatDataset(Dataset):
    _shared_pocket_cache = None

    def __init__(
        self,
        csv_path,
        pocket_json_path,
        cache_dir,  # [新增] 必须传入缓存目录
        filter_invalid_smiles: bool = True,
    ):
    
        self.cache_dir = cache_dir  # [新增] 保存路径

        raw_records = []
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for r in reader:
                raw_records.append(r)

        if filter_invalid_smiles:
            self.records = [r for r in raw_records if is_catpred_valid_smiles(r["reactant_smiles"])]
        else:
            self.records = raw_records

        self.pocket_json_path = pocket_json_path
        
        if KcatDataset._shared_pocket_cache is None:
            print(f"[Dataset] Initializing... Lazy loading will happen at first access.")
        
        print(f"[Dataset] Loaded {len(self.records)} samples.")

    def _ensure_cache_loaded(self):
        """惰性加载：只有在第一次取数据时才加载，且只加载一次"""
        if KcatDataset._shared_pocket_cache is None:
            print(f"[Dataset] Loading massive JSON from {self.pocket_json_path} ...")
            with open(self.pocket_json_path, "r") as f:
                KcatDataset._shared_pocket_cache = json.load(f)
            print("[Dataset] JSON loaded successfully.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        self._ensure_cache_loaded()
        
        item = self.records[idx]
        smi = item["reactant_smiles"]
        pdb = item["pdbpath"]  
        label = float(item["log10kcat_max"])
        pdb_filename = os.path.basename(pdb)

        # -------------------------------------------------------
        # 1. 加载预计算的 ESM Embedding (替换原来的 sequence)
        # -------------------------------------------------------
        cache_path = os.path.join(self.cache_dir, f"{pdb_filename}.pt")
        
        if not os.path.exists(cache_path):
            # 容错：如果找不到缓存，抛出异常或返回 None (建议报错，保证数据完整)
            raise FileNotFoundError(f"Cache not found for: {pdb_filename}")

        cache_data = torch.load(cache_path)
        
        # 你的预处理脚本存的是 half，这里转回 float
        emb = cache_data["embedding"].float()  # [L+2, 1280] (含CLS/EOS)
        start = cache_data["start"]
        end = cache_data["end"]

        # -------------------------------------------------------
        # 2. 加载并对齐 Pocket Weights (核心修改)
        # -------------------------------------------------------
        # 尝试通过完整路径或文件名获取权重
        raw_pw = KcatDataset._shared_pocket_cache.get(pdb, None)
        if raw_pw is None:
             raw_pw = KcatDataset._shared_pocket_cache.get(pdb_filename, None)

        # 目标：构建一个和 emb 等长 [L+2] 的权重向量
        # 规则：index 0 是 CLS (权重0)，index -1 是 EOS (权重0)，中间填 pocket weights
        pw_aligned = torch.zeros(emb.size(0), dtype=torch.float)

        if raw_pw is not None:
            # 拿到原始权重列表
            raw_pw_tensor = torch.tensor(raw_pw, dtype=torch.float)
            
            # 使用预处理时的 start/end 进行截取，保证和 sequence 上下文一致
            # 注意边界保护，防止 raw_pw 长度不够 (虽然 smart_crop 应该保证了)
            real_end = min(end, len(raw_pw_tensor))
            if start < real_end:
                pw_crop = raw_pw_tensor[start:real_end]
                
                # 填入 pw_aligned 的中间部分 (从 index 1 开始)
                # 长度保护：截取长度不能超过容器中间空位的长度
                valid_len = min(len(pw_crop), len(pw_aligned) - 2)
                pw_aligned[1 : 1 + valid_len] = pw_crop[:valid_len]

        # -------------------------------------------------------
        # 3. 构建 Ligand Graph (保持不变)
        # -------------------------------------------------------
        graph = safe_smiles_to_graph(smi)
        has_ligand = graph is not None
        
        return {
            "embedding": emb,             # [L+2, 1280] FloatTensor
            "pocket_weights": pw_aligned, # [L+2] FloatTensor (已对齐)
            "ligand_graph": graph,
            "label": label,
            "has_ligand": has_ligand,
            "pdb_id": pdb_filename # 可选，方便 debug
        }