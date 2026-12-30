from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import Dataset

from .graph import is_catpred_valid_smiles, safe_smiles_to_graph


_DEFAULT_KCAT_TASK = {
    "name": "kcat",
    "smiles_column": "reactant_smiles",
    "target_column": "log10kcat_max",
}


class KineticsDataset(Dataset):
    """读取 CatPred-DB 的 kcat 或 Km 单任务数据。"""

    _shared_pocket_caches: Dict[str, dict] = {}

    def __init__(
        self,
        csv_path: str | Path,
        pocket_json_path: Optional[str | Path],
        cache_dir: str | Path,
        task_config: Optional[dict] = None,
        filter_invalid_smiles: bool = True,
    ):
        self.csv_path = Path(csv_path).expanduser().resolve()
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.pocket_json_path = (
            Path(pocket_json_path).expanduser().resolve()
            if pocket_json_path is not None
            else None
        )

        task_config = dict(_DEFAULT_KCAT_TASK if task_config is None else task_config)
        self.task_name = str(task_config.get("name", "kcat")).lower()
        self.smiles_column = str(task_config["smiles_column"])
        self.target_column = str(task_config["target_column"])

        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Dataset CSV not found: {self.csv_path}")

        with self.csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            required = {
                "sequence",
                "pdbpath",
                self.smiles_column,
                self.target_column,
            }
            missing_columns = sorted(required.difference(fieldnames))
            if missing_columns:
                raise ValueError(
                    f"{self.csv_path} is missing columns required for task "
                    f"'{self.task_name}': {missing_columns}"
                )
            raw_records = list(reader)

        invalid_smiles = 0
        invalid_targets = 0
        records = []
        for row in raw_records:
            smiles = row.get(self.smiles_column)
            if filter_invalid_smiles and not is_catpred_valid_smiles(smiles):
                invalid_smiles += 1
                continue
            try:
                target = float(row[self.target_column])
            except (TypeError, ValueError):
                invalid_targets += 1
                continue
            if not math.isfinite(target):
                invalid_targets += 1
                continue
            records.append(row)

        self.records = records
        self.raw_size = len(raw_records)
        self.invalid_smiles_count = invalid_smiles
        self.invalid_target_count = invalid_targets

        print(
            f"[Dataset:{self.task_name}] {self.csv_path.name}: "
            f"loaded={len(self.records)}/{self.raw_size}, "
            f"invalid_smiles={invalid_smiles}, invalid_target={invalid_targets}"
        )

    def _ensure_cache_loaded(self) -> dict:
        if self.pocket_json_path is None:
            return {}

        cache_key = str(self.pocket_json_path)
        if cache_key not in self._shared_pocket_caches:
            if not self.pocket_json_path.is_file():
                raise FileNotFoundError(
                    f"Pocket weight file not found: {self.pocket_json_path}"
                )
            print(f"[Dataset] Loading pocket weights: {self.pocket_json_path}")
            with self.pocket_json_path.open("r", encoding="utf-8") as handle:
                pocket_cache = json.load(handle)
            # 旧Kcat缓存以旧服务器绝对路径为键；补充basename索引后，
            # Km改写后的本机绝对路径也能复用同一份口袋权重。
            for original_key, weights in list(pocket_cache.items()):
                pocket_cache.setdefault(os.path.basename(original_key), weights)
            self._shared_pocket_caches[cache_key] = pocket_cache
        return self._shared_pocket_caches[cache_key]

    @staticmethod
    def _pdb_filename(record: dict) -> str:
        pdb_path = str(record.get("pdbpath", "")).strip()
        if not pdb_path:
            raise ValueError("Empty pdbpath in dataset record")
        return os.path.basename(pdb_path)

    def cache_path_for_record(self, record: dict) -> Path:
        return self.cache_dir / f"{self._pdb_filename(record)}.pt"

    def missing_cache_filenames(self) -> set[str]:
        return {
            path.name
            for path in (self.cache_path_for_record(row) for row in self.records)
            if not path.is_file()
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        item = self.records[idx]
        smiles = item[self.smiles_column]
        pdb_path = str(item["pdbpath"])
        pdb_filename = self._pdb_filename(item)
        label = float(item[self.target_column])

        cache_path = self.cache_path_for_record(item)
        if not cache_path.is_file():
            raise FileNotFoundError(
                f"ESM cache not found for task '{self.task_name}': {cache_path}. "
                "Run python -m data.preprocessing.precompute_esm first."
            )

        cache_data = torch.load(cache_path, map_location="cpu")
        embedding = cache_data["embedding"].float()
        start = int(cache_data.get("start", 0))
        end = int(cache_data.get("end", max(embedding.size(0) - 2, 0)))

        pocket_cache = self._ensure_cache_loaded()
        raw_weights = pocket_cache.get(pdb_path)
        if raw_weights is None:
            raw_weights = pocket_cache.get(pdb_filename)

        aligned_weights = torch.zeros(embedding.size(0), dtype=torch.float)
        if raw_weights is not None:
            raw_tensor = torch.as_tensor(raw_weights, dtype=torch.float)
            real_end = min(end, raw_tensor.numel())
            if start < real_end:
                cropped = raw_tensor[start:real_end]
                valid_length = min(cropped.numel(), aligned_weights.numel() - 2)
                aligned_weights[1 : 1 + valid_length] = cropped[:valid_length]

        graph = safe_smiles_to_graph(smiles)
        return {
            "embedding": embedding,
            "pocket_weights": aligned_weights,
            "ligand_graph": graph,
            "label": label,
            "has_ligand": graph is not None,
            "pdb_id": pdb_filename,
            "task": self.task_name,
        }


# 兼容旧代码中的类名；新训练入口使用 KineticsDataset。
KcatDataset = KineticsDataset
