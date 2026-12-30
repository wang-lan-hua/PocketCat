from __future__ import annotations

from functools import partial
from pathlib import Path

import pytorch_lightning as pl
from torch.utils.data import DataLoader

from .kinetics_dataset import KineticsDataset
from .collate import kcat_collate


class KineticsDataModule(pl.LightningDataModule):
    """一个任务一次训练；任务由 config['task'] 选择。"""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.task_name = str(config.get("task", "kcat")).lower()
        tasks = config.get("tasks", {})
        if self.task_name not in tasks:
            raise ValueError(
                f"Unknown task '{self.task_name}'. Available tasks: {sorted(tasks)}"
            )

        self.task_config = dict(tasks[self.task_name])
        self.task_config["name"] = self.task_name
        data_config = config["data"]

        self.train_csv = Path(self.task_config["train_csv"])
        self.val_csv = Path(self.task_config["val_csv"])
        self.test_csv = Path(self.task_config["test_csv"])
        self.cache_dir = Path(data_config["cache_dir"])
        self.pocket_path = data_config.get("pocket_weights")
        self.batch_size = int(data_config["batch_size"])
        self.num_workers = int(data_config.get("num_workers", 4))
        self.max_substrate_atoms = int(data_config.get("max_substrate_atoms", 280))
        self.pin_memory = bool(data_config.get("pin_memory", True))

        self.train_set = None
        self.val_set = None
        self.test_set = None

    def _make_dataset(self, csv_path: Path) -> KineticsDataset:
        return KineticsDataset(
            csv_path=csv_path,
            pocket_json_path=self.pocket_path,
            cache_dir=self.cache_dir,
            task_config=self.task_config,
            filter_invalid_smiles=True,
        )

    def setup(self, stage=None):
        print(f"[DataModule] task={self.task_name}")
        print(f"[DataModule] train={self.train_csv}")
        print(f"[DataModule] val={self.val_csv}")
        print(f"[DataModule] test={self.test_csv}")
        print(f"[DataModule] esm_cache={self.cache_dir}")

        if self.train_set is None:
            self.train_set = self._make_dataset(self.train_csv)
        if self.val_set is None:
            self.val_set = self._make_dataset(self.val_csv)
        if self.test_set is None:
            self.test_set = self._make_dataset(self.test_csv)

    def asset_report(self) -> dict:
        if self.train_set is None:
            self.setup()
        datasets = {
            "train": self.train_set,
            "val": self.val_set,
            "test": self.test_set,
        }
        per_split = {
            name: {
                "usable_rows": len(dataset),
                "missing_esm_cache": len(dataset.missing_cache_filenames()),
            }
            for name, dataset in datasets.items()
        }
        all_missing = set().union(
            *(dataset.missing_cache_filenames() for dataset in datasets.values())
        )
        return {
            "task": self.task_name,
            "splits": per_split,
            "missing_esm_cache_total": len(all_missing),
            "missing_esm_cache_examples": sorted(all_missing)[:10],
        }

    def assert_assets_ready(self) -> None:
        report = self.asset_report()
        missing = report["missing_esm_cache_total"]
        if missing:
            examples = ", ".join(report["missing_esm_cache_examples"])
            raise RuntimeError(
                f"Task '{self.task_name}' is missing {missing} unique ESM cache files. "
                f"Examples: {examples}. Run: python "
                f"python -m data.preprocessing.precompute_esm --config configs/pocketcat.yml "
                f"--task {self.task_name}"
            )

    def _loader(self, dataset, shuffle: bool):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=partial(
                kcat_collate,
                max_ligand_atoms=self.max_substrate_atoms,
            ),
        )

    def train_dataloader(self):
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_set, shuffle=False)

    def test_dataloader(self):
        return self._loader(self.test_set, shuffle=False)


# 兼容旧引用；新训练入口使用 KineticsDataModule。
KcatDataModule = KineticsDataModule
