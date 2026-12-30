# datamodule.py

import pytorch_lightning as pl
from torch.utils.data import DataLoader

# 引入修改后的 Dataset 和 Collate
from .Kcat_dataset import KcatDataset 
from .collate_fn import kcat_collate  


class KcatDataModule(pl.LightningDataModule):
    # 注意：不再需要 esm_alphabet 参数了
    def __init__(self, config):
        super().__init__()

        data_cfg = config["data"]

        self.train_csv = data_cfg["train_csv"]
        self.val_csv   = data_cfg["val_csv"]
        self.test_csv  = data_cfg["test_csv"]
        
        # [新增] 读取缓存目录
        self.cache_dir = data_cfg.get("cache_dir", "/root/ezs/kcat_pre/dataset/esm_cache_layer30")
        
        self.pocket_path = data_cfg.get("pocket_weights", None)

        self.batch_size = data_cfg["batch_size"]
        self.num_workers = data_cfg.get("num_workers", 4)

    def setup(self, stage=None):
        print(f"Loading train CSV: {self.train_csv}")
        print(f"Loading val CSV:   {self.val_csv}")
        print(f"Loading test CSV:  {self.test_csv}")
        print(f"Using Cache Dir:   {self.cache_dir}")

        # [修改] 传入 cache_dir
        self.train_set = KcatDataset(self.train_csv, self.pocket_path, self.cache_dir)
        self.val_set   = KcatDataset(self.val_csv,   self.pocket_path, self.cache_dir)
        self.test_set  = KcatDataset(self.test_csv,  self.pocket_path, self.cache_dir)

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            # [修改] 直接使用 kcat_collate，不需要 lambda 包装了
            collate_fn=kcat_collate, 
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=kcat_collate,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=kcat_collate,
        )