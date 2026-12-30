"""Train the architecture used by the paper kcat ensemble."""

import argparse
import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, TQDMProgressBar
from datetime import datetime
import os
import gc
from rdkit import RDLogger

# Suppress RDKit Warnings
RDLogger.DisableLog('rdApp.warning')

# 引入项目模块
from model.legacy_pocketcat import KcatModel
from model.esm_encoder import CachedESMEncoder
from data.data_module import KineticsDataModule

def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/kcat_archived.yml")
    args = parser.parse_args()
    config = load_config(args.config)

    # -------------------------
    # 0) 从 Config 读取集成参数
    # -------------------------
    # 如果 config 里没有 ensemble 字段，默认给一个 safe value
    ens_cfg = config.get("ensemble", {"size": 10, "save_name_suffix": "Ensemble"})

    ENSEMBLE_SIZE = ens_cfg["size"]
    BASE_SEED = config["seed"]

    # 生成实验文件夹名称
    timestamp = datetime.now().strftime("%m%d_%H%M")

    # 判断是否使用了 Pocket (用于命名)
    use_pocket = config["data"].get("pocket_weights", None) is not None
    pk_tag = "pk" if use_pocket else "no_pk"

    # 组合名称: e.g., "0110_1230_Ens_V12_pk"
    suffix = ens_cfg.get("save_name_suffix", "Ensemble")
    experiment_name = f"{timestamp}_{suffix}_{pk_tag}"

    # 最终保存的根目录
    base_save_dir = os.path.join(config['checkpoint']['dirpath'], experiment_name)

    print(f"\n{'='*60}")
    print(f"🚀 启动集成训练配置")
    print(f"🎯 集成数量 (Size): {ENSEMBLE_SIZE}")
    print(f"🌱 基础种子 (Base Seed): {BASE_SEED} -> 子模型将使用 {BASE_SEED} ~ {BASE_SEED + ENSEMBLE_SIZE - 1}")
    print(f"❄️  ESM 冻结模式: {config['model'].get('freeze_esm_layers', False)}") # 打印一下状态确认
    print(f"📂 输出目录: {base_save_dir}")
    print(f"{'='*60}\n")

    # -------------------------
    # 1) DataModule (共享)
    # -------------------------
    print(">>> Initializing Shared DataModule...")
    split = {key: value for key, value in config["data"].items() if key.endswith("_csv")}
    split.update(smiles_column="reactant_smiles", target_column="log10kcat_max")
    dm = KineticsDataModule({**config, "task": "kcat", "tasks": {"kcat": split}})

    # -------------------------
    # 2) 循环训练
    # -------------------------
    for i in range(ENSEMBLE_SIZE):
        # A. 确定当前子模型的 Seed
        current_seed = BASE_SEED + i
        model_sub_dir_name = f"model_{i}"

        print(f"\n>>> [Model {i+1}/{ENSEMBLE_SIZE}] Setup | Seed: {current_seed} <<<")

        # B. 设定随机种子 (关键：影响参数初始化 + 数据Shuffle)
        pl.seed_everything(current_seed, workers=True)

        # C. 初始化 Encoder (必须在循环内新建)
        # 【修改重点】这里将 Config 里的参数全部传入
        # -----------------------------------------------------------
        model_cfg = config["model"]

        sequence_encoder = CachedESMEncoder(
            model_name=model_cfg["esm"],
            hidden_dim=model_cfg["hidden_dim"],
            dropout=model_cfg.get("dropout", 0.1),
            # 从 config 读，默认 2 (对应你的 cache layer 30)
            unfreeze_layers=model_cfg.get("unfreeze_layers", 2),
            # 从 config 读，决定是微调还是全冻结
            freeze_esm_layers=model_cfg.get("freeze_esm_layers", False)
        )
        # -----------------------------------------------------------

        # D. 初始化模型 (传入新的 Encoder)
        model = KcatModel(config, sequence_encoder)

        # E. 设置子模型保存路径
        # 结构: checkpoints/ExpName/model_0/
        sub_save_dir = os.path.join(base_save_dir, model_sub_dir_name)

        # 读取 Checkpoint 配置
        ckpt_cfg = config["checkpoint"]
        checkpoint_callback = ModelCheckpoint(
            dirpath=sub_save_dir,
            filename="best-epoch{epoch:02d}-val_mse{val_mse:.4f}",   # 只要 best.ckpt
            monitor=ckpt_cfg["monitor"],
            mode=ckpt_cfg["mode"],
            save_top_k=1,      # 每个子模型只存 1 个最好的
            save_last=False,
            save_weights_only=True,
            auto_insert_metric_name=False
        )

        # 读取 EarlyStopping 配置
        es_cfg = config["callbacks"]["early_stop"]
        early_stop_callback = EarlyStopping(
            monitor=es_cfg["monitor"],
            mode=es_cfg["mode"],
            patience=es_cfg["patience"],
            min_delta=es_cfg["min_delta"],
            strict=False
        )

        # F. 初始化 Trainer
        trainer_cfg = config["trainer"]
        trainer = pl.Trainer(
            max_epochs=config["training"]["epochs"],
            accelerator=trainer_cfg["accelerator"],
            devices=trainer_cfg["devices"],
            precision=trainer_cfg["precision"],
            accumulate_grad_batches=trainer_cfg["accumulate_grad_batches"],
            gradient_clip_val=trainer_cfg["gradient_clip_val"],
            log_every_n_steps=trainer_cfg["log_every_n_steps"],
            # 重要：集成训练需要随机性，这里显式 False，或者不写让其由 seed_everything 控制
            deterministic=trainer_cfg["deterministic"],
            callbacks=[checkpoint_callback, early_stop_callback, TQDMProgressBar(refresh_rate=50)],
            logger=False,  # 这里的 Logger 可以关掉，因为有 10 个模型，log 会很乱
            enable_progress_bar=True,
            default_root_dir=sub_save_dir,
            num_sanity_val_steps=0,
        )

        # G. 开始训练
        print(f"    Starting training for {model_sub_dir_name}...")
        trainer.fit(model, dm)

        # H. 清理资源
        print(f"    Finished. Cleaning up VRAM...")
        del model
        del sequence_encoder
        del trainer
        del checkpoint_callback
        del early_stop_callback

        # 强制 GC
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f"✅ All {ENSEMBLE_SIZE} models trained successfully!")
    print(f"📂 Prediction Directory: {base_save_dir}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
