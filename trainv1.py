"""
单随机种子训练入口。

支持 CatPred-DB Kcat、Km、Ki 三个独立单任务；任务由 configv1.yml 的 task 选择：
1. 去掉多模型循环，只使用 config 中的 seed 训练一个模型；
2. 每个 epoch 的验证结束后，使用当前 epoch 权重在完整测试集上推理；
3. 将逐 epoch 测试指标打印到终端并写入 epoch_test_metrics.csv；
4. checkpoint 仍只依据 val_mse 选择，不使用测试指标选择模型。

注意：逐 epoch 查看测试集指标可能造成测试集信息泄漏。论文最终模型和 epoch
选择必须只依据验证集，测试指标仅用于观察，不能据此调参或挑选 checkpoint。
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    TQDMProgressBar,
)
from rdkit import RDLogger
from tqdm import tqdm

from srckcatkmkiv1.ESM_encoder import CachedESMEncoder
from srckcatkmkiv1.data.data_module import KineticsDataModule
from srckcatkmkiv1.model import KcatModel


RDLogger.DisableLog("rdApp.warning")

# 默认配置只在这里指定一次。切换实验配置时，只需要修改这一行；
# 也可以在启动时通过 --config 临时覆盖，无需修改代码。
CONFIG_FILENAME = "configv1.yml"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / CONFIG_FILENAME


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class TestEveryEpochCallback(Callback):
    """在每个验证 epoch 结束后，用当前模型权重运行一次完整测试集。"""

    FIELDNAMES = (
        "epoch",
        "global_step",
        "val_mse",
        "test_size",
        "test_mse",
        "test_rmse",
        "test_mae",
        "test_r2",
        "test_pcc",
    )

    def __init__(self, output_csv: str | Path):
        super().__init__()
        self.output_csv = Path(output_csv)
        self._header_written = False

    @staticmethod
    def _to_float(value) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu())
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _calculate_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        # 使用 float64 汇总，减少全测试集统计时的数值误差。
        predictions = predictions.double()
        targets = targets.double()
        errors = predictions - targets

        mse = torch.mean(errors.square())
        mae = torch.mean(errors.abs())
        target_centered = targets - targets.mean()
        prediction_centered = predictions - predictions.mean()

        ss_total = torch.sum(target_centered.square())
        if ss_total > 0:
            r2 = 1.0 - torch.sum(errors.square()) / ss_total
        else:
            r2 = torch.tensor(float("nan"), dtype=torch.float64)

        pcc_denominator = torch.sqrt(
            torch.sum(target_centered.square())
            * torch.sum(prediction_centered.square())
        )
        if pcc_denominator > 0:
            pcc = torch.sum(target_centered * prediction_centered) / pcc_denominator
        else:
            pcc = torch.tensor(float("nan"), dtype=torch.float64)

        return {
            "test_mse": float(mse),
            "test_rmse": math.sqrt(float(mse)),
            "test_mae": float(mae),
            "test_r2": float(r2),
            "test_pcc": float(pcc),
        }

    def _append_metrics(self, row: dict) -> None:
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.output_csv.exists() or not self._header_written
        if self.output_csv.exists() and self.output_csv.stat().st_size > 0:
            write_header = False

        with self.output_csv.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDNAMES)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        self._header_written = True

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        # num_sanity_val_steps 当前为 0；保留判断以兼容以后修改配置。
        if trainer.sanity_checking:
            return
        if trainer.datamodule is None:
            raise RuntimeError("TestEveryEpochCallback requires a LightningDataModule")

        epoch_number = trainer.current_epoch + 1
        test_loader = trainer.datamodule.test_dataloader()
        was_training = pl_module.training
        predictions = []
        targets = []

        pl_module.eval()
        try:
            with torch.inference_mode():
                iterator = tqdm(
                    test_loader,
                    desc=f"Epoch {epoch_number} Test",
                    dynamic_ncols=True,
                    leave=False,
                    disable=not trainer.is_global_zero,
                )
                for batch in iterator:
                    # KcatModel.forward 会负责将 embedding、mask、pocket weights
                    # 和 graph 移至模型设备。单模型推理不需要 test.py 中的图重置逻辑。
                    prediction = pl_module(batch)
                    predictions.append(prediction.detach().float().cpu())
                    targets.append(batch.label.detach().float().cpu())
        finally:
            pl_module.train(was_training)

        if not predictions:
            raise RuntimeError("The test dataloader produced no batches")

        all_predictions = torch.cat(predictions)
        all_targets = torch.cat(targets)
        metrics = self._calculate_metrics(all_predictions, all_targets)
        val_mse = self._to_float(trainer.callback_metrics.get("val_mse"))

        row = {
            "epoch": epoch_number,
            "global_step": trainer.global_step,
            "val_mse": "" if val_mse is None else val_mse,
            "test_size": all_targets.numel(),
            **metrics,
        }

        if trainer.is_global_zero:
            self._append_metrics(row)
            print(
                "\n"
                + "=" * 72
                + f"\n[Epoch {epoch_number:03d} Test] "
                + f"R2={metrics['test_r2']:.4f} | "
                + f"MSE={metrics['test_mse']:.4f} | "
                + f"RMSE={metrics['test_rmse']:.4f} | "
                + f"MAE={metrics['test_mae']:.4f} | "
                + f"PCC={metrics['test_pcc']:.4f} | N={all_targets.numel()}"
                + f"\nMetrics CSV: {self.output_csv}"
                + "\n"
                + "=" * 72
                + "\n"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one Kcat/Km/Ki model and test after every epoch"
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to the YAML config (default: {CONFIG_FILENAME})",
    )
    parser.add_argument(
        "--task",
        choices=("kcat", "km", "ki"),
        default=None,
        help="Optional task override; default uses config['task']",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional single-seed override; default uses config['seed']",
    )
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Only validate CSV columns and report missing ESM caches",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.task is not None:
        config["task"] = args.task
    task_name = str(config.get("task", "kcat")).lower()
    if task_name not in config.get("tasks", {}):
        raise ValueError(
            f"Unknown task '{task_name}'. Available tasks: "
            f"{sorted(config.get('tasks', {}))}"
        )
    task_config = config["tasks"][task_name]

    seed = int(config["seed"] if args.seed is None else args.seed)
    pl.seed_everything(seed, workers=True)

    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    use_pocket = config["data"].get("pocket_weights") is not None
    pocket_tag = "pk" if use_pocket else "no_pk"
    configured_suffix = config.get("experiment", {}).get(
        "save_name_suffix", "DICAN_kcatkmki_v1"
    )
    experiment_name = (
        f"{timestamp}_Single_{task_name}_{configured_suffix}_seed{seed}_{pocket_tag}"
    )
    save_dir = Path(config["checkpoint"]["dirpath"]) / task_name / experiment_name
    metrics_csv = save_dir / "epoch_test_metrics.csv"

    print("\n" + "=" * 72)
    print(f"启动 {task_name.upper()} 单模型训练（每个 epoch 后测试）")
    print(f"随机种子: {seed}")
    print(f"配置文件: {Path(args.config).resolve()}")
    print(f"任务: {task_name}")
    print(f"分子列: {task_config['smiles_column']}")
    print(f"标签列: {task_config['target_column']}")
    print(f"训练集: {task_config['train_csv']}")
    print(f"验证集: {task_config['val_csv']}")
    print(f"测试集: {task_config['test_csv']}")
    print(f"输出目录: {save_dir.resolve()}")
    print("模型选择依据: val_mse（测试指标不参与 checkpoint 选择）")
    print("=" * 72 + "\n")

    datamodule = KineticsDataModule(config)
    datamodule.setup(stage="fit")
    asset_report = datamodule.asset_report()
    print(f"数据检查: {asset_report}")
    if args.check_data:
        print("仅检查数据与缓存，不启动训练。")
        return
    datamodule.assert_assets_ready()

    model_config = config["model"]
    sequence_encoder = CachedESMEncoder(
        model_name=model_config["esm"],
        hidden_dim=model_config["hidden_dim"],
        dropout=model_config.get("dropout", 0.1),
        unfreeze_layers=model_config.get("unfreeze_layers", 0),
        freeze_esm_layers=model_config.get("freeze_esm_layers", True),
    )
    model = KcatModel(config, sequence_encoder)

    checkpoint_config = config["checkpoint"]
    checkpoint_callback = ModelCheckpoint(
        dirpath=save_dir,
        filename=f"best-{task_name}-epoch{{epoch:02d}}-val_mse{{val_mse:.4f}}",
        monitor=checkpoint_config["monitor"],
        mode=checkpoint_config["mode"],
        save_top_k=1,
        save_last=False,
        save_weights_only=True,
        auto_insert_metric_name=False,
    )

    early_stop_config = config["callbacks"]["early_stop"]
    early_stop_callback = EarlyStopping(
        monitor=early_stop_config["monitor"],
        mode=early_stop_config["mode"],
        patience=early_stop_config["patience"],
        min_delta=early_stop_config["min_delta"],
        strict=False,
    )
    test_every_epoch_callback = TestEveryEpochCallback(metrics_csv)

    trainer_config = config["trainer"]
    trainer = pl.Trainer(
        max_epochs=config["training"]["epochs"],
        accelerator=trainer_config["accelerator"],
        devices=trainer_config["devices"],
        precision=trainer_config["precision"],
        accumulate_grad_batches=trainer_config["accumulate_grad_batches"],
        gradient_clip_val=trainer_config["gradient_clip_val"],
        log_every_n_steps=trainer_config["log_every_n_steps"],
        deterministic=trainer_config["deterministic"],
        callbacks=[
            checkpoint_callback,
            early_stop_callback,
            test_every_epoch_callback,
            TQDMProgressBar(refresh_rate=50),
        ],
        logger=False,
        enable_progress_bar=True,
        default_root_dir=save_dir,
        num_sanity_val_steps=0,
    )

    try:
        trainer.fit(model, datamodule=datamodule)
        print("\n" + "=" * 72)
        print(f"{task_name.upper()} 单模型训练完成")
        print(f"随机种子: {seed}")
        print(f"最佳 checkpoint: {checkpoint_callback.best_model_path}")
        print(f"最佳 val_mse: {checkpoint_callback.best_model_score}")
        print(f"逐 epoch 测试指标: {metrics_csv.resolve()}")
        print("=" * 72 + "\n")
    finally:
        del model
        del sequence_encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
