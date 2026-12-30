"""kcat/Km 单任务集成训练与最终测试入口。

任务只由 configs/pocketcat.yml 顶部的 ``task`` 控制。脚本使用连续随机种子训练多个
独立子模型，每个子模型只依据验证集 val_mse 选择最佳 checkpoint；全部子模型
完成后，才在测试集上进行一次单模型与均值集成评估。

支持断点续跑与只测试已有集成目录：
    python -m train.train_ensemble
    python -m train.train_ensemble --resume-dir outputs/training/km/ensemble
    python -m train.train_ensemble --test-only outputs/training/km/ensemble
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, TQDMProgressBar
from rdkit import RDLogger
from tqdm import tqdm

from model.esm_encoder import CachedESMEncoder
from data.data_module import KineticsDataModule
from model.pocketcat import KcatModel


RDLogger.DisableLog("rdApp.warning")

# 切换任务只需修改 configs/pocketcat.yml 顶部 task；通常无需改这里。
CONFIG_FILENAME = "configs/pocketcat.yml"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / CONFIG_FILENAME
MODEL_DIR_PATTERN = re.compile(r"model_(\d+)")


def load_config(path: str | Path) -> dict:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def atomic_json_dump(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)


def encoder_from_config(config: dict) -> CachedESMEncoder:
    model_config = config["model"]
    return CachedESMEncoder(
        model_name=model_config["esm"],
        hidden_dim=model_config["hidden_dim"],
        dropout=model_config.get("dropout", 0.1),
        unfreeze_layers=model_config.get("unfreeze_layers", 0),
        freeze_esm_layers=model_config.get("freeze_esm_layers", True),
    )


def calculate_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, float | int]:
    predictions = predictions.double().flatten()
    targets = targets.double().flatten()
    errors = predictions - targets
    mse = torch.mean(errors.square())
    mae = torch.mean(errors.abs())

    target_centered = targets - targets.mean()
    prediction_centered = predictions - predictions.mean()
    ss_total = torch.sum(target_centered.square())
    r2 = 1.0 - torch.sum(errors.square()) / ss_total if ss_total > 0 else torch.tensor(0.0)

    denominator = torch.sqrt(
        torch.sum(target_centered.square()) * torch.sum(prediction_centered.square())
    )
    pcc = (
        torch.sum(target_centered * prediction_centered) / denominator
        if denominator > 0
        else torch.tensor(0.0)
    )
    return {
        "n": int(targets.numel()),
        "mse": float(mse),
        "rmse": math.sqrt(float(mse)),
        "mae": float(mae),
        "r2": float(r2),
        "pcc": float(pcc),
    }


def model_index_from_path(path: Path) -> int:
    match = MODEL_DIR_PATTERN.search(path.parent.name)
    if match is None:
        raise ValueError(f"Cannot infer model index from checkpoint path: {path}")
    return int(match.group(1))


def discover_checkpoints(ensemble_dir: Path) -> list[Path]:
    selected = []
    for model_dir in ensemble_dir.glob("model_*"):
        if not model_dir.is_dir() or MODEL_DIR_PATTERN.fullmatch(model_dir.name) is None:
            continue
        candidates = list(model_dir.glob("best*.ckpt"))
        if candidates:
            # save_top_k=1 正常只有一个；若是中断遗留，则采用最近写入的文件。
            selected.append(max(candidates, key=lambda item: item.stat().st_mtime))
    return sorted(selected, key=model_index_from_path)


def existing_checkpoint(ensemble_dir: Path, model_index: int) -> Path | None:
    # Accept both the new zero-padded model_00 layout and legacy model_0.
    model_dirs = {
        ensemble_dir / f"model_{model_index:02d}",
        ensemble_dir / f"model_{model_index}",
    }
    candidates = [
        checkpoint
        for model_dir in model_dirs
        for checkpoint in model_dir.glob("best*.ckpt")
    ]
    return max(candidates, key=lambda item: item.stat().st_mtime) if candidates else None


def write_manifest(
    path: Path,
    *,
    task_name: str,
    config_path: Path,
    ensemble_size: int,
    base_seed: int,
    checkpoints: Iterable[Path],
    status: str,
) -> None:
    checkpoint_rows = []
    for checkpoint in sorted(checkpoints, key=model_index_from_path):
        index = model_index_from_path(checkpoint)
        checkpoint_rows.append(
            {
                "model_index": index,
                "seed": base_seed + index,
                "checkpoint": str(checkpoint.resolve()),
            }
        )
    atomic_json_dump(
        {
            "status": status,
            "task": task_name,
            "config": str(config_path),
            "ensemble_size": ensemble_size,
            "base_seed": base_seed,
            "aggregation": "arithmetic_mean_on_log10_predictions",
            "completed_models": len(checkpoint_rows),
            "models": checkpoint_rows,
        },
        path,
    )


def make_trainer(config: dict, sub_save_dir: Path, checkpoint_callback: ModelCheckpoint):
    early_stop_config = config["callbacks"]["early_stop"]
    early_stop_callback = EarlyStopping(
        monitor=early_stop_config["monitor"],
        mode=early_stop_config["mode"],
        patience=early_stop_config["patience"],
        min_delta=early_stop_config["min_delta"],
        strict=False,
    )
    trainer_config = config["trainer"]
    return pl.Trainer(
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
            TQDMProgressBar(refresh_rate=50),
        ],
        logger=False,
        enable_progress_bar=True,
        enable_checkpointing=trainer_config.get("enable_checkpointing", True),
        default_root_dir=sub_save_dir,
        num_sanity_val_steps=0,
    )


def train_ensemble(
    config: dict,
    datamodule: KineticsDataModule,
    ensemble_dir: Path,
    ensemble_size: int,
    base_seed: int,
    manifest_path: Path,
    task_name: str,
    config_path: Path,
) -> list[Path]:
    checkpoints = discover_checkpoints(ensemble_dir)
    completed_indices = {model_index_from_path(path) for path in checkpoints}

    for model_index in range(ensemble_size):
        seed = base_seed + model_index
        sub_save_dir = ensemble_dir / f"model_{model_index:02d}"
        previous = existing_checkpoint(ensemble_dir, model_index)
        if previous is not None:
            print(
                f"\n[Model {model_index + 1}/{ensemble_size}] 已存在最佳 checkpoint，"
                f"跳过训练: {previous}"
            )
            if model_index not in completed_indices:
                checkpoints.append(previous)
                completed_indices.add(model_index)
            continue

        print("\n" + "-" * 72)
        print(f"[Model {model_index + 1}/{ensemble_size}] 开始训练 | seed={seed}")
        print(f"子模型目录: {sub_save_dir.resolve()}")
        print("-" * 72)
        pl.seed_everything(seed, workers=True)

        sequence_encoder = encoder_from_config(config)
        model = KcatModel(config, sequence_encoder)
        checkpoint_config = config["checkpoint"]
        checkpoint_callback = ModelCheckpoint(
            dirpath=sub_save_dir,
            filename=(
                f"best-{task_name}-model{model_index:02d}-seed{seed}-"
                "epoch{epoch:02d}-val_mse{val_mse:.4f}"
            ),
            monitor=checkpoint_config["monitor"],
            mode=checkpoint_config["mode"],
            save_top_k=1,
            save_last=False,
            save_weights_only=True,
            auto_insert_metric_name=False,
        )
        trainer = make_trainer(config, sub_save_dir, checkpoint_callback)

        try:
            trainer.fit(model, datamodule=datamodule)
            best_path = Path(checkpoint_callback.best_model_path)
            if not best_path.is_file():
                raise RuntimeError(f"Model {model_index} did not produce a best checkpoint")
            checkpoints.append(best_path)
            completed_indices.add(model_index)
            print(f"[Model {model_index + 1}] 最佳 checkpoint: {best_path}")
            print(f"[Model {model_index + 1}] 最佳 val_mse: {checkpoint_callback.best_model_score}")
            write_manifest(
                manifest_path,
                task_name=task_name,
                config_path=config_path,
                ensemble_size=ensemble_size,
                base_seed=base_seed,
                checkpoints=checkpoints,
                status="training",
            )
        finally:
            del model
            del sequence_encoder
            del trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    checkpoints = discover_checkpoints(ensemble_dir)
    if len(checkpoints) != ensemble_size:
        raise RuntimeError(
            f"Expected {ensemble_size} checkpoints after training, found {len(checkpoints)}"
        )
    write_manifest(
        manifest_path,
        task_name=task_name,
        config_path=config_path,
        ensemble_size=ensemble_size,
        base_seed=base_seed,
        checkpoints=checkpoints,
        status="trained",
    )
    return checkpoints


def predict_one_checkpoint(
    checkpoint: Path,
    config: dict,
    datamodule: KineticsDataModule,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    sequence_encoder = encoder_from_config(config)
    model = KcatModel.load_from_checkpoint(
        str(checkpoint),
        config=config,
        sequence_encoder=sequence_encoder,
        map_location=device,
    )
    model = model.eval().to(device)
    model.freeze()

    predictions = []
    targets = []
    use_bf16 = device.type == "cuda" and "bf16" in str(config["trainer"].get("precision", ""))
    try:
        with torch.inference_mode():
            iterator = tqdm(
                datamodule.test_dataloader(),
                desc=f"Test {checkpoint.parent.name}",
                dynamic_ncols=True,
                leave=False,
            )
            for batch in iterator:
                # 每个 checkpoint 都重新遍历 DataLoader，因此 forward 对 graph.x
                # 的属性替换不会污染下一个子模型的输入。
                # KcatModel.forward assigns to graph.x. Give every forward an
                # independent graph container so neither another model nor a
                # reused loader batch can observe the projected 512-D features.
                model_batch = copy.copy(batch)
                model_batch.graph = copy.copy(batch.graph)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    prediction = model(model_batch)
                predictions.append(prediction.detach().float().cpu())
                targets.append(batch.label.detach().float().cpu())
    finally:
        del model
        del sequence_encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not predictions:
        raise RuntimeError(f"Test dataloader produced no batches for {checkpoint}")
    return torch.cat(predictions), torch.cat(targets)


def write_prediction_csv(
    path: Path,
    predictions: torch.Tensor,
    targets: torch.Tensor,
    seeds: list[int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    model_columns = [f"model_{index:02d}_seed{seed}" for index, seed in enumerate(seeds)]
    ensemble_mean = predictions.mean(dim=1)
    ensemble_std = predictions.std(dim=1, unbiased=False)
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "sample_index",
            "target_log10",
            *model_columns,
            "ensemble_mean_log10",
            "ensemble_std_log10",
            "absolute_error_log10",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(targets.numel()):
            row = {
                "sample_index": index,
                "target_log10": float(targets[index]),
                "ensemble_mean_log10": float(ensemble_mean[index]),
                "ensemble_std_log10": float(ensemble_std[index]),
                "absolute_error_log10": float(abs(ensemble_mean[index] - targets[index])),
            }
            for model_index, column in enumerate(model_columns):
                row[column] = float(predictions[index, model_index])
            writer.writerow(row)
    os.replace(temporary, path)


def test_ensemble(
    config: dict,
    datamodule: KineticsDataModule,
    ensemble_dir: Path,
    checkpoints: list[Path],
    base_seed: int,
    task_name: str,
) -> dict:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 72)
    print(f"开始 {task_name.upper()} 最终集成测试")
    print(f"checkpoint 数量: {len(checkpoints)}")
    print(f"设备: {device}")
    print("=" * 72)

    prediction_columns = []
    reference_targets = None
    individual_rows = []
    for order, checkpoint in enumerate(checkpoints):
        model_index = model_index_from_path(checkpoint)
        seed = base_seed + model_index
        predictions, targets = predict_one_checkpoint(checkpoint, config, datamodule, device)
        if reference_targets is None:
            reference_targets = targets
        elif not torch.equal(reference_targets, targets):
            raise RuntimeError(f"Test row order mismatch while evaluating {checkpoint}")
        prediction_columns.append(predictions)
        metrics = calculate_metrics(predictions, targets)
        individual_rows.append(
            {
                "model_index": model_index,
                "seed": seed,
                "checkpoint": str(checkpoint.resolve()),
                **metrics,
            }
        )
        print(
            f"Model {model_index:02d} seed={seed}: "
            f"R2={metrics['r2']:.4f} MSE={metrics['mse']:.4f} "
            f"MAE={metrics['mae']:.4f} PCC={metrics['pcc']:.4f}"
        )

    assert reference_targets is not None
    prediction_matrix = torch.stack(prediction_columns, dim=1)
    ensemble_predictions = prediction_matrix.mean(dim=1)
    ensemble_metrics = calculate_metrics(ensemble_predictions, reference_targets)
    mean_individual_r2 = sum(row["r2"] for row in individual_rows) / len(individual_rows)
    ensemble_metrics["mean_individual_r2"] = mean_individual_r2
    ensemble_metrics["r2_gain_over_mean_individual"] = (
        ensemble_metrics["r2"] - mean_individual_r2
    )
    ensemble_metrics["ensemble_size"] = len(checkpoints)
    ensemble_metrics["task"] = task_name
    ensemble_metrics["aggregation"] = "arithmetic_mean_on_log10_predictions"

    individual_csv = ensemble_dir / "individual_test_metrics.csv"
    with individual_csv.with_suffix(".csv.tmp").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(individual_rows[0]))
        writer.writeheader()
        writer.writerows(individual_rows)
    os.replace(individual_csv.with_suffix(".csv.tmp"), individual_csv)

    predictions_csv = ensemble_dir / "ensemble_test_predictions.csv"
    seeds = [base_seed + model_index_from_path(path) for path in checkpoints]
    write_prediction_csv(predictions_csv, prediction_matrix, reference_targets, seeds)
    metrics_json = ensemble_dir / "ensemble_test_metrics.json"
    atomic_json_dump(ensemble_metrics, metrics_json)

    print("\n" + "=" * 72)
    print(f"{task_name.upper()} 集成测试完成 | N={ensemble_metrics['n']}")
    print(
        f"R2={ensemble_metrics['r2']:.4f} | MSE={ensemble_metrics['mse']:.4f} | "
        f"RMSE={ensemble_metrics['rmse']:.4f} | MAE={ensemble_metrics['mae']:.4f} | "
        f"PCC={ensemble_metrics['pcc']:.4f}"
    )
    print(f"单模型平均 R2={mean_individual_r2:.4f}")
    print(f"集成 R2 增益={ensemble_metrics['r2_gain_over_mean_individual']:.4f}")
    print(f"总体指标: {metrics_json.resolve()}")
    print(f"单模型指标: {individual_csv.resolve()}")
    print(f"逐样本预测: {predictions_csv.resolve()}")
    print("=" * 72 + "\n")
    return ensemble_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and test a kcat/Km mean ensemble")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--task", choices=("kcat", "km"), default=None,
        help="Optional override; normally edit configs/pocketcat.yml task only.",
    )
    parser.add_argument("--size", type=int, default=None, help="Override config ensemble.size")
    parser.add_argument("--base-seed", type=int, default=None, help="Override config seed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume-dir", type=Path, help="Resume missing models in an existing ensemble directory")
    mode.add_argument("--test-only", type=Path, help="Only test checkpoints in an existing ensemble directory")
    parser.add_argument(
        "--allow-partial-test", action="store_true",
        help="Allow --test-only when checkpoint count is smaller than ensemble.size.",
    )
    parser.add_argument("--check-data", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config = load_config(config_path)
    if args.task is not None:
        config["task"] = args.task
    task_name = str(config.get("task", "kcat")).lower()
    if task_name not in config.get("tasks", {}):
        raise ValueError(f"Unknown task '{task_name}'; available: {sorted(config.get('tasks', {}))}")

    ensemble_config = config.get("ensemble", {})
    ensemble_size = int(args.size if args.size is not None else ensemble_config.get("size", 10))
    base_seed = int(args.base_seed if args.base_seed is not None else config.get("seed", 20))
    if ensemble_size < 1:
        raise ValueError("ensemble size must be at least 1")

    task_config = config["tasks"][task_name]
    use_pocket = config["data"].get("pocket_weights") is not None
    pocket_tag = "pk" if use_pocket else "no_pk"
    suffix = ensemble_config.get(
        "save_name_suffix",
        config.get("experiment", {}).get("save_name_suffix", "DICAN_kcat_km_v1"),
    )

    if args.test_only is not None:
        ensemble_dir = args.test_only.expanduser().resolve()
    elif args.resume_dir is not None:
        ensemble_dir = args.resume_dir.expanduser().resolve()
    else:
        timestamp = datetime.now().strftime("%m%d_%H%M%S")
        experiment_name = (
            f"{timestamp}_Ensemble_{task_name}_{suffix}_n{ensemble_size}_"
            f"seed{base_seed}_{pocket_tag}"
        )
        ensemble_dir = (
            Path(config["checkpoint"]["dirpath"]) / task_name / experiment_name
        ).expanduser().resolve()
    manifest_path = ensemble_dir / "ensemble_manifest.json"

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_task = manifest.get("task")
        if manifest_task is not None and manifest_task != task_name:
            raise ValueError(
                f"Ensemble directory task is '{manifest_task}', but current config task is '{task_name}'"
            )
        # Existing experiment metadata is authoritative unless explicitly
        # overridden on the command line.
        if args.size is None and manifest.get("ensemble_size") is not None:
            ensemble_size = int(manifest["ensemble_size"])
        if args.base_seed is None and manifest.get("base_seed") is not None:
            base_seed = int(manifest["base_seed"])

    print("\n" + "=" * 72)
    print(f"启动 {task_name.upper()} 集成训练与测试")
    print(f"配置文件: {config_path}")
    print(f"集成大小: {ensemble_size}")
    print(f"随机种子: {base_seed} ~ {base_seed + ensemble_size - 1}")
    print(f"训练集: {task_config['train_csv']}")
    print(f"验证集: {task_config['val_csv']}")
    print(f"测试集: {task_config['test_csv']}")
    print(f"输出目录: {ensemble_dir}")
    print("checkpoint 只依据 val_mse；测试集仅在最终集成评估时使用。")
    print("=" * 72 + "\n")

    datamodule = KineticsDataModule(config)
    datamodule.setup(stage="fit")
    asset_report = datamodule.asset_report()
    print(f"数据检查: {asset_report}")
    if args.check_data:
        print("仅检查数据与缓存，不启动训练或测试。")
        return
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    datamodule.assert_assets_ready()

    if args.test_only is not None:
        checkpoints = discover_checkpoints(ensemble_dir)
        if not checkpoints:
            raise FileNotFoundError(f"No best*.ckpt files found under {ensemble_dir}/model_*")
        if len(checkpoints) != ensemble_size and not args.allow_partial_test:
            raise RuntimeError(
                f"Expected ensemble.size={ensemble_size}, found {len(checkpoints)} checkpoints. "
                "Use --allow-partial-test only if a partial ensemble is intentional."
            )
    else:
        checkpoints = train_ensemble(
            config,
            datamodule,
            ensemble_dir,
            ensemble_size,
            base_seed,
            manifest_path,
            task_name,
            config_path,
        )

    test_ensemble(config, datamodule, ensemble_dir, checkpoints, base_seed, task_name)
    write_manifest(
        manifest_path,
        task_name=task_name,
        config_path=config_path,
        ensemble_size=ensemble_size,
        base_seed=base_seed,
        checkpoints=checkpoints,
        status="tested",
    )


if __name__ == "__main__":
    main()
