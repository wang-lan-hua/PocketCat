from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from rdkit import RDLogger
from tqdm import tqdm

from useless.kmtry.optimize import TrainFeatures, fit_predict, predict_fitted
from src_v2_xiaorong1.ESM_encoder import CachedESMEncoder as LegacyCachedESMEncoder
from src_v2_xiaorong1.model import KcatModel as LegacyKcatModel
from srckcatkmkiv1.ESM_encoder import CachedESMEncoder
from srckcatkmkiv1.data.data_module import KineticsDataModule
from srckcatkmkiv1.model import KcatModel


ROOT = Path(__file__).resolve().parent
RDLogger.DisableLog("rdApp.warning")

# 默认配置；批量测试时可用 --task、--ensemble-dir、--config 覆盖。
TASK = "ki"
ENSEMBLE_DIR = "checkpoints/kcatkmkiv1/ki/1027_104803_Ensemble_ki_DICAN_Layer3_kcatkmki_v1_n10_seed20_pk"
CONFIG_PATH = "configv1.yml"

def enable_noatime_cache_reads(cache_dir: str) -> None:
    """Avoid access-time journal writes while reading ESM cache files for tests."""
    cache_path = Path(cache_dir).resolve()
    original_load = torch.load

    def load_with_noatime(file, *args, **kwargs):
        if (
            isinstance(file, (str, os.PathLike))
            and Path(file).parent == cache_path
            and not kwargs.get("mmap", False)
        ):
            try:
                descriptor = os.open(file, os.O_RDONLY | os.O_NOATIME)
            except OSError:
                return original_load(file, *args, **kwargs)
            with os.fdopen(descriptor, "rb") as stream:
                return original_load(stream, *args, **kwargs)
        return original_load(file, *args, **kwargs)

    torch.load = load_with_noatime


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_signature(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns}


def discover_checkpoints(directory: Path) -> list[Path]:
    directory = directory.resolve()
    if directory.is_file():
        if directory.suffix != ".ckpt":
            raise ValueError(f"Not a .ckpt file: {directory}")
        return [directory]
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    model_dirs = [p for p in directory.iterdir()
                  if p.is_dir() and re.fullmatch(r"model_\d+", p.name)]
    if model_dirs:
        model_dirs.sort(key=lambda p: int(p.name.split("_")[1]))
        result = []
        for model_dir in model_dirs:
            found = list(model_dir.glob("best*.ckpt"))
            if len(found) != 1:
                raise ValueError(f"Expected one best checkpoint in {model_dir}; found {len(found)}")
            result.append(found[0].resolve())
        return result
    found = list(directory.glob("*.ckpt"))
    if len(found) == 1:
        return [found[0].resolve()]
    raise ValueError(f"Expected one .ckpt or model_*/best*.ckpt in {directory}; found {len(found)}")


def read_config(path: Path, task: str | None = None) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    task = str(task or config.get("task", "")).lower()
    if task not in config.get("tasks", {}):
        raise ValueError(f"Task {task!r} not configured in {path}")
    config["task"] = task
    return config


def labelled_frame(dataset, task_config: dict) -> pd.DataFrame:
    """Preserve the filtered KineticsDataset order used by the DataLoader."""
    frame = pd.DataFrame(dataset.records)
    return pd.DataFrame({
        "sequence": frame["sequence"].astype(str),
        "substrate_smiles": frame[task_config["smiles_column"]].astype(str),
        "log10km_mean": pd.to_numeric(frame[task_config["target_column"]]).astype(float),
    })


class ReplayLoader:
    """Load evaluation batches once, then replay the unchanged CPU batches per model."""

    def __init__(self, loader):
        self.loader = loader
        self.batches = None

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        if self.batches is None:
            self.batches = list(self.loader)
        return iter(self.batches)


def load_model(checkpoint: Path, config: dict, device: torch.device) -> torch.nn.Module:
    # Lightning saves the original model config in hyper_parameters. Using it
    # prevents silent architecture changes when configv1.yml is later edited.
    # Only metadata is needed here; defer tensor reads to Lightning's actual load.
    raw = torch.load(str(checkpoint), map_location="cpu", weights_only=False, mmap=True)
    saved = raw.get("hyper_parameters", {}).get("config")
    if not isinstance(saved, dict):
        raise ValueError(f"Checkpoint has no saved config: {checkpoint}")
    if "tasks" in saved and "task" in saved:
        if str(saved["task"]).lower() != config["task"]:
            raise ValueError(f"Checkpoint task mismatch: {checkpoint} saved task={saved['task']}")
        saved_data = saved["tasks"][config["task"]]
        checkpoint_family = Path(saved.get("checkpoint", {}).get("dirpath", "")).name
        if checkpoint_family.startswith("kcatkmkiv1_no_"):
            raise ValueError(f"Ablation model not included in this release: {checkpoint_family}")
        model_class = KcatModel
        encoder_class = CachedESMEncoder
    elif "tasks" not in saved and all(
        key in saved.get("data", {}) for key in ("train_csv", "val_csv", "test_csv")
    ):
        if config["task"] != "kcat":
            raise ValueError(f"Legacy checkpoint is Kcat-only, not {config['task']}: {checkpoint}")
        saved_data = saved["data"]
        model_class = LegacyKcatModel
        encoder_class = LegacyCachedESMEncoder
    else:
        raise ValueError(f"Unrecognized checkpoint configuration format: {checkpoint}")
    for split in ("train", "val", "test"):
        key = f"{split}_csv"
        old = Path(saved_data[key]).resolve()
        new = Path(config["tasks"][config["task"]][key]).resolve()
        if old != new:
            raise ValueError(f"Checkpoint {checkpoint} used a different {key}: {old} != {new}")
    if int(saved["data"]["max_substrate_atoms"]) != int(config["data"]["max_substrate_atoms"]):
        raise ValueError(f"max_substrate_atoms mismatch for {checkpoint}")
    del raw
    model_cfg = saved["model"]
    encoder = encoder_class(
        model_name=model_cfg["esm"], hidden_dim=model_cfg["hidden_dim"],
        dropout=model_cfg.get("dropout", 0.1),
        unfreeze_layers=model_cfg.get("unfreeze_layers", 0),
        freeze_esm_layers=model_cfg.get("freeze_esm_layers", True),
    )
    model = model_class.load_from_checkpoint(
        str(checkpoint), config=saved, sequence_encoder=encoder,
        map_location="cpu", strict=True,
    )
    return model.to(device).eval()


def predict(checkpoint: Path, config: dict, loader, device: torch.device) -> np.ndarray:
    model = load_model(checkpoint, config, device)
    values = []
    try:
        with torch.inference_mode():
            for batch in tqdm(
                loader, desc=checkpoint.parent.name, leave=False,
                disable=not sys.stderr.isatty(),
            ):
                # KcatModel.forward replaces graph.x. Isolate the graph object.
                model_batch = copy.copy(batch)
                model_batch.graph = copy.copy(batch.graph)
                prediction = model(model_batch)
                values.append(prediction.detach().float().cpu().numpy().reshape(-1))
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if not values:
        raise RuntimeError(f"Empty DataLoader while predicting {checkpoint}")
    return np.concatenate(values).astype(float)


def metrics(y: np.ndarray, prediction: np.ndarray) -> dict:
    if len(y) != len(prediction) or not np.isfinite(prediction).all():
        raise ValueError("Invalid prediction length or non-finite predictions")
    error = y - prediction
    mse = float(np.mean(error ** 2))
    variance = float(np.mean((y - y.mean()) ** 2))
    return {"n": len(y), "r2": float(1 - mse / variance) if variance else None,
            "mse": mse, "rmse": math.sqrt(mse),
            "mae": float(np.mean(np.abs(error)))}


def saved_test_predictions(directory: Path, checkpoints: list[Path], y: np.ndarray,
                           task: str) -> np.ndarray | None:
    """Reuse the original test inference only after checking its exact provenance."""
    predictions_path = directory / "ensemble_test_predictions.csv"
    ensemble_manifest_path = directory / "ensemble_manifest.json"
    ensemble_metrics_path = directory / "ensemble_test_metrics.json"
    if not all(path.is_file() for path in (
        predictions_path, ensemble_manifest_path, ensemble_metrics_path,
    )):
        return None

    with ensemble_manifest_path.open("r", encoding="utf-8") as handle:
        original_manifest = json.load(handle)
    if original_manifest.get("status") != "tested" or original_manifest.get("task") != task:
        raise ValueError(f"Original ensemble has not completed testing: {directory}")
    original_models = original_manifest.get("models", [])
    if len(original_models) != len(checkpoints):
        raise ValueError(f"Original ensemble checkpoint count differs: {directory}")
    rows_by_checkpoint = {
        str(Path(row["checkpoint"]).resolve()): row for row in original_models
    }
    if set(rows_by_checkpoint) != {str(path.resolve()) for path in checkpoints}:
        raise ValueError(f"Original test predictions are not from these checkpoints: {directory}")

    frame = pd.read_csv(predictions_path)
    if len(frame) != len(y) or not np.array_equal(
        frame["sample_index"].to_numpy(), np.arange(len(y)),
    ):
        raise ValueError(f"Original test prediction rows do not match this dataset: {predictions_path}")
    saved_y = frame["target_log10"].to_numpy(float)
    if not np.allclose(saved_y, y, rtol=0, atol=1e-6):
        raise ValueError(f"Original test targets do not match this dataset: {predictions_path}")

    columns = []
    for checkpoint in checkpoints:
        row = rows_by_checkpoint[str(checkpoint.resolve())]
        column_name = f"model_{int(row['model_index']):02d}_seed{int(row['seed'])}"
        columns.append(frame[column_name].to_numpy(float))
    matrix = np.column_stack(columns)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite original test predictions: {predictions_path}")
    ensemble_mean = matrix.mean(axis=1)
    if not np.allclose(
        ensemble_mean, frame["ensemble_mean_log10"].to_numpy(float),
        rtol=0, atol=1e-5,
    ):
        raise ValueError(f"Original ensemble mean does not match per-model columns: {predictions_path}")
    with ensemble_metrics_path.open("r", encoding="utf-8") as handle:
        original_metrics = json.load(handle)
    if abs(metrics(y, ensemble_mean)["r2"] - float(original_metrics["r2"])) > 1e-4:
        raise ValueError(f"Original ensemble R2 does not match saved predictions: {directory}")
    print(f"复用并核对原始测试预测: {predictions_path}")
    return matrix


def fit(args, config: dict, checkpoints: list[Path], module: KineticsDataModule,
        device: torch.device) -> None:
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}; choose a new directory")
    out.mkdir(parents=True, exist_ok=True)
    train = module._make_dataset(module.train_csv)
    val = module._make_dataset(module.val_csv)
    train_frame = labelled_frame(train, module.task_config)
    val_frame = labelled_frame(val, module.task_config)
    reference = TrainFeatures(train_frame)
    raw = reference.transform(val_frame)
    cats = val_frame.substrate_smiles.to_numpy()
    y = val_frame.log10km_mean.to_numpy(float)
    loader = ReplayLoader(module._loader(val, shuffle=False))
    columns = [predict(path, config, loader, device) for path in checkpoints]
    if any(len(column) != len(y) for column in columns):
        raise RuntimeError("Validation prediction order/length does not match filtered records")
    matrix = np.column_stack(columns)
    spec = {"kind": args.kind, "alpha": args.alpha}
    fitted = {}
    for index, base in enumerate([*matrix.T, matrix.mean(axis=1)]):
        key = f"model_{index:02d}" if index < len(checkpoints) else "ensemble"
        _, artifact = fit_predict(
            spec, base, raw, cats, y, np.arange(len(y)), np.arange(len(y)))
        joblib.dump(artifact, out / f"{key}_ridge.joblib")
        fitted[key] = {"base_validation": metrics(y, base)}
    joblib.dump(reference, out / "train_reference.joblib")
    manifest = {
        "task": args.task, "config": str(args.config.resolve()),
        "checkpoints": [checkpoint_signature(p) for p in checkpoints],
        "train_csv": str(module.train_csv.resolve()),
        "val_csv": str(module.val_csv.resolve()),
        "test_csv": str(module.test_csv.resolve()),
        "train_sha256": file_digest(module.train_csv),
        "val_sha256": file_digest(module.val_csv),
        "spec": spec, "n_train": len(train), "n_val": len(val),
        "fitted": fitted,
        "note": "Base checkpoint selection may already have used val; no test data read during fit.",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Fitted {len(checkpoints)} individual correctors and one ensemble corrector: {out}")


def evaluate(args, config: dict, checkpoints: list[Path], module: KineticsDataModule,
             device: torch.device) -> None:
    out = args.output_dir
    if (out / "test_report.json").exists():
        raise FileExistsError(f"Test already evaluated in {out}; refusing to overwrite")
    with (out / "manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest["task"] != args.task or manifest["checkpoints"] != [checkpoint_signature(p) for p in checkpoints]:
        raise ValueError("Task or checkpoints differ from the fitted manifest")
    if manifest["train_sha256"] != file_digest(module.train_csv) or manifest["val_sha256"] != file_digest(module.val_csv):
        raise ValueError("Train/validation CSV changed since calibration fit")
    if any(str(getattr(module, f"{split}_csv").resolve()) != manifest[f"{split}_csv"]
           for split in ("train", "val", "test")):
        raise ValueError("CSV paths differ from the fitted manifest")
    test = module._make_dataset(module.test_csv)
    test_frame = labelled_frame(test, module.task_config)
    reference = joblib.load(out / "train_reference.joblib")
    raw = reference.transform(test_frame)
    cats = test_frame.substrate_smiles.to_numpy()
    y = test_frame.log10km_mean.to_numpy(float)
    matrix = saved_test_predictions(args.checkpoint_dir, checkpoints, y, args.task)
    if matrix is None:
        loader = ReplayLoader(module._loader(test, shuffle=False))
        columns = [predict(path, config, loader, device) for path in checkpoints]
        if any(len(column) != len(y) for column in columns):
            raise RuntimeError("Test prediction order/length does not match filtered records")
        matrix = np.column_stack(columns)
        prediction_source = "recomputed_from_checkpoints"
    else:
        prediction_source = str(args.checkpoint_dir / "ensemble_test_predictions.csv")
    report = {"task": args.task, "n_test": len(y), "test_sha256": file_digest(module.test_csv),
              "spec": manifest["spec"], "base_prediction_source": prediction_source,
              "results": {}}
    rows = {"sample_index": np.arange(len(y)), "target_log10": y}
    for index, base in enumerate([*matrix.T, matrix.mean(axis=1)]):
        key = f"model_{index:02d}" if index < len(checkpoints) else "ensemble"
        artifact = joblib.load(out / f"{key}_ridge.joblib")
        corrected = predict_fitted(manifest["spec"], artifact, base, raw, cats)
        report["results"][key] = {"base": metrics(y, base), "corrected": metrics(y, corrected)}
        rows[f"{key}_base_log10"] = base
        rows[f"{key}_corrected_log10"] = corrected
        print(f"{key}: R2 {report['results'][key]['base']['r2']:.4f} -> "
              f"{report['results'][key]['corrected']['r2']:.4f}")
    with (out / "test_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(rows)
        writer.writerows(zip(*rows.values()))
    (out / "test_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Test report: {out / 'test_report.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test an ensemble with validation-fitted neighbor residual correction")
    parser.add_argument("--task", choices=("kcat", "km", "ki"), default=TASK)
    parser.add_argument("--ensemble-dir", default=ENSEMBLE_DIR)
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--expected-checkpoints", type=int, default=None)
    parser.add_argument("--noatime-cache", action="store_true",
                        help="Read ESM cache files without updating access time")
    options = parser.parse_args()

    config_path = Path(options.config)
    checkpoint_dir = Path(options.ensemble_dir)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = ROOT / checkpoint_dir
    config = read_config(config_path, task=options.task)
    if options.noatime_cache:
        enable_noatime_cache_reads(config["data"]["cache_dir"])
    task = config["task"]
    output_dir = ROOT / "diagnostics" / "neighbor_residual" / task / checkpoint_dir.stem
    args = SimpleNamespace(task=task, config=config_path, checkpoint_dir=checkpoint_dir,
                           output_dir=output_dir, kind="descriptor_neighbors", alpha=1000.0)
    paths = discover_checkpoints(checkpoint_dir)
    if options.expected_checkpoints is not None and len(paths) != options.expected_checkpoints:
        raise ValueError(
            f"Expected {options.expected_checkpoints} checkpoints in {checkpoint_dir}; found {len(paths)}"
        )
    if any("final90" in str(p).lower() for p in paths):
        raise ValueError("Final90 权重已用原验证集训练，不能再用它拟合独立的残差校正器")
    module = KineticsDataModule(config)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Task={task}, device={device}, checkpoints={len(paths)}")
    print(f"结果目录: {output_dir}")
    if (output_dir / "test_report.json").exists():
        with (output_dir / "manifest.json").open("r", encoding="utf-8") as handle:
            previous = json.load(handle)
        if previous["task"] != task or previous["checkpoints"] != [checkpoint_signature(p) for p in paths]:
            raise ValueError(f"结果目录已有其他模型的结果: {output_dir}")
        print("已有测试结果，请查看该目录的 test_report.json")
        return
    if not (output_dir / "manifest.json").exists():
        fit(args, config, paths, module, device)
    evaluate(args, config, paths, module, device)


if __name__ == "__main__":
    main()
