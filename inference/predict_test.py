"""Run the published PocketCat ensemble on its fixed paper test split."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from data.data_module import KineticsDataModule
from inference.test_support import file_digest, labelled_frame, metrics, predict
from model.residual_correction import TrainFeatures, predict_fitted


def check_digest(path, expected):
    if file_digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def correct_predictions(matrix, test_frame, model_dir, manifest):
    folder = model_dir / "correction"
    for name, expected in manifest["correction_files"].items():
        check_digest(folder / name, expected)
    reference = TrainFeatures.__new__(TrainFeatures)
    reference.__dict__.update(joblib.load(folder / "train_reference.joblib"))
    features = reference.transform(test_frame)
    molecules = test_frame.substrate_smiles.to_numpy()
    y = test_frame.log10km_mean.to_numpy(float)
    result = {"sample_index": np.arange(len(y)), "target_log10": y}
    report = {}
    for index, base in enumerate([*matrix.T, matrix.mean(axis=1)]):
        key = "ensemble" if index == matrix.shape[1] else f"model_{index:02d}"
        corrector = joblib.load(folder / f"{key}_ridge.joblib")
        corrected = predict_fitted(manifest["correction"], corrector, base, features, molecules)
        result[f"{key}_base_log10"] = base
        result[f"{key}_corrected_log10"] = corrected
        report[key] = {"base": metrics(y, base), "corrected": metrics(y, corrected)}
    return pd.DataFrame(result), report


def run(task, config, model_dir, device):
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["task"] != task or len(manifest["models"]) != 10:
        raise ValueError("Expected the published ten-member ensemble for the selected task")
    config["task"] = task
    config["data"]["num_workers"] = config["data"].get("inference_workers", 0)
    module = KineticsDataModule(config)
    for split, digest in manifest["split_sha256"].items():
        check_digest(getattr(module, f"{split}_csv"), digest)
    checkpoints = []
    for record in manifest["models"]:
        path = model_dir / record["file"]
        check_digest(path, record["sha256"])
        checkpoints.append(path)
    test = module._make_dataset(module.test_csv)
    test_frame = labelled_frame(test, module.task_config)
    loader = module._loader(test, shuffle=False)
    matrix = np.column_stack([predict(path, config, loader, device) for path in checkpoints])
    return correct_predictions(matrix, test_frame, model_dir, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("kcat", "km"))
    parser.add_argument("--config", type=Path, default=Path("configs/pocketcat.yml"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Choose an unused output path")
    predictions, report = run(args.task, config, args.checkpoints / args.task, torch.device(args.device))
    reference_path = Path("predictions") / f"{args.task}_test_predictions.csv"
    reference = pd.read_csv(reference_path)
    np.testing.assert_array_equal(predictions.sample_index, reference.sample_index)
    np.testing.assert_allclose(predictions.target_log10, reference.target_log10, rtol=0, atol=1e-10)
    report["archive_comparison"] = {}
    for mode in ("base", "corrected"):
        column = f"ensemble_{mode}_log10"
        difference = predictions[column].to_numpy() - reference[column].to_numpy()
        report["archive_comparison"][mode] = {
            "max_absolute_log10_difference": float(np.abs(difference).max()),
            "mean_absolute_log10_difference": float(np.abs(difference).mean()),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ensemble": report["ensemble"], "archive_comparison": report["archive_comparison"]},
                     indent=2))


if __name__ == "__main__":
    main()
