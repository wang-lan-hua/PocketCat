"""Optional calibration of a freshly trained ensemble using train and validation only."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import torch
import yaml

from data.data_module import KineticsDataModule
from inference.test_support import ReplayLoader, file_digest, labelled_frame, metrics, predict
from model.residual_correction import TrainFeatures, fit_predict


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
    joblib.dump(vars(reference), out / "train_reference.joblib")
    manifest = {
        "task": args.task, "config": str(args.config.resolve()),
        "checkpoints": [{"file": p.name, "sha256": file_digest(p)} for p in checkpoints],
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("kcat", "km"))
    parser.add_argument("--config", type=Path, default=Path("configs/pocketcat.yml"))
    parser.add_argument("--ensemble-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config["task"] = args.task
    checkpoints = sorted(args.ensemble_dir.glob("model_*/best*.ckpt"),
                         key=lambda path: int(path.parent.name.rsplit("_", 1)[-1]))
    if not checkpoints or any("final90" in str(p).lower() for p in checkpoints):
        parser.error("Provide validation-selected model checkpoints from a standard split")
    options = SimpleNamespace(**vars(args), kind="descriptor_neighbors", alpha=1000.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fit(options, config, checkpoints, KineticsDataModule(config), device)


if __name__ == "__main__":
    main()
