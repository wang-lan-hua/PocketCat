"""Shared utilities for test-set inference and validation calibration."""

import copy
import gc
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from inference.load_model import load_model


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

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
