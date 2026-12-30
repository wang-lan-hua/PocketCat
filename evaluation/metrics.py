"""Metrics and paired sequence bootstrap from the server evaluation."""

import math

import numpy as np
from scipy.stats import rankdata

METRICS = ("r2", "rmse", "mae", "pearson", "spearman")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def correlation(x, y):
    x, y = x - x.mean(), y - y.mean()
    denominator = math.sqrt(float(np.dot(x, x)) * float(np.dot(y, y)))
    return float(np.clip(np.dot(x, y) / denominator, -1, 1)) if denominator else np.nan


def metric_values(y, prediction):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    require(y.ndim == prediction.ndim == 1 and len(y) == len(prediction),
            "Metric inputs must be aligned vectors")
    require(np.isfinite(y).all() and np.isfinite(prediction).all(), "Non-finite metric inputs")
    if not len(y):
        return np.full(len(METRICS), np.nan)
    error = y - prediction
    mse = float(np.mean(error ** 2))
    variance = float(np.mean((y - y.mean()) ** 2))
    r2 = 1 - mse / variance if len(y) >= 2 and variance > 0 else np.nan
    pearson = correlation(y, prediction) if len(y) >= 2 else np.nan
    spearman = correlation(rankdata(y), rankdata(prediction)) if len(y) >= 2 else np.nan
    return np.array([r2, math.sqrt(mse), np.abs(error).mean(), pearson, spearman])


def paired_bootstrap(y, base, corrected, sequences, repeats, seed):
    """Resample whole exact-sequence groups; share each draw across both modes."""
    point = np.stack([metric_values(y, base), metric_values(y, corrected)])
    point = np.vstack([point, point[1] - point[0]])
    values = np.full((repeats, 3, len(METRICS)), np.nan)
    unique, inverse = np.unique(np.asarray(sequences, str), return_inverse=True)
    if len(unique) >= 2:
        indices = [np.flatnonzero(inverse == i) for i in range(len(unique))]
        rng = np.random.default_rng(seed)
        for b in range(repeats):
            drawn = rng.integers(0, len(unique), size=len(unique))
            selected = np.concatenate([indices[j] for j in drawn])
            first = metric_values(y[selected], base[selected])
            second = metric_values(y[selected], corrected[selected])
            values[b] = np.stack([first, second, second - first])
    intervals = np.full((3, len(METRICS), 2), np.nan)
    counts = np.isfinite(values).sum(axis=0)
    for mode in range(3):
        for k in range(len(METRICS)):
            samples = values[:, mode, k]
            samples = samples[np.isfinite(samples)]
            if len(samples) >= 2 and np.isfinite(point[mode, k]):
                intervals[mode, k] = np.quantile(samples, [0.025, 0.975])
    return point, intervals, counts
