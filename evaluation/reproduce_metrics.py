"""Recompute benchmark, OOD and EC metrics from archived predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metrics import METRICS, paired_bootstrap


def sample_group(samples, row):
    if row.analysis == "ec":
        return samples[samples.ec_class.astype(str) == str(row.group)]
    if row.reference == "global":
        return samples
    flag = (f"exact_unseen_{row.reference}" if row.group == "exact_unseen"
            else f"ood_{row.reference}_{int(row.threshold)}")
    return samples[samples[flag].astype(bool)]


def load_samples(root, task, manifest):
    for meta in manifest[task].values():
        path = root / meta["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"Split file differs from the archived split: {path}")
    samples = pd.read_csv(root / f"predictions/{task}_benchmark_predictions.csv")
    archive = pd.read_csv(root / f"predictions/{task}_test_predictions.csv")
    split = pd.read_csv(root / manifest[task]["test"]["path"], keep_default_na=False, low_memory=False)
    excluded = {row["csv_row_index"] for row in manifest[task]["test"]["excluded"]}
    np.testing.assert_array_equal(samples.csv_row_index, [i for i in range(len(split)) if i not in excluded])
    np.testing.assert_array_equal(samples.sample_index, archive.sample_index)
    np.testing.assert_array_equal(samples.sequence, split.iloc[samples.csv_row_index].sequence)
    molecule = "reactant_smiles" if task == "kcat" else "substrate_smiles"
    label = "log10kcat_max" if task == "kcat" else "log10km_mean"
    rows = split.iloc[samples.csv_row_index]
    np.testing.assert_array_equal(samples.smiles, rows[molecule])
    np.testing.assert_allclose(samples.target_log10, rows[label].astype(float), rtol=0, atol=1e-10)
    np.testing.assert_allclose(samples.target_log10, archive.target_log10, atol=1e-10, rtol=0)
    np.testing.assert_allclose(samples.prediction_ours, archive.ensemble_corrected_log10, atol=1e-10, rtol=0)
    return samples


def reproduce(root, output, verify):
    manifest = json.loads((root / "data/splits/manifest.json").read_bytes())
    meta = json.loads((root / "evaluation/archive_metadata.json").read_bytes())
    frames = {task: load_samples(root, task, manifest) for task in ("kcat", "km")}
    output.mkdir(parents=True, exist_ok=True)
    calculated = {}
    for name in ("ood_summary", "ec_summary", "pairwise_vs_ours"):
        archived = pd.read_csv(root / f"evaluation/{name}.csv")
        result = archived.copy()
        for i, row in archived.iterrows():
            pairs = name == "pairwise_vs_ours"
            model = row.baseline if pairs else row.model
            threshold = None if pd.isna(row.threshold) else int(row.threshold)
            key = (row.task, row.analysis, row.reference, row.group, threshold, model)
            if key not in calculated:
                samples = sample_group(frames[row.task], row)
                if len(samples) != row.n or samples.sequence.nunique() != row.unique_enzymes:
                    raise ValueError(f"Group membership differs from archived count: {key}")
                calculated[key] = paired_bootstrap(
                    samples.target_log10.to_numpy(float),
                    samples[f"prediction_{model}"].to_numpy(float),
                    samples.prediction_ours.to_numpy(float),
                    samples.sequence.to_numpy(),
                    meta["bootstrap_repeats"], meta["seed"],
                )
            point, interval, valid = calculated[key]
            mode = 2 if pairs else 0
            for j, metric in enumerate(METRICS):
                result.loc[i, metric] = point[mode, j]
                result.loc[i, f"{metric}_ci_low"] = interval[mode, j, 0]
                result.loc[i, f"{metric}_ci_high"] = interval[mode, j, 1]
                result.loc[i, f"{metric}_bootstrap_valid"] = valid[mode, j]
        if verify:
            columns = [col for col in result if any(col == m or col.startswith(m + "_") for m in METRICS)]
            np.testing.assert_allclose(archived[columns], result[columns], equal_nan=True, rtol=0, atol=1e-9)
        result.to_csv(output / f"{name}.csv", index=False)
        print(f"{name}: {len(result)} rows" + (" verified" if verify else ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--verify", action="store_true", help="Compare every metric and interval with the archive")
    args = parser.parse_args()
    reproduce(Path(__file__).resolve().parents[1], args.output, args.verify)


if __name__ == "__main__":
    main()
