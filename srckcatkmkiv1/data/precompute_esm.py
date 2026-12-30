from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import torch
import yaml
from esm import pretrained
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configv1.yml"
MAX_ENZYME_LENGTH = 1022
CACHE_LAYER = 33


def load_config(path: Path) -> dict:
    with path.expanduser().resolve().open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def selected_tasks(config: dict, requested_task: str) -> list[str]:
    if requested_task == "all":
        return list(config["tasks"])
    if requested_task not in config["tasks"]:
        raise ValueError(f"Unknown task: {requested_task}")
    return [requested_task]


def collect_records(config: dict, task_names: list[str]):
    records_by_cache_name = {}
    for task_name in task_names:
        task = config["tasks"][task_name]
        for split_name in ("train_csv", "val_csv", "test_csv"):
            csv_path = Path(task[split_name]).expanduser().resolve()
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    pdb_filename = os.path.basename(str(row["pdbpath"]))
                    cache_name = f"{pdb_filename}.pt"
                    sequence = str(row["sequence"]).strip()
                    previous = records_by_cache_name.get(cache_name)
                    if previous is not None and previous["sequence"] != sequence:
                        raise ValueError(
                            f"Cache filename collision with different sequences: {cache_name}"
                        )
                    records_by_cache_name[cache_name] = {
                        "task": task_name,
                        "sequence": sequence,
                        "pdbpath": str(row["pdbpath"]),
                        "pdb_filename": pdb_filename,
                    }
    return records_by_cache_name


def load_pocket_cache(config: dict) -> dict:
    path_value = config["data"].get("pocket_weights")
    if not path_value:
        return {}
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        print(f"[Warning] Pocket cache not found: {path}; using head crops.")
        return {}
    print(f"Loading pocket weights: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cache = json.load(handle)

    # Older Kcat caches used absolute paths from another machine. Add
    # basename aliases in memory so caches survive path rewrites/moves.
    for key, value in list(cache.items()):
        cache.setdefault(os.path.basename(key), value)
    return cache


def pocket_weights_for(record: dict, pocket_cache: dict):
    weights = pocket_cache.get(record["pdbpath"])
    if weights is None:
        weights = pocket_cache.get(record["pdb_filename"])
    return torch.as_tensor(weights) if weights else None


def smart_crop(sequence: str, pocket_weights):
    length = len(sequence)
    start, end = 0, length
    if length > MAX_ENZYME_LENGTH:
        end = MAX_ENZYME_LENGTH
        if pocket_weights is not None and pocket_weights.numel() == length:
            center = int(torch.argmax(pocket_weights).item())
            half = MAX_ENZYME_LENGTH // 2
            start = max(center - half, 0)
            end = start + MAX_ENZYME_LENGTH
            if end > length:
                end = length
                start = length - MAX_ENZYME_LENGTH
    return start, end


def parse_args():
    parser = argparse.ArgumentParser(description="Precompute shared ESM2 caches for Kcat/Km/Ki")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--task", choices=("kcat", "km", "ki", "all"), default="all")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    task_names = selected_tasks(config, args.task)
    cache_dir = Path(config["data"]["cache_dir"]).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    records = collect_records(config, task_names)
    missing_names = sorted(name for name in records if not (cache_dir / name).is_file())
    print(f"Tasks: {task_names}")
    print(f"Unique cache targets: {len(records)}")
    print(f"Existing: {len(records) - len(missing_names)}")
    print(f"Missing: {len(missing_names)}")
    if missing_names:
        print(f"Missing examples: {missing_names[:10]}")
    if args.check_only or not missing_names:
        return

    pocket_cache = load_pocket_cache(config)
    model_name = config["model"]["esm"]
    print(f"Loading ESM model {model_name} on {args.device}")
    model, alphabet = pretrained.load_model_and_alphabet(model_name)
    model = model.eval().to(args.device)
    batch_converter = alphabet.get_batch_converter()

    for cache_name in tqdm(missing_names, unit="seq", dynamic_ncols=True):
        record = records[cache_name]
        sequence = record["sequence"]
        raw_weights = pocket_weights_for(record, pocket_cache)
        start, end = smart_crop(sequence, raw_weights)
        cropped_sequence = sequence[start:end]

        _, _, tokens = batch_converter([("id", cropped_sequence)])
        tokens = tokens.to(args.device)
        with torch.inference_mode():
            output = model(tokens, repr_layers=[CACHE_LAYER])
        embedding = output["representations"][CACHE_LAYER].squeeze(0).cpu().half()

        destination = cache_dir / cache_name
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        torch.save(
            {
                "embedding": embedding,
                "start": start,
                "end": end,
                "length": embedding.size(0),
                "sequence_length": len(sequence),
                "esm_model": model_name,
                "cache_layer": CACHE_LAYER,
            },
            temporary,
        )
        os.replace(temporary, destination)


if __name__ == "__main__":
    main()
