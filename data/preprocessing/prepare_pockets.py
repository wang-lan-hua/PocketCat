from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/pocketcat.yml"
DEFAULT_P2RANK = PROJECT_ROOT / "tools" / "p2rank" / "prank"


def load_config(path: Path) -> dict:
    with path.expanduser().resolve().open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def collect_records(config: dict, task_names: list[str]) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for task_name in task_names:
        task = config["tasks"][task_name]
        for split_key in ("train_csv", "val_csv", "test_csv"):
            with Path(task[split_key]).open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    path = (Path(config["data"]["pdb_dir"]) / Path(row["pdbpath"]).name).resolve()
                    name = path.name
                    sequence = str(row["sequence"]).strip()
                    previous = records.get(name)
                    if previous is not None and previous["sequence"] != sequence:
                        raise ValueError(f"Structure filename collision: {name}")
                    records[name] = {"path": str(path), "sequence": sequence, "task": task_name}
    return records


def load_cache(path: Path) -> tuple[dict, dict]:
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            cache = json.load(handle)
    else:
        cache = {}
    by_basename = {}
    for key, value in cache.items():
        by_basename.setdefault(os.path.basename(key), value)
    return cache, by_basename


def load_probabilities(path: Path, sequence_length: int) -> list[float]:
    values = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, skipinitialspace=True)
        fields = {name.strip(): name for name in (reader.fieldnames or [])}
        probability_field = fields.get("probability")
        if probability_field is None:
            raise ValueError("probability column missing")
        for row in reader:
            values.append(float(row[probability_field].strip()))
    if not values:
        raise ValueError("empty probability column")
    minimum, maximum = min(values), max(values)
    denominator = maximum - minimum + 1e-6
    values = [(value - minimum) / denominator for value in values]
    if len(values) >= sequence_length:
        return values[:sequence_length]
    return values + [0.0] * (sequence_length - len(values))


def atomic_json_dump(payload, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def parse_args():
    parser = argparse.ArgumentParser(description="Incrementally generate P2Rank pocket weights")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tasks", nargs="+", choices=("kcat", "km"), default=["kcat", "km"])
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--p2rank", type=Path, default=DEFAULT_P2RANK)
    parser.add_argument("--skip-run", action="store_true", help="Only merge existing P2Rank residue outputs")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    records = collect_records(config, args.tasks)
    cache_path = Path(config["data"]["pocket_weights"]).expanduser().resolve()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir = cache_path.parent / "p2rank_output"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache, by_basename = load_cache(cache_path)

    missing_cache = {name: record for name, record in records.items() if name not in by_basename}
    ready = {name: record for name, record in missing_cache.items() if Path(record["path"]).is_file()}
    missing_structure = sorted(set(missing_cache) - set(ready))
    existing_outputs = {
        name for name in ready
        if (output_dir / f"{name}_residues.csv").is_file()
    }
    need_run = sorted(set(ready) - existing_outputs)

    print(f"Tasks: {args.tasks}", flush=True)
    print(f"Unique targets: {len(records)}", flush=True)
    print(f"Already cached: {len(records) - len(missing_cache)}", flush=True)
    print(f"Missing pocket cache: {len(missing_cache)}", flush=True)
    print(f"Structures ready now: {len(ready)}", flush=True)
    print(f"Reusable P2Rank outputs: {len(existing_outputs)}", flush=True)
    print(f"P2Rank runs needed now: {len(need_run)}", flush=True)
    print(f"Waiting for structures: {len(missing_structure)}", flush=True)
    if args.check_only:
        return

    dataset_file = cache_path.parent / "missing_structures.ds"
    dataset_file.write_text("\n".join(ready[name]["path"] for name in need_run) + ("\n" if need_run else ""), encoding="utf-8")
    if need_run and not args.skip_run:
        command = [
            str(args.p2rank.expanduser().resolve()), "predict", str(dataset_file),
            "-threads", str(args.threads), "-o", str(output_dir), "-visualizations", "0",
        ]
        print("Running P2Rank batch ...", flush=True)
        log_path = cache_path.parent / "p2rank_batch.log"
        with log_path.open("a", encoding="utf-8") as log_handle:
            completed = subprocess.run(
                command, check=False, stdout=log_handle, stderr=subprocess.STDOUT
            )
        print(f"P2Rank exit code: {completed.returncode}; log: {log_path}", flush=True)

    added = 0
    failures = {}
    for name, record in sorted(ready.items()):
        if name in by_basename:
            continue
        residue_csv = output_dir / f"{name}_residues.csv"
        try:
            weights = load_probabilities(residue_csv, len(record["sequence"]))
            cache[record["path"]] = weights
            by_basename[name] = weights
            added += 1
        except Exception as exc:
            failures[name] = f"{type(exc).__name__}: {exc}"

    if added:
        backup = cache_path.with_name("pocket_weights.before_preprocessing.json")
        if cache_path.is_file() and not backup.exists():
            shutil.copy2(cache_path, backup)
        atomic_json_dump(cache, cache_path)

    report = {
        "tasks": args.tasks,
        "unique_targets": len(records),
        "cached_before": len(records) - len(missing_cache),
        "available_structures": len(ready),
        "waiting_for_structures": missing_structure,
        "new_weights_added": added,
        "parse_failures": failures,
        "cache_path": str(cache_path),
        "p2rank_output_dir": str(output_dir),
    }
    report_path = cache_path.parent / "pocket_generation_report.json"
    atomic_json_dump(report, report_path)
    print(f"New weights added: {added}", flush=True)
    print(f"Parse failures: {len(failures)}", flush=True)
    print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
