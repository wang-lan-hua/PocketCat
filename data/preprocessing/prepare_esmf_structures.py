from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

# ESMFold imports OpenFold by package name; this project vendors it here.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OPENFOLD_ROOT = PROJECT_ROOT / "data_process" / "openfold"
if OPENFOLD_ROOT.is_dir():
    sys.path.insert(0, str(OPENFOLD_ROOT))

import torch
import yaml
from esm import pretrained


DEFAULT_CONFIG = PROJECT_ROOT / "configs/pocketcat.yml"


def load_config(path: Path) -> dict:
    with path.expanduser().resolve().open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def collect_missing(config: dict, task_names: list[str]) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for task_name in task_names:
        task = config["tasks"][task_name]
        for split_key in ("train_csv", "val_csv", "test_csv"):
            csv_path = Path(task[split_key]).expanduser().resolve()
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    destination = (Path(config["data"]["pdb_dir"]) / Path(row["pdbpath"]).name).resolve()
                    if destination.is_file() and destination.stat().st_size > 1000:
                        continue
                    name = destination.name
                    sequence = str(row["sequence"]).strip()
                    previous = records.get(name)
                    if previous is not None and previous["sequence"] != sequence:
                        raise ValueError(f"Structure filename collision: {name}")
                    records[name] = {
                        "path": str(destination),
                        "sequence": sequence,
                        "uniprot": str(row.get("uniprot", "")),
                        "task": task_name,
                    }
    return records


def valid_pdb_text(text: str) -> bool:
    return len(text) > 1000 and ("ATOM  " in text[:10000] or "HEADER" in text[:10000])


def save_report(path: Path, records: dict, results: dict, prior_items: dict | None = None) -> None:
    items = dict(prior_items or {})
    for name, result in results.items():
        items[name] = {**records[name], **result}
    counts = Counter(item["status"] for item in items.values())
    payload = {
        "method": "ESMFold v1 local inference",
        "total_missing_targets": len(set(items) | set(records)),
        "completed_results": len(items),
        "status_counts": dict(counts),
        "note": (
            "Output keeps each CSV target filename for cache compatibility; "
            "this report is the authoritative structure provenance record."
        ),
        "items": {name: item for name, item in sorted(items.items())},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def parse_args():
    parser = argparse.ArgumentParser(description="Fill structures unavailable from AlphaFold DB with ESMFold")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tasks", nargs="+", choices=("kcat", "km"), default=["km"])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument(
        "--batch-square-budget", type=int, default=700000,
        help="Upper bound for padded batch_size * sequence_length^2.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=1022,
        help="Crop only ESMFold structural inference beyond this length; original training sequence stays unchanged.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "esmf_structure_report.json",
    )
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    records = collect_missing(config, args.tasks)
    lengths = sorted(len(record["sequence"]) for record in records.values())
    print(f"Tasks: {args.tasks}", flush=True)
    print(f"Missing structures requiring ESMFold: {len(records)}", flush=True)
    if lengths:
        print(
            f"Sequence lengths: min={lengths[0]}, median={lengths[len(lengths)//2]}, "
            f"max={lengths[-1]}, cropped={sum(x > args.max_length for x in lengths)}",
            flush=True,
        )
    if args.check_only or not records:
        return

    print(f"Loading ESMFold v1 on {args.device} ...", flush=True)
    model = pretrained.esmfold_v1().eval()
    # Half precision for the 3B language-model stem is the official memory-saving mode.
    if args.device.startswith("cuda"):
        model.esm = model.esm.half()
    model = model.to(args.device)
    if hasattr(model, "set_chunk_size"):
        model.set_chunk_size(args.chunk_size)

    report_path = args.report.expanduser().resolve()
    prior_items = {}
    if report_path.is_file():
        try:
            prior_items = json.loads(report_path.read_text(encoding="utf-8")).get("items", {})
        except Exception:
            prior_items = {}

    # Similar-length batches minimize padding. The square budget bounds the
    # pairwise trunk tensors; if a batch fails it is retried one-by-one.
    pending = sorted(records.items(), key=lambda item: (len(item[1]["sequence"]), item[0]))
    batches = []
    cursor = 0
    while cursor < len(pending):
        batch = [pending[cursor]]
        cursor += 1
        while cursor < len(pending) and len(batch) < args.max_batch_size:
            candidate_len = min(len(pending[cursor][1]["sequence"]), args.max_length)
            padded_cost = candidate_len * candidate_len * (len(batch) + 1)
            if padded_cost > args.batch_square_budget:
                break
            batch.append(pending[cursor])
            cursor += 1
        batches.append(batch)

    results: dict[str, dict] = {}

    def result_template(record):
        full_sequence = record["sequence"]
        sequence = full_sequence[: args.max_length]
        return sequence, {
            "status": "failed",
            "error": None,
            "original_sequence_length": len(full_sequence),
            "inference_sequence_length": len(sequence),
            "cropped_for_esmf": len(sequence) != len(full_sequence),
        }

    def save_one(name, record, pdb_text, result):
        if not valid_pdb_text(pdb_text):
            raise ValueError(f"invalid ESMFold PDB output ({len(pdb_text)} chars)")
        destination = Path(record["path"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_text(pdb_text, encoding="utf-8")
        os.replace(temporary, destination)
        result["status"] = "generated"
        results[name] = result

    completed_now = 0
    for batch in batches:
        sequences_and_results = [result_template(record) for _, record in batch]
        try:
            with torch.inference_mode():
                pdb_texts = model.infer_pdbs([item[0] for item in sequences_and_results])
            for (name, record), (_, result), pdb_text in zip(batch, sequences_and_results, pdb_texts):
                save_one(name, record, pdb_text, result)
        except Exception as batch_exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # Retry separately so one unusual sequence cannot lose a whole batch.
            for (name, record), (sequence, result) in zip(batch, sequences_and_results):
                try:
                    with torch.inference_mode():
                        pdb_text = model.infer_pdb(sequence)
                    save_one(name, record, pdb_text, result)
                except Exception as exc:
                    result["error"] = f"{type(exc).__name__}: {exc}; batch_error={type(batch_exc).__name__}"
                    part = Path(record["path"]).with_suffix(Path(record["path"]).suffix + ".part")
                    if part.exists():
                        part.unlink()
                    results[name] = result
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        completed_now += len(batch)
        save_report(report_path, records, results, prior_items)
        total_completed = len(prior_items) + completed_now
        counts = Counter(item["status"] for item in results.values())
        print(
            f"Progress {total_completed}/{len(prior_items) + len(records)} "
            f"(this run {completed_now}/{len(records)}): {dict(counts)}",
            flush=True,
        )

    save_report(report_path, records, results, prior_items)
    print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
