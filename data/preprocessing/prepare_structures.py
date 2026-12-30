from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
from pathlib import Path

import aiohttp
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/pocketcat.yml"
ALPHAFOLD_BASE_URL = "https://alphafold.ebi.ac.uk/files"


def load_config(path: Path) -> dict:
    with path.expanduser().resolve().open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def collect_structures(config: dict, task_names: list[str]) -> dict[str, dict]:
    records = {}
    for task_name in task_names:
        task = config["tasks"][task_name]
        for split_key in ("train_csv", "val_csv", "test_csv"):
            with Path(task[split_key]).open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    target = (Path(config["data"]["pdb_dir"]) / Path(row["pdbpath"]).name).resolve()
                    name = target.name
                    previous = records.get(name)
                    sequence = str(row["sequence"]).strip()
                    if previous is not None and previous["sequence"] != sequence:
                        raise ValueError(f"Structure filename collision: {name}")
                    records[name] = {
                        "path": str(target),
                        "sequence": sequence,
                        "uniprot": str(row.get("uniprot", "")),
                    }
    return records


def valid_pdb_bytes(data: bytes) -> bool:
    head = data[:4096]
    return len(data) > 1000 and (b"ATOM  " in head or b"HEADER" in head)


async def download_one(session, semaphore, name, destination, retries):
    if destination.is_file() and destination.stat().st_size > 1000:
        return name, "existing", None
    if not name.startswith("AF-"):
        return name, "requires_esmf", None

    url = f"{ALPHAFOLD_BASE_URL}/{name}"
    temporary = destination.with_suffix(destination.suffix + ".part")
    async with semaphore:
        for attempt in range(1, retries + 1):
            try:
                async with session.get(url) as response:
                    if response.status == 404:
                        return name, "not_found", "HTTP 404"
                    if response.status != 200:
                        error = f"HTTP {response.status}"
                    else:
                        data = await response.read()
                        if not valid_pdb_bytes(data):
                            error = f"invalid PDB response ({len(data)} bytes)"
                        else:
                            temporary.write_bytes(data)
                            os.replace(temporary, destination)
                            return name, "downloaded", None
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                await asyncio.sleep(min(2 ** attempt, 10))
        if temporary.exists():
            temporary.unlink()
        return name, "failed", error


def write_report(path: Path, task_names, records, results):
    counts = {}
    for value in results.values():
        counts[value[0]] = counts.get(value[0], 0) + 1
    payload = {
        "tasks": task_names,
        "total_unique_targets": len(records),
        "completed_results": len(results),
        "status_counts": counts,
        "items": {
            name: {"status": status, "error": error, **records[name]}
            for name, (status, error) in sorted(results.items())
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


async def run(args):
    config = load_config(args.config)
    task_names = args.tasks
    records = collect_structures(config, task_names)
    pending = {
        name: record for name, record in records.items()
        if not Path(record["path"]).is_file()
    }
    report_path = Path(args.report).expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Tasks: {task_names}", flush=True)
    print(f"Unique structure targets: {len(records)}", flush=True)
    print(f"Already present: {len(records) - len(pending)}", flush=True)
    print(f"Pending: {len(pending)}", flush=True)

    timeout = aiohttp.ClientTimeout(total=args.timeout, connect=30)
    connector = aiohttp.TCPConnector(limit=args.concurrency)
    semaphore = asyncio.Semaphore(args.concurrency)
    results = {}
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        jobs = [
            asyncio.create_task(
                download_one(
                    session,
                    semaphore,
                    name,
                    Path(record["path"]),
                    args.retries,
                )
            )
            for name, record in pending.items()
        ]
        for completed, future in enumerate(asyncio.as_completed(jobs), start=1):
            name, status, error = await future
            results[name] = (status, error)
            if completed % 100 == 0 or completed == len(jobs):
                write_report(report_path, task_names, records, results)
                counts = {}
                for item_status, _ in results.values():
                    counts[item_status] = counts.get(item_status, 0) + 1
                print(f"Progress {completed}/{len(jobs)}: {counts}", flush=True)

    write_report(report_path, task_names, records, results)
    print(f"Report: {report_path}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Download missing AlphaFold v6 structures")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tasks", nargs="+", choices=("kcat", "km"), default=["km"])
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "structure_download_report.json",
    )
    return parser.parse_args()


def main():
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
