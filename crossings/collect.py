"""Run exactly the predetermined development cohort. No download or test-set use."""

import argparse
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from training import TASKS, plan, prepare, run


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def validate(row, expected, data_digest):
    if (row["task"], row["model"], row["seed"]) != tuple(expected) or row[
        "split_sha256"
    ] != data_digest:
        raise ValueError("Unexpected trajectory key or dataset digest")
    for key in ("update_ns", "a_ns", "b_ns", "audit_ns"):
        if len(row[key]) != (16 if key == "update_ns" else 17) or any(
            type(t) is not int or t <= 0 for t in row[key]
        ):
            raise ValueError("Invalid component time")
    measured = sum(sum(row[k]) for k in ("update_ns", "a_ns", "b_ns", "audit_ns"))
    if not 0 < row["setup_ns"] <= row["wall_ns"] - measured:
        raise ValueError("Overlapping or invalid clock values")
    if len(row["train_ce"]) != 17 or any(not math.isfinite(t) or t < 0 for t in row["train_ce"]):
        raise ValueError("Invalid empirical cross entropy")
    for prefix in ("a", "b"):
        bits, hits = row[prefix + "_bits"], row[prefix + "_hits"]
        if len(bits) != 17 or len(hits) != 17:
            raise ValueError("Incomplete panel")
        for raw, total in zip(bits, hits):
            if (
                len(bytes.fromhex(raw)) != 125
                or type(total) is not int
                or int(raw, 16).bit_count() != total
            ):
                raise ValueError("Panel count mismatch")


def identity(device, datasets):
    here = Path(__file__).resolve().parent
    return dict(
        device=device,
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=sys.version.split()[0],
        platform=platform.system(),
        machine=platform.machine(),
        threads=torch.get_num_threads(),
        splits={key: val.digest for key, val in datasets.items()},
        sources={
            name: sha256((here / name).read_bytes()).hexdigest()
            for name in ("PROTOCOL.md", "training.py", "images.py", "collect.py")
        },
    )


def collect(folder, out, device):
    if device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("Set PYTORCH_ENABLE_MPS_FALLBACK=0")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    start = perf_counter_ns()
    inputs = {task: prepare(task, folder, device) for task in TASKS}
    config = identity(device, inputs)
    info = out / "collection.json"
    log = out / "paths.jsonl"
    done = out / "complete.json"
    if done.exists():
        raise FileExistsError("Collection is complete. Do not repeat it.")
    roster = list(plan())
    if info.exists():
        if json.loads(info.read_text())["config"] != config:
            raise ValueError("Resume requires identical configuration")
    else:
        if log.exists():
            raise FileExistsError("Missing original collection manifest")
        with info.open("x") as f:
            f.write(
                encode(
                    dict(
                        config=config,
                        utc=datetime.now(timezone.utc).isoformat(),
                        load_ns=perf_counter_ns() - start,
                    )
                )
                + "\n"
            )
    lines = log.read_text().splitlines() if log.exists() else []
    if len(lines) > len(roster):
        raise ValueError("Unexpected extra records")
    for i, line in enumerate(lines):
        validate(json.loads(line), roster[i], inputs[roster[i][0]].digest)
    print(device, "verified", len(lines), "of", len(roster), flush=True)
    with log.open("a") as f:
        for i in range(len(lines), len(roster)):
            task, model, seed = roster[i]
            row = run(task, model, seed, inputs[task], device)
            validate(row, roster[i], inputs[task].digest)
            f.write(encode(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
            print(i + 1, task, model, seed, round(row["wall_ns"] / 1e9, 3), "s", flush=True)
    with done.open("x") as f:
        f.write(
            encode(
                dict(
                    paths_sha256=sha256(log.read_bytes()).hexdigest(),
                    count=len(roster),
                    utc=datetime.now(timezone.utc).isoformat(),
                )
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", required=True, choices=("mps", "cpu"))
    args = parser.parse_args()
    collect(args.data, args.out, args.device)
