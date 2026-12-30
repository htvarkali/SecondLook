"""Single prospective six-arm residual replication. Never reuse the earlier evaluation starts."""

import argparse
from datetime import datetime, UTC
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

import live
import read_live as study
from read_audit import _validate

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
ARMS = ("full", "fixed", "adaptive", "joint", "pair", "flexible")
TASKS = ("noisy100", "tiny200")
STARTS = 36


def policies():
    original = json.loads((ROOT / "readcost/policies.json").read_bytes())
    more = json.loads((BASE / "extra.json").read_bytes())
    _validate(original)
    for task in TASKS:
        if set(more[task]) != {"pair", "flexible"}:
            raise ValueError("Expected two controls")
    # Reuse the shape and forward-action audit for both additional tables.
    _validate(
        {
            t: dict(fixed=more[t]["pair"], adaptive=more[t]["flexible"], joint=original[t]["joint"])
            for t in TASKS
        }
    )
    return {t: original[t] | more[t] for t in TASKS}


def frozen():
    previous = study.frozen()
    path = BASE / "freeze.json"
    pin = json.loads(path.read_bytes())
    if path.is_symlink() or not previous.items() <= pin.items():
        raise ValueError("Missing input")
    pin["replicate/freeze.json"] = live.digest(path.read_bytes())
    live.guard(pin)
    return pin


def roster():
    for i in range(STARTS):
        for d in (i % 2, 1 - i % 2):
            rng = np.random.default_rng(71100 + 100 * d + i // 6)
            names = rng.permutation(6)
            shift = rng.permutation(6)[i % 6]
            for j in (0, 1, 5, 2, 4, 3):
                yield TASKS[d], 731000 + 1000 * d + i, ARMS[names[(shift + j) % 6]]


def run(args):
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("MPS required")
    torch.set_num_threads(1)
    calibration = json.loads((ROOT / "late/calibration/session.json").read_bytes())
    versions = dict(
        torch=str(torch.__version__),
        numpy=np.__version__,
        pillow=study.PIL.__version__,
        scipy=study.scipy.__version__,
        python=study.platform.python_version(),
        threads=torch.get_num_threads(),
    )
    if any(calibration[k] != v for k, v in versions.items()):
        raise RuntimeError("Version drift")
    pin = frozen()
    choices = policies()
    args.out.mkdir(exist_ok=False)
    utc = datetime.now(UTC).isoformat()
    start = perf_counter_ns()
    data = {task: live.prepare(d, args) for d, task in enumerate(TASKS)}
    splits = {task: payload[1] for task, payload in data.items()}
    if splits != calibration["splits"]:
        raise RuntimeError("Panel drift")
    torch.mps.synchronize()
    loaded = perf_counter_ns()
    study.warmup(choices)
    warmed = perf_counter_ns()
    receipt = args.out / "attempts.jsonl"
    with receipt.open("x") as f:
        for number, (task, seed, arm) in enumerate(roster(), 1):
            live.guard(pin)
            print("begin", number, task, seed, arm, flush=True)
            row = study.attempt("residual", task, seed, arm, data[task][0], choices)
            print(live.encode(row), file=f, flush=True)
            os.fsync(f.fileno())
            live.guard(pin)
            print("end", number, row["wall_ns"], flush=True)
    session = dict(
        utc=utc,
        count=number,
        sha256=live.digest(receipt.read_bytes()),
        files=pin,
        elapsed_ns=perf_counter_ns() - start,
        load_ns=loaded - start,
        warm_ns=warmed - loaded,
        splits=splits,
        versions=versions,
        device="mps",
    )
    with (args.out / "session.json").open("x") as f:
        print(live.encode(session), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "tiny", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
