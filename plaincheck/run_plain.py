"""One plain-CNN study separating the training implementation from validation savings."""

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

import live
import numpy as np
import read_live as study
import run_sync as sync
import torch
from census import PREFIX, N, arrange, limits, reject
from packed import Packed, assert_parity
from read_audit import _validate
from training import network

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
ARMS = ("full", "packed", "fixed", "flat", "fresh", "history")
TASKS = ("noisy100", "tiny200")
STARTS = 36


def policies():
    original = json.loads((ROOT / "readcost/policies.json").read_bytes())
    _validate(original)
    return original


def frozen():
    previous = study.frozen()
    path = BASE / "freeze.json"
    pin = json.loads(path.read_bytes())
    names = (
        "census.py",
        "packed.py",
        "parity.py",
        "parity.json",
        "run_plain.py",
        "replay_plain.py",
        "test_plain.py",
        "PROTOCOL.md",
        "THEORY.md",
        "power.py",
        "throughput.py",
        "throughput.json",
        "batches.py",
        "batches.json",
        "ENGINEERING.md",
    )
    expected = set(previous) | {"plaincheck/" + f for f in names} | {"replicate/sensitivity.py"}
    if path.is_symlink() or set(pin) != expected or not previous.items() <= pin.items():
        raise ValueError("Missing input")
    pin["plaincheck/freeze.json"] = live.digest(path.read_bytes())
    live.guard(pin)
    return pin


def roster():
    for i in range(STARTS):
        for d in (i % 2, 1 - i % 2):
            rng = np.random.default_rng(82100 + 100 * d + i // 6)
            names = rng.permutation(6)
            shift = rng.permutation(6)[i % 6]
            for j in (0, 1, 5, 2, 4, 3):
                yield TASKS[d], 841000 + 1000 * d + i, ARMS[names[(shift + j) % 6]]


def gather(panel, order):
    idx = torch.from_numpy(order).to("mps")
    return tuple(t.index_select(0, idx) for t in panel)


def wide_score(net, panel, left, right):
    x, y = panel
    return sync.read_bits(sync.classify(net(x[left:right]), y[left:right]))


def evaluate_wide(net, panel, policy, target):
    stage = total = left = 0
    counts = []
    parts = []
    with torch.inference_mode():
        while True:
            choice = 0 if policy is None or total >= target else policy[stage][total]
            if choice == -1 and stage > 0:
                break
            if choice != 0 and not stage < choice < len(study.GRID):
                raise ValueError("Invalid decision")
            right = study.GRID[choice] if choice else 6000
            bits = wide_score(net, panel, left, right)
            total += int(bits.sum())
            counts.append(total)
            parts.append(bits)
            left = right
            if not choice:
                break
            stage = choice
    packed = np.packbits(np.concatenate(parts), bitorder="big").tobytes().hex()
    return {"count": total, "images": left, "stages": counts, "bits": packed}


def screen(net, panel, order, target, use_census):
    with torch.inference_mode():
        bits = wide_score(net, panel, 0, PREFIX)
        counts = [int(bits.sum())]
        if not reject(bits, target, use_census):
            bits = np.concatenate((bits, wide_score(net, panel, PREFIX, N)))
            counts.append(int(bits.sum()))
    positives = order[: len(bits)][bits.astype(bool)]
    record = {
        "count": counts[-1],
        "images": len(bits),
        "stages": counts,
        "bits": np.packbits(bits, bitorder="big").tobytes().hex(),
    }
    return record, positives


def attempt(task, seed, arm, data, choices, warm=False):
    if arm == "full":
        return study.attempt("plain", task, seed, "full", data, choices, warm)
    start, target = sync.PARAMS[task][:2]
    if warm:
        start = 10
    x, y = data[0]
    panel = data[1]
    torch.mps.synchronize()
    tick = perf_counter_ns()
    torch.manual_seed(seed)
    net = network("plain", 100 * (TASKS.index(task) + 1)).to("mps")
    opt = Packed(net)
    indices = torch.from_numpy(live.batches(seed)).to("mps")
    table = previous = order = None
    if arm not in ("packed", "flat"):
        rng = np.random.default_rng(seed + 600000)
        if arm == "fixed":
            order = rng.permutation(N)
            panel = gather(panel, order)
            rule = choices[task]["fixed"]
            tick32 = int(np.random.default_rng(seed + 700000).integers(2**32))
            table = rule["other" if tick32 < rule["other_ticks"] else "safe"]
    losses, checks = [], []
    for step in range(10, 21 if warm else 241, 10):
        net.train()
        for b in range(step - 10, step):
            idx = indices[b]
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                net(x.index_select(0, idx)), y.index_select(0, idx)
            )
            losses.append(loss.detach())
            loss.backward()
            opt.step()
        if step < start:
            continue
        net.eval()
        if arm in ("packed", "fixed"):
            check = evaluate_wide(net, panel, table, target)
        elif arm == "flat":
            check = study.evaluate(net, panel, None, target)
        else:
            use = arm == "history" and previous is not None
            order = arrange(rng.permutation(N), previous if use else None, target)
            check, previous = screen(net, gather(panel, order), order, target, use)
        check["step"] = step
        checks.append(check)
        solved = check["images"] == N and check["count"] >= target
        if solved and not warm:
            break
        if solved and warm:
            previous = None
    torch.mps.synchronize()
    elapsed = perf_counter_ns() - tick
    post = perf_counter_ns()
    end = sync.terminal(net, data, losses)
    return dict(
        model="plain",
        task=task,
        seed=seed,
        arm=arm,
        wall_ns=elapsed,
        stop=step,
        solved=solved,
        checks=checks,
        images=sum(z["images"] for z in checks),
        **end,
        audit_ns=perf_counter_ns() - post,
    )


def warmup(choices):
    # Synthetic-only parity test before any real attempts. Warm the old and new paths.
    study.warmup(choices)
    for d, t in enumerate(TASKS):
        torch.manual_seed(92210 + d)
        width = 100 * (d + 1)
        target = sync.PARAMS[t][1]
        if limits(target)[0] != sync.PARAMS[t][2]:
            raise ValueError("Old one-look boundary differs")
        data = [
            (
                torch.rand(n, 3, 32, 32).mul_(2).sub_(1).to("mps"),
                (torch.arange(n) % width).to("mps"),
            )
            for n in (12000, 6000, 2000)
        ]
        assert_parity(
            network("plain", width).to("mps"), network("plain", width).to("mps"), *data[0]
        )
        # Warm the full pass and every legal contiguous read length, verifying canonical bits.
        with torch.inference_mode():
            model = network("plain", width).to("mps").eval()
            panel = data[1]
            ref = sync.score(model, panel, 0, N)
            for right in (*study.GRID[1:], N):
                for left in (0,) if right < N else study.GRID:
                    if not np.array_equal(wide_score(model, panel, left, right), ref[left:right]):
                        raise ValueError("Batching changed synthetic predictions")
        ends = set()
        for arm in ARMS:
            row = attempt(t, 96210 + d, arm, data, choices, warm=True)
            ends.add((row["weights"], row["secondary"], row["final_bits"], row["stop"]))
        if len(ends) != 1:
            raise ValueError("Warmup disagreement")
        print("warmup passed", t, flush=True)


def run(args):
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("MPS required")
    torch.set_num_threads(1)
    calibration = json.loads((ROOT / "late/calibration/session.json").read_bytes())
    versions = {
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "pillow": study.PIL.__version__,
        "scipy": study.scipy.__version__,
        "python": study.platform.python_version(),
        "threads": torch.get_num_threads(),
    }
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
    warmup(choices)
    warmed = perf_counter_ns()
    receipt = args.out / "attempts.jsonl"
    with receipt.open("x") as f:
        for number, (task, seed, arm) in enumerate(roster(), 1):
            live.guard(pin)
            print("begin", number, task, seed, arm, flush=True)
            row = attempt(task, seed, arm, data[task][0], choices)
            print(live.encode(row), file=f, flush=True)
            os.fsync(f.fileno())
            live.guard(pin)
            print("end", number, row["wall_ns"], flush=True)
    session = {
        "utc": utc,
        "count": number,
        "sha256": live.digest(receipt.read_bytes()),
        "files": pin,
        "elapsed_ns": perf_counter_ns() - start,
        "load_ns": loaded - start,
        "warm_ns": warmed - loaded,
        "splits": splits,
        "versions": versions,
        "device": "mps",
    }
    with (args.out / "session.json").open("x") as f:
        print(live.encode(session), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "tiny", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
