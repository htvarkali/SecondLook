"""One prospective paired test of adaptive validation against optimized full checks."""

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns as clock

import numpy as np
import PIL
import scipy
import torch
from torch.nn.functional import cross_entropy

import live
import run_sync as sync
from training import network

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
ARMS = ("full", "fixed", "adaptive", "joint")
GRID = (0, *range(512, 6000, 512))
MODELS = ("plain", "residual")


def frozen():
    previous = sync.sources()
    path = BASE / "freeze.json"
    pin = json.loads(path.read_bytes())
    if not set(previous) <= set(pin) or path.is_symlink():
        raise ValueError("Missing dependencies")
    pin["readcost/freeze.json"] = live.digest(path.read_bytes())
    live.guard(pin)
    return pin


def roster():
    for m, model in enumerate(MODELS):
        for i in range(24 if m == 0 else 8):
            for d in (i % 2, 1 - i % 2):
                seed = 481000 + 10000 * m + 1000 * d + i
                rng = np.random.default_rng(46001 + 1000 * m + 100 * d + i // 4)
                names = rng.permutation(4)
                shift = rng.permutation(4)[i % 4]
                for v in (0, 1, 3, 2):
                    yield model, sync.TASKS[d], seed, ARMS[names[(v + shift) % 4]]


def evaluate(net, panel, policy, target):
    stage = total = left = 0
    counts = []
    parts = []
    with torch.inference_mode():
        while True:
            choice = 0 if policy is None or total >= target else policy[stage][total]
            if choice == -1 and stage > 0:
                break
            if choice != 0 and not stage < choice < len(GRID):
                raise ValueError("Invalid decision")
            right = GRID[choice] if choice else 6000
            bits = sync.score(net, panel, left, right)
            total += int(bits.sum())
            counts.append(total)
            parts.append(bits)
            left = right
            if not choice:
                break
            stage = choice
    packed = np.packbits(np.concatenate(parts), bitorder="big").tobytes().hex()
    return dict(count=total, images=left, stages=counts, bits=packed)


def attempt(model, task, seed, arm, data, policies, warm=False):
    start, target = sync.PARAMS[task][:2]
    if warm:
        start = 10
    x, y = data[0]
    panel = data[1]
    torch.mps.synchronize()
    tick = clock()
    torch.manual_seed(seed)
    net = network(model, 100 * (sync.TASKS.index(task) + 1)).to("mps")
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    indices = torch.from_numpy(live.batches(seed)).to("mps")
    policy = None
    if arm != "full":
        order = torch.from_numpy(np.random.default_rng(seed + 600000).permutation(6000)).to("mps")
        panel = tuple(t.index_select(0, order) for t in panel)
        rules = policies[task][arm]
        draw = int(np.random.default_rng(seed + 700000).integers(2**32))
        policy = rules["other" if draw < rules["other_ticks"] else "safe"]
    losses = []
    checks = []
    for step in range(10, 21 if warm else 241, 10):
        net.train()
        for b in range(step - 10, step):
            idx = indices[b]
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(net(x.index_select(0, idx)), y.index_select(0, idx))
            losses.append(loss.detach())
            loss.backward()
            opt.step()
        if step < start:
            continue
        net.eval()
        check = evaluate(net, panel, policy, target)
        check["step"] = step
        checks.append(check)
        solved = check["images"] == 6000 and check["count"] >= target
        if solved and not warm:
            break
    torch.mps.synchronize()
    elapsed = clock() - tick
    post = clock()
    end = sync.terminal(net, data, losses)
    return dict(
        model=model,
        task=task,
        seed=seed,
        arm=arm,
        wall_ns=elapsed,
        stop=step,
        solved=solved,
        checks=checks,
        images=sum(z["images"] for z in checks),
        **end,
        audit_ns=clock() - post,
    )


def warmup(policies):
    for d, task in enumerate(sync.TASKS):
        torch.manual_seed(159600 + d)
        width = 100 * (1 + d)
        data = [
            (
                torch.rand(n, 3, 32, 32).mul_(2).sub_(1).to("mps"),
                (torch.arange(n) % width).to("mps"),
            )
            for n in (12000, 6000, 2000)
        ]
        for model in MODELS:
            net = network(model, width).to("mps").eval()
            ref = live.evaluation(net, data[1])
            # Force all batch shapes through one read sequence and compare with full validation.
            all_stages = [
                [j + 1 if j + 1 < len(GRID) else 0] * min(n + 1, sync.PARAMS[task][1])
                for j, n in enumerate(GRID)
            ]
            if evaluate(net, data[1], all_stages, sync.PARAMS[task][1])["bits"] != ref["bits"]:
                raise ValueError("Different synthetic predictions")
            # Warm every fused length, including jumps and early finishes with a partial tail.
            with torch.inference_mode():
                for k in GRID[1:]:
                    left = sync.score(net, data[1], 0, k)
                    right = sync.score(net, data[1], k, 6000)
                    both = np.packbits(np.concatenate((left, right)), bitorder="big")
                    if both.tobytes().hex() != ref["bits"]:
                        raise ValueError("Split scoring changed synthetic predictions")
            ends = set()
            for arm in ARMS:
                row = attempt(model, task, 9712 + d, arm, data, policies, warm=True)
                ends.add((row["weights"], row["secondary"], row["final_bits"]))
            if len(ends) != 1:
                raise ValueError("Warmup disagreement")


def run(args):
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Apple GPU required with fallback disabled")
    torch.set_num_threads(1)
    versions = dict(
        torch=str(torch.__version__),
        numpy=np.__version__,
        pillow=PIL.__version__,
        python=platform.python_version(),
        scipy=scipy.__version__,
        threads=torch.get_num_threads(),
    )
    cal = json.loads((ROOT / "late/calibration/session.json").read_bytes())
    if any(cal[k] != v for k, v in versions.items()):
        raise RuntimeError("Calibration environment changed")
    pin = frozen()
    args.out.mkdir(exist_ok=False)
    policies = json.loads((BASE / "policies.json").read_bytes())
    utc = datetime.now(UTC).isoformat()
    origin = clock()
    inputs = {t: live.prepare(d, args) for d, t in enumerate(sync.TASKS)}
    splits = {t: pair[1] for t, pair in inputs.items()}
    if splits != cal["splits"]:
        raise RuntimeError("Calibration partitions changed")
    torch.mps.synchronize()
    load = clock() - origin
    tick = clock()
    warmup(policies)
    warm = clock() - tick
    receipt = args.out / "attempts.jsonl"
    with receipt.open("x") as stream:
        for number, (model, task, seed, arm) in enumerate(roster(), 1):
            live.guard(pin)
            print("begin", number, model, task, seed, arm, flush=True)
            r = attempt(model, task, seed, arm, inputs[task][0], policies)
            print(live.encode(r), file=stream, flush=True)
            os.fsync(stream.fileno())
            live.guard(pin)
            print("end", number, round(r["wall_ns"] / 1e9, 3), flush=True)
    meta = dict(
        utc=utc,
        count=number,
        sha256=live.digest(receipt.read_bytes()),
        device="mps",
        files=pin,
        elapsed_ns=clock() - origin,
        load_ns=load,
        warm_ns=warm,
        splits=splits,
        versions=versions,
    )
    (args.out / "session.json").write_text(live.encode(meta) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "tiny", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
