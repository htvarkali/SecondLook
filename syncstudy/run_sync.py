"""Frozen single-device test of conditional validation. Run from the repository root."""

import argparse
import hashlib
import json
import os
import platform
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns as clock

import live
import numpy as np
import PIL
import scipy
import torch
from fused import classify, read_bits
from optimizer import risk
from torch.nn.functional import cross_entropy
from training import network

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "syncstudy"
TASKS = ("noisy100", "tiny200")
ARMS = ("legacy", "fast", "twin", "one", "pair", "stride")
# first update, target, one-look threshold, lower and upper edge, second threshold
PARAMS = {"noisy100": (140, 486, 265, 181, 201, 305), "tiny200": (100, 117, 57, 37, 44, 64)}
SOURCES = (
    [
        "syncstudy/" + name
        for name in (
            "PROTOCOL.md",
            "run_sync.py",
            "fused.py",
            "check_sync.py",
            "stats_sync.py",
            "replay.py",
            "development.py",
        )
    ]
    + [
        "late/" + p
        for p in (
            "live.py",
            "calibrate.py",
            "optimizer.py",
            "ceiling.py",
            "tiny_images.py",
            "calibration/paths.jsonl",
            "calibration/policy.json",
            "calibration/session.json",
        )
    ]
    + list(live.SHARED)
)


def sources():
    path = BASE / "freeze.json"
    payload = path.read_bytes()
    fixed = json.loads(payload)
    if set(fixed) != set(SOURCES) or path.is_symlink():
        raise ValueError("Changed freeze list")
    fixed["syncstudy/freeze.json"] = live.digest(payload)
    live.guard(fixed)
    return fixed


def roster():
    for i in range(36):
        for d in (i % 2, 1 - i % 2):
            rng = np.random.default_rng(97001 + 100 * d + i // 6)
            names = rng.permutation(6)
            shift = int(rng.permutation(6)[i % 6])
            for v in (0, 1, 5, 2, 4, 3):
                yield TASKS[d], 391000 + 1000 * d + i, ARMS[names[(v + shift) % 6]]


def certify():
    # The gated event is a subset of the union of two lower tails.
    policy = json.loads((ROOT / "late/calibration/policy.json").read_bytes())
    out = {}
    for task, (start, t, one, low, upper, last) in PARAMS.items():
        p = policy[task]
        if (start, t, one, 3584) != (
            p["start"],
            p["target"],
            p["cutoff"],
            p["prefix"],
        ) or not low < upper < last:
            raise ValueError("Old policy mismatch")
        union = risk(6000, t, [2560, 4096], [low, last])
        single = risk(6000, t, [3584], [one])
        if max(union, single) * 100 > 1:
            raise ValueError("Risk limit exceeded")
        out[task] = dict(one=float(single), ungated=float(union))
    return out


def score(net, panel, left, right):
    x, y = panel
    logits = torch.cat([net(x[i : min(i + 512, right)]) for i in range(left, right, 512)])
    return read_bits(classify(logits, y[left:right]))


def evaluate(net, panel, arm, params):
    _, _, single, low, high, last = params
    length = len(panel[1])
    right = {"one": 3584, "pair": 2560}.get(arm, length)
    parts = []
    counts = []
    total = left = 0
    with torch.inference_mode():
        while True:
            bits = score(net, panel, left, right)
            total += int(bits.sum())
            parts.append(bits)
            counts.append(total)
            left = right
            if right == length:
                break
            if right == 2560:
                if total <= low:
                    break
                # A large first count makes the second read uneconomical.
                right = 4096 if total <= high else length
            else:
                if total <= (single if arm == "one" else last):
                    break
                right = length
    packed = np.packbits(np.concatenate(parts), bitorder="big").tobytes().hex()
    return dict(stages=counts, count=total, images=left, bits=packed)


def terminal(model, data, losses):
    if not torch.isfinite(torch.stack(losses)).all().item():
        raise ValueError("Nonfinite loss")
    canonical = live.evaluation(model, data[1])
    secondary = live.evaluation(model, data[2])
    weights = hashlib.sha256()
    for p in model.parameters():
        a = p.detach().cpu().numpy()
        if not np.isfinite(a).all():
            raise ValueError("Invalid weights")
        weights.update(a.tobytes())
    torch.mps.synchronize()
    return dict(
        weights=weights.hexdigest(),
        final_bits=canonical["bits"],
        final_correct=canonical["count"],
        secondary=secondary["count"],
    )


def attempt(task, seed, arm, data, *, warm=False):
    start, target, *_ = PARAMS[task]
    if warm:
        start, target = 10, 6001
    if arm == "legacy":
        row = live.attempt(task, seed, "tail", data, dict(target=target, start=start), warm=warm)
        for name in ("validation_ns", "update_ns", "setup_ns", "target"):
            row.pop(name)
        for record in row["checks"]:
            record.pop("ns")
        row["arm"] = arm
        return row
    x, y = data[0]
    panel = data[1]
    torch.mps.synchronize()
    begin = clock()
    torch.manual_seed(seed)
    net = network("plain", 100 * (1 + TASKS.index(task))).to("mps")
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    indices = torch.from_numpy(live.batches(seed)).to("mps")
    if arm in ("pair", "one"):
        order = torch.from_numpy(np.random.default_rng(seed + 600000).permutation(6000)).to("mps")
        panel = tuple(t.index_select(0, order) for t in panel)
    grid = set(range(start, 240, 20 if arm == "stride" else 10)) | {240}
    checks = []
    losses = []
    solved = False
    for step in range(10, 21 if warm else 241, 10):
        net.train()
        for b in range(step - 10, step):
            idx = indices[b]
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(net(x.index_select(0, idx)), y.index_select(0, idx))
            losses.append(loss.detach())
            loss.backward()
            opt.step()
        if step not in grid:
            continue
        net.eval()
        result = evaluate(net, panel, arm, PARAMS[task])
        result["step"] = step
        checks.append(result)
        solved = result["images"] == 6000 and result["count"] >= target
        if solved:
            break
    torch.mps.synchronize()
    elapsed = clock() - begin
    post = clock()
    end = terminal(net, data, losses)
    return dict(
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


def warmup():
    for d, task in enumerate(TASKS):
        torch.manual_seed(9241 + d)
        width = 100 * (1 + d)
        data = [
            (
                torch.rand(n, 3, 32, 32).mul_(2).sub_(1).to("mps"),
                (torch.arange(n) % width).to("mps"),
            )
            for n in (12000, 6000, 2000)
        ]
        net = network("plain", width).to("mps").eval()
        full = live.evaluation(net, data[1])
        # Cover all inference lengths and transitions, regardless of synthetic scores.
        for arm, params in [
            ("fast", PARAMS[task]),
            ("one", (0, 0, -1, 0, 0, 0)),
            ("pair", (0, 0, 0, -1, 6000, -1)),
            ("pair", (0, 0, 0, -1, -1, -1)),
        ]:
            result = evaluate(net, data[1], arm, params)
            if result["bits"] != full["bits"]:
                raise ValueError("Label or finite check differs from independent full pass")
        endpoints = set()
        for arm in ARMS:
            row = attempt(task, 782 + d, arm, data, warm=True)
            endpoints.add((row["weights"], row["secondary"], row["final_bits"]))
        if len(endpoints) != 1:
            raise ValueError("Inconsistent warm-up endpoints")


def run(args):
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Requires Apple MPS with fallback disabled")
    pin = sources()
    cal = json.loads((ROOT / "late/calibration/session.json").read_bytes())
    torch.set_num_threads(1)
    versions = dict(
        torch=str(torch.__version__),
        numpy=np.__version__,
        pillow=PIL.__version__,
        python=platform.python_version(),
        scipy=scipy.__version__,
        threads=torch.get_num_threads(),
    )
    if any(cal[k] != v for k, v in versions.items()):
        raise RuntimeError("Frozen calibration environment required")
    risks = certify()
    args.out.mkdir(exist_ok=False, parents=True)
    utc = datetime.now(UTC).isoformat()
    start = clock()
    inputs = {task: live.prepare(d, args) for d, task in enumerate(TASKS)}
    splits = {task: x[1] for task, x in inputs.items()}
    if cal["splits"] != splits:
        raise ValueError("Splits changed")
    torch.mps.synchronize()
    load_ns = clock() - start
    tick = clock()
    warmup()
    warm_ns = clock() - tick
    receipt = args.out / "attempts.jsonl"
    with receipt.open("x") as out:
        for n, key in enumerate(roster(), 1):
            live.guard(pin)
            print("begin", n, *key, flush=True)
            row = attempt(*key, inputs[key[0]][0])
            out.write(live.encode(row) + "\n")
            out.flush()
            os.fsync(out.fileno())
            live.guard(pin)
            print("end", n, round(row["wall_ns"] / 1e9, 3), flush=True)
    meta = dict(
        utc=utc,
        count=n,
        sha256=live.digest(receipt.read_bytes()),
        device="mps",
        files=pin,
        elapsed_ns=clock() - start,
        load_ns=load_ns,
        warm_ns=warm_ns,
        risks=risks,
        splits=splits,
        versions=versions,
    )
    (args.out / "session.json").write_text(live.encode(meta) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "tiny", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
