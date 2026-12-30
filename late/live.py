"""One-shot late-grid measurements with frozen source and input checks."""

import argparse
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import PIL
import scipy
import torch
from torch.nn.functional import cross_entropy

from calibrate import fit
from images import load as cifar
from tiny_images import load as tiny
from training import network

TASKS = ("noisy100", "tiny200")
ARMS = ("tail", "twin", "screen", "stride")
ROOT = Path(__file__).resolve().parents[1]
SHARED = ("crossings/training.py", "crossings/images.py", "trial/screen.py")
BASE = ["late/" + p for p in ("PROTOCOL.md", "live.py", "tiny_images.py", "calibrate.py")] + list(
    SHARED
)
EXTRA = [
    "late/" + p
    for p in (
        "verify.py",
        "analysis.py",
        "audit.py",
        "calibration/policy.json",
        "calibration/paths.jsonl",
        "calibration/session.json",
    )
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def guard(pin, root=ROOT):
    for name, value in pin.items():
        p = root / name
        if p.is_symlink() or digest(p.read_bytes()) != value:
            raise ValueError(f"Source changed {name}")


def sources(phase, root=ROOT):
    names = BASE + (EXTRA if phase == "test" else [])
    manifest = root / "late" / (phase + ".json")
    raw = manifest.read_bytes()
    files = json.loads(raw)
    if set(files) != set(names):
        raise ValueError("Unexpected manifest")
    files[str(manifest.relative_to(root))] = digest(raw)
    guard(files, root)
    return files


def roster():
    for i in range(16):
        for d in (i % 2, 1 - i % 2):
            rng = np.random.default_rng(75300 + 10 * d + i // 4)
            names = rng.permutation(4)
            shift = int(rng.permutation(4)[i % 4])
            for v in (0, 1, 3, 2):
                yield TASKS[d], 281000 + 1000 * d + i, ARMS[names[(shift + v) % 4]]


def schedule(policy, arm):
    if arm == "develop":
        return list(range(10, 241, 10))
    if arm not in ARMS:
        raise ValueError("Bad arm")
    stride = 20 if arm == "stride" else 10
    return list(range(policy["start"], 240, stride)) + [240]


def split(y, d):
    c = 100 * (1 + d)
    if y.shape != ((50000 if d == 0 else 24000),) or not np.all(
        np.bincount(y, minlength=c) == np.full(c, len(y) // c)
    ):
        raise ValueError("Invalid counts")
    rng = np.random.default_rng((70261, 70362)[d])
    byclass = np.stack([rng.permutation(np.flatnonzero(y == label)) for label in range(c)])
    n = 184 if d == 0 else 0
    old = byclass[:, :n].reshape(-1)
    parts = []
    for size in (12000, 6000, 2000):
        parts.append(byclass[:, n : n + size // c].reshape(-1))
        n += size // c
    ids = np.concatenate([old, *parts])
    if len(np.unique(ids)) != len(old) + 20000:
        raise ValueError("Incomplete or overlapping panels")
    return parts, digest(ids.astype("<i8").tobytes())


def prepare(d, args):
    x, y = cifar("cifar100", args.cifar) if d == 0 else tiny(args.tiny)
    parts, key = split(y, d)
    noise = np.random.default_rng(73019)
    data = []
    for idx in parts:
        pixels = x[idx].astype(np.float32)
        if d == 0:
            pixels += 32 * noise.standard_normal(pixels.shape, dtype=np.float32)
            np.clip(pixels, 0, 255, out=pixels)
        inputs = torch.from_numpy(pixels).div_(127.5).sub_(1).to("mps")
        data.append((inputs, torch.from_numpy(y[idx].astype(np.int64)).to("mps")))
    return data, key


def batches(seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(12000) for _ in range(2)])[: 240 * 64].reshape(240, 64)


def evaluation(model, panel, policy=None):
    x, y = panel
    left = 0
    counts = []
    words = []
    with torch.inference_mode():
        for right in [policy["prefix"], len(y)] if policy else [len(y)]:
            scores = torch.cat([model(x[i : min(i + 512, right)]) for i in range(left, right, 512)])
            if not torch.isfinite(scores).all().item():
                raise ValueError("Invalid outputs")
            bits = (scores.argmax(dim=1) == y[left:right]).cpu().numpy()
            words.append(bits)
            counts.append((counts[-1] if counts else 0) + int(bits.sum()))
            left = right
            if right < len(y) and counts[-1] <= policy["cutoff"]:
                break
    return dict(
        stages=counts,
        images=left,
        count=counts[-1],
        bits=np.packbits(np.concatenate(words), bitorder="big").tobytes().hex(),
    )


def attempt(task, seed, arm, data, policy=None, warm=False):
    x, y = data[0]
    panel = data[1]
    target = policy["target"] if policy else 6001
    sync = torch.mps.synchronize
    sync()
    start = clock()
    torch.manual_seed(seed)
    net = network("plain", 100 * (1 + TASKS.index(task))).to("mps")
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    indices = torch.from_numpy(batches(seed)).to("mps")
    if arm == "screen":
        order = torch.from_numpy(np.random.default_rng(seed + 500000).permutation(6000)).to("mps")
        panel = tuple(t.index_select(0, order) for t in panel)
    grid = set(schedule(policy, arm))
    sync()
    setup = clock() - start
    updates = validation = 0
    solved = False
    losses = []
    checks = []
    for step in range(10, 21 if warm else 241, 10):
        tick = clock()
        net.train()
        for b in range(step - 10, step):
            idx = indices[b]
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(net(x.index_select(0, idx)), y.index_select(0, idx))
            losses.append(loss.detach())
            loss.backward()
            opt.step()
        sync()
        updates += clock() - tick
        if step not in grid:
            continue
        tick = clock()
        net.eval()
        record = evaluation(net, panel, policy if arm == "screen" else None)
        solved = record["images"] == 6000 and record["count"] >= target
        sync()
        record.update(step=step, ns=clock() - tick)
        validation += record["ns"]
        checks.append(record)
        if solved:
            break
    sync()
    wall = clock() - start
    audit = clock()
    if not torch.isfinite(torch.stack(losses)).all().item():
        raise ValueError("Training loss was nonfinite")
    if arm == "develop":
        return dict(task=task, seed=seed, wall_ns=wall, counts=[z["count"] for z in checks])
    full = evaluation(net, data[1])
    held = evaluation(net, data[2])
    weights = hashlib.sha256()
    for p in net.parameters():
        a = p.detach().cpu().numpy()
        if not np.isfinite(a).all():
            raise ValueError("Invalid weights")
        weights.update(a.tobytes())
    sync()
    return dict(
        task=task,
        seed=seed,
        arm=arm,
        stop=step,
        solved=solved,
        wall_ns=wall,
        setup_ns=setup,
        update_ns=updates,
        validation_ns=validation,
        audit_ns=clock() - audit,
        images=sum(z["images"] for z in checks),
        secondary=held["count"],
        target=target,
        final_correct=full["count"],
        final_bits=full["bits"],
        weights=weights.hexdigest(),
        checks=checks,
    )


def warmup():
    for d, task in enumerate(TASKS):
        torch.manual_seed(3511 + d)
        data = [
            (
                torch.rand(n, 3, 32, 32).mul_(2).sub_(1).to("mps"),
                (torch.arange(n) % (100 + 100 * d)).to("mps"),
            )
            for n in (12000, 6000, 2000)
        ]
        for arm in ("tail", "screen"):
            attempt(
                task, 394, arm, data, dict(target=6001, start=10, prefix=2048, cutoff=-1), warm=True
            )


def fit_paths(paths):
    policies = {}
    for d, task in enumerate(TASKS):
        part = [p for p in paths if p["task"] == task]
        if len(paths) != 12 or [p["seed"] for p in part] != list(
            range(271000 + 1000 * d, 271006 + 1000 * d)
        ):
            raise ValueError("Development roster changed")
        policies[task] = fit(task, [p["counts"] for p in part])
    return policies


def run(args):
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Apple MPS without CPU fallback required")
    phase = args.phase
    pin = sources(phase)
    policies = {}
    if phase == "test":
        cal = ROOT / "late/calibration"
        policies = json.loads((cal / "policy.json").read_bytes())
        paths = [json.loads(s) for s in (cal / "paths.jsonl").read_bytes().splitlines()]
        if policies != fit_paths(paths):
            raise ValueError("Policy changed")
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    utc = datetime.now(timezone.utc).isoformat()
    begin = clock()
    inputs = {task: prepare(d, args) for d, task in enumerate(TASKS)}
    torch.mps.synchronize()
    load_ns = clock() - begin
    t = clock()
    warmup()
    warm_ns = clock() - t
    guard(pin)
    dev = phase == "develop"
    batches_to_run = (
        [(task, 271000 + 1000 * d + i, "develop") for i in range(6) for d, task in enumerate(TASKS)]
        if dev
        else roster()
    )
    receipt = out / ("paths.jsonl" if dev else "attempts.jsonl")
    paths = []
    with receipt.open("x") as f:
        for n, key in enumerate(batches_to_run, 1):
            guard(pin)
            print("begin", n, *key, flush=True)
            row = attempt(*key, inputs[key[0]][0], policies.get(key[0]))
            f.write(encode(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
            guard(pin)
            if dev:
                paths.append(row)
            print("end", n, round(row["wall_ns"] / 1e9, 3), flush=True)
    fit_ns = 0
    if dev:
        t = clock()
        policies = fit_paths(paths)
        fit_ns = clock() - t
        (out / "policy.json").write_text(encode(policies) + "\n")
    guard(pin)
    info = dict(
        phase=phase,
        utc=utc,
        count=n,
        elapsed_ns=clock() - begin,
        load_ns=load_ns,
        warm_ns=warm_ns,
        fit_ns=fit_ns,
        sha256=digest(receipt.read_bytes()),
        policies=policies,
        files=pin,
        splits={task: v[1] for task, v in inputs.items()},
        device="mps",
        torch=str(torch.__version__),
        pillow=PIL.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        threads=torch.get_num_threads(),
    )
    (out / "session.json").write_text(encode(info) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("develop", "test"))
    p.add_argument("--cifar", type=Path, required=True)
    p.add_argument("--tiny", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
