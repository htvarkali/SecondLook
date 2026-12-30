"""Timed training on fresh, class-balanced CIFAR subsets. No external services."""

import argparse
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import torch
from images import load
from training import CELLS, TASKS, batches, network, partition, sync

from screen import boundaries

ARMS = ("dense", "twin", "tail", "period", "one", "multi", "reuse", "pair")
TAIL = (6, 7, 9, 15)
PERIOD = ((8, 10, 12, 14, 16), tuple(range(9, 17)), (14, 16), (15, 16))
BANKS = {"one": 16, "multi": 16, "reuse": 1, "pair": 2}
LOOKS = (256, 1024, 3072)
N = 8000
DEVICE = "mps"
EXPECTED = {2400: ([275], [57, 270, 868]), 640: ([63], [9, 60, 214])}


def roster():
    for i in range(16):
        for j in range(4):
            c = (i + j) % 4
            rng = np.random.default_rng(71307 + 2 * c + i // 8)
            labels = rng.permutation(8)
            shift = int(rng.permutation(8)[i % 8])
            for arm in (0, 1, 7, 2, 6, 3, 5, 4):
                yield (*CELLS[c], 196000 + 1000 * c + i, ARMS[labels[(arm + shift) % 8]])


def split(y, classes):
    a, b, old, _ = partition(y, classes)
    rng = np.random.Generator(np.random.PCG64(70261))
    indices = np.stack([rng.permutation(np.flatnonzero(y == j)) for j in range(classes)])
    offset = 5200 // classes
    result = []
    for n in (3200, N, 2000):
        end = offset + n // classes
        result.append(indices[:, offset:end].reshape(-1))
        offset = end
    all_ids = np.concatenate([a, b, old, *result])
    if len(all_ids) != 18400 or np.unique(all_ids).size != 18400:
        raise ValueError("Unexpected or repeated indices")
    return result, hashlib.sha256(all_ids.astype("<i8").tobytes()).hexdigest()


def prepare(folder, task):
    x, y = load(task, folder)
    parts, digest = split(y, TASKS[task])

    def tensors(ids):
        z = torch.from_numpy(x[ids]).float().div_(127.5).sub_(1)
        return z.to(DEVICE), torch.from_numpy(y[ids]).to(DEVICE)

    return tuple(tensors(ids) for ids in parts), digest


def schedule(task, model, arm):
    c = CELLS.index((task, model))
    if arm == "period":
        return PERIOD[c]
    return tuple(range(TAIL[c] if arm == "tail" else 1, 17))


def orders(seed, arm):
    if arm not in BANKS:
        return None, None
    rng = np.random.default_rng(seed + 300000)
    size = BANKS[arm]
    bank = np.stack([rng.permutation(N) for _ in range(size)])
    assignment = np.arange(16) % size
    if size == 2:
        assignment = np.random.default_rng(seed + 400000).permutation(assignment)
    return bank, assignment.tolist()


def rule(target, arm):
    if arm not in BANKS:
        return [], []
    single = arm == "one"
    looks = [1024] if single else list(LOOKS)
    result = boundaries(N, target, looks)
    if result["cutoffs"] != EXPECTED[target][0 if single else 1]:
        raise ArithmeticError("Cutoffs do not match the freeze")
    return looks, result["cutoffs"]


def evaluate(net, data, order, looks, cuts):
    x, y = data
    left = 0
    count = 0
    stages = []
    words = []
    with torch.inference_mode():
        for t in [*looks, len(y)]:
            predictions = []
            scores = []
            for lo in range(left, t, 512):
                right = min(lo + 512, t)
                if order is None:
                    inputs, targets = x[lo:right], y[lo:right]
                else:
                    ids = order[lo:right]
                    inputs, targets = x.index_select(0, ids), y.index_select(0, ids)
                logits = net(inputs)
                scores.append(logits)
                good = logits.argmax(dim=1).eq(targets)
                predictions.append(good)
            valid = torch.isfinite(torch.cat(scores)).all()
            if not valid.item():
                raise ArithmeticError("Nonfinite validation logits")
            values = torch.cat(predictions).cpu().numpy()
            words.append(values)
            count += int(values.sum())
            stages.append(count)
            left = t
            if t != len(y) and count <= cuts[len(stages) - 1]:
                break
    bits = np.packbits(np.concatenate(words), bitorder="big").tobytes().hex()
    return dict(images=left, count=count, stages=stages, bits=bits)


def fingerprint(net):
    digest = hashlib.sha256()
    for p in net.parameters():
        a = p.detach().cpu().numpy()
        if not np.isfinite(a).all():
            raise ArithmeticError("Nonfinite final weights")
        digest.update(a.tobytes())
    return digest.hexdigest()


def attempt(key, data, *, warm=False):
    task, model, seed, arm = key
    train, validation, secondary = data
    sync(DEVICE)
    t0 = clock()
    target = 2400 if task == "cifar10" else 640
    torch.manual_seed(seed)
    net = network(model, TASKS[task]).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    indices = batches(seed, DEVICE)
    grid = schedule(task, model, arm)
    looks, cuts = rule(target, arm)
    if warm:  # Exercise all validation batch shapes on synthetic images.
        cuts = [-1] * len(looks)
    bank, assignment = orders(seed, arm)
    if bank is not None:
        bank = torch.from_numpy(bank).to(DEVICE)
    sync(DEVICE)
    setup = clock() - t0
    updates = monitor = 0
    checks = []
    solved = False
    x, y = train
    losses = []
    for j in range(1, 3 if warm else 17):
        tick = clock()
        net.train()
        for step in range(10 * (j - 1), 10 * j):
            idx = indices[step]
            opt.zero_grad(set_to_none=True)
            logits = net(x.index_select(0, idx))
            loss = torch.nn.functional.cross_entropy(logits, y.index_select(0, idx))
            losses.append(loss.detach())
            loss.backward()
            opt.step()
        sync(DEVICE)
        updates += clock() - tick
        if j not in grid:
            continue
        tick = clock()
        net.eval()
        order = None if bank is None else bank[assignment[j - 1]]
        record = evaluate(net, validation, order, looks, cuts)
        record["step"] = j * 10
        solved = record["images"] == N and record["count"] >= target
        sync(DEVICE)
        record["ns"] = clock() - tick
        monitor += record["ns"]
        checks.append(record)
        if solved:
            break
    sync(DEVICE)
    elapsed = clock() - t0
    # Audit after stopping. No audit value can affect a training decision.
    audit = clock()
    if not torch.stack(losses).cpu().isfinite().all().item():
        raise ArithmeticError("Nonfinite training loss")
    canonical = evaluate(net, validation, None, [], [])
    held = evaluate(net, secondary, None, [], [])
    weights = fingerprint(net)
    sync(DEVICE)
    return dict(
        task=task,
        model=model,
        seed=seed,
        arm=arm,
        stop=10 * j,
        solved=solved,
        target=target,
        wall_ns=elapsed,
        setup_ns=setup,
        update_ns=updates,
        validation_ns=monitor,
        images=sum(x["images"] for x in checks),
        checks=checks,
        secondary=held["count"],
        final_correct=canonical["count"],
        final_bits=canonical["bits"],
        weights=weights,
        audit_ns=clock() - audit,
    )


def warmup():
    torch.manual_seed(1209)
    for task, classes in TASKS.items():
        data = tuple(
            (
                torch.rand(n, 3, 32, 32).mul_(2).sub_(1).to(DEVICE),
                (torch.arange(n) % classes).to(DEVICE),
            )
            for n in (3200, N, 2000)
        )
        for model in ("plain", "residual"):
            for arm in ("dense", "one", "multi"):
                attempt((task, model, 39, arm), data, warm=True)


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


FROZEN = (
    "trial/PROTOCOL.md",
    "trial/live.py",
    "trial/screen.py",
    "trial/analyze.py",
    "trial/audit.py",
    "crossings/training.py",
    "crossings/images.py",
)


def check_sources(approved=None, root=Path(__file__).resolve().parents[1]):
    """Check the reviewed manifest before loading and at every attempt boundary."""
    path = root / "trial/SOURCES.json"
    if path.is_symlink():
        raise ValueError("Unexpected source manifest")
    expected = json.loads(path.read_bytes())
    if set(expected) != set(FROZEN) or (approved is not None and expected != approved):
        raise ValueError("Freeze manifest changed")
    for name in FROZEN:
        source = root / name
        if source.is_symlink() or hashlib.sha256(source.read_bytes()).hexdigest() != expected[name]:
            raise ValueError("Frozen source changed " + name)
    return expected


def collect(folder, out):
    approved = check_sources()
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0" or not torch.backends.mps.is_available():
        raise RuntimeError("Requires Apple MPS with fallback disabled")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("No automatic repeats or overwrites")
    torch.set_num_threads(1)
    start = clock()
    utc = now()
    inputs = {task: prepare(folder, task) for task in TASKS}
    sync(DEVICE)
    load_ns = clock() - start
    t = clock()
    warmup()
    warm_ns = clock() - t
    check_sources(approved)
    config = dict(
        utc=utc,
        load_ns=load_ns,
        warm_ns=warm_ns,
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=platform.python_version(),
        device=DEVICE,
        threads=1,
        machine=platform.machine(),
        system=platform.system(),
        splits={k: v[1] for k, v in inputs.items()},
        sources=approved,
    )
    (out / "run.json").write_text(encode(config) + "\n")
    log = out / "attempts.jsonl"
    with log.open("x") as f:
        for index, key in enumerate(roster(), 1):
            check_sources(approved)
            print("begin", index, *key, flush=True)
            row = attempt(key, inputs[key[0]][0])
            f.write(encode(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
            check_sources(approved)
            print("end", index, round(row["wall_ns"] / 1e9, 3), flush=True)
    finish = dict(
        utc=now(),
        benchmark_ns=clock() - start,
        count=index,
        sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
    )
    (out / "done.json").write_text(encode(finish) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    collect(args.data, args.out)
