"""Passive, fully observed CIFAR trajectories, one start at a time."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from images import load

TASKS = {"cifar10": 10, "cifar100": 100}
CELLS = tuple((task, model) for task in TASKS for model in ("plain", "residual"))
STARTS = 16
TRAIN_SIZE = 3200
PANEL_SIZE = 1000
BATCH = 64
INTERVALS = 16
CHUNK = 10


def plan():
    for rep in range(STARTS):
        for slot in range(len(CELLS)):
            cell = (rep + slot) % len(CELLS)
            yield (*CELLS[cell], 84000 + 1000 * cell + rep)


def partition(y, classes):
    if y.shape != (50000,) or not np.array_equal(
        np.bincount(y), np.full(classes, 50000 // classes)
    ):
        raise ValueError("Unexpected training labels")
    rng = np.random.Generator(np.random.PCG64(70261))
    indices = np.stack([rng.permutation(np.flatnonzero(y == i)) for i in range(classes)])
    p, n = PANEL_SIZE // classes, TRAIN_SIZE // classes
    a, b, train = (
        part.reshape(-1)
        for part in (indices[:, :p], indices[:, p : 2 * p], indices[:, 2 * p : 2 * p + n])
    )
    joined = np.concatenate((a, b, train))
    if np.unique(joined).size != 2 * PANEL_SIZE + TRAIN_SIZE:
        raise ValueError("Overlap in class-balanced splits")
    return a, b, train, sha256(joined.astype("<i8").tobytes()).hexdigest()


@dataclass
class Data:
    a: tuple
    b: tuple
    train: tuple
    digest: str


def prepare(task, folder, device):
    x, y = load(task, folder)
    a, b, train, digest = partition(y, TASKS[task])

    def select(ids):
        inputs = torch.from_numpy(x[ids]).float().div_(127.5).sub_(1)
        labels = torch.from_numpy(y[ids])
        return inputs.to(device), labels.to(device)

    return Data(select(a), select(b), select(train), digest)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1)
        )

    def forward(self, x):
        return F.relu(x + self.branch(x))


def network(model, classes):
    if model not in ("plain", "residual"):
        raise ValueError("Unknown architecture")
    layers = []
    previous = 3
    for width in (24, 32, 64):
        layers.extend((nn.Conv2d(previous, width, 3, stride=2, padding=1), nn.ReLU()))
        if model == "residual" and width in (32, 64):
            layers.append(Residual(width))
        previous = width
    return nn.Sequential(*layers, nn.AvgPool2d(2), nn.Flatten(), nn.Linear(256, classes))


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def evaluate(net, panel, device, loss=False):
    x, y = panel
    sync(device)
    start = perf_counter_ns()
    with torch.inference_mode():
        # Aggregate per-example losses on CPU in float64, forward pass in float32.
        outputs = []
        for i in range(0, len(y), 512):
            logits = net(x[i : i + 512])
            labels = y[i : i + 512]
            if loss:
                outputs.append(F.cross_entropy(logits, labels, reduction="none"))
            else:
                outputs.append(logits.argmax(dim=1).eq(labels))
        values = torch.cat(outputs).cpu().numpy()
        sync(device)
        elapsed = perf_counter_ns() - start
    if loss:
        value = float(values.mean(dtype=np.float64))
        if not np.isfinite(value):
            raise ArithmeticError("Nonfinite empirical loss")
        return value, elapsed
    return int(values.sum()), np.packbits(values, bitorder="big").tobytes().hex(), elapsed


def batches(seed, device):
    rng = np.random.Generator(np.random.PCG64(seed))
    total = INTERVALS * CHUNK * BATCH
    indices = np.concatenate(
        [rng.permutation(TRAIN_SIZE) for _ in range((total + TRAIN_SIZE - 1) // TRAIN_SIZE)]
    )
    return torch.from_numpy(indices[:total].reshape(-1, BATCH)).to(device)


def run(task, model, seed, data, device):
    sync(device)
    start = perf_counter_ns()
    torch.manual_seed(seed)
    net = network(model, TASKS[task]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    order = batches(seed, device)
    inputs, targets = data.train
    record = dict(
        task=task,
        model=model,
        seed=seed,
        split_sha256=data.digest,
        parameters=sum(p.numel() for p in net.parameters()),
        update_ns=[],
        a_hits=[],
        b_hits=[],
        a_bits=[],
        b_bits=[],
        a_ns=[],
        b_ns=[],
        train_ce=[],
        audit_ns=[],
    )
    sync(device)
    record["setup_ns"] = perf_counter_ns() - start
    for j in range(INTERVALS + 1):
        if j:
            net.train()
            sync(device)
            t = perf_counter_ns()
            for step in range((j - 1) * CHUNK, j * CHUNK):
                ids = order[step]
                opt.zero_grad(set_to_none=True)
                logits = net(inputs.index_select(0, ids))
                loss = F.cross_entropy(logits, targets.index_select(0, ids))
                loss.backward()
                opt.step()
            sync(device)
            record["update_ns"].append(perf_counter_ns() - t)
        net.eval()
        for name in ("a", "b"):
            hits, bits, ns = evaluate(net, getattr(data, name), device)
            record[name + "_hits"].append(hits)
            record[name + "_bits"].append(bits)
            record[name + "_ns"].append(ns)
        ce, ns = evaluate(net, data.train, device, loss=True)
        record["train_ce"].append(ce)
        record["audit_ns"].append(ns)
    sync(device)
    record["wall_ns"] = perf_counter_ns() - start
    return record


def check_device(device):
    """Use synthetic tensors only, before reading any data files."""
    if device not in ("cpu", "mps"):
        raise ValueError("Unsupported device")
    torch.manual_seed(385)

    def random_panel(n):
        return (torch.randn(n, 3, 32, 32).to(device), (torch.arange(n) % 100).to(device))

    data = Data(random_panel(1000), random_panel(1000), random_panel(3200), "synthetic")
    for model in ("plain", "residual"):
        row = run("cifar100", model, 119, data, device)
        if len(row["train_ce"]) != 17 or len(row["update_ns"]) != 16:
            raise RuntimeError("Incomplete device check")
        print(model, row["wall_ns"] / 1e9, "s", row["parameters"], "parameters", flush=True)
