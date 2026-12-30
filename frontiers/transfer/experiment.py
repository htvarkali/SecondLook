"""Single-start Wine records and reproducible pilot calibration. No study runner."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from extensions.training import BATCH, D, T, curvature, gradient, gradient_control, vec


CELLS = ("wine_mlp_sgd", "wine_mlp_adamw")
SPLITS = ("pilot", "smoke", "fit", "tune", "test", "shift")
HERE = Path(__file__).resolve().parent
TARGET_SHA = "ad8bf6e341a7d12c47cf4df1d4419289152f8d8a59e90d0cba27565d3d6274d4"
DATA_SHA = "3a28849ef2366c4b9d4e382b3fa5624a66f693c04d7fdcf43c529bbb0bb338d7"
ORDER_SHA = "975f7312e01c6278241516d8fbffe118459d090b80a1befaec92f489dd5ab5de"


def seed_of(cell, split, index):
    if type(index) is not int or not 0 <= index < (12 if split == "pilot" else 10000):
        raise ValueError("invalid attempt index")
    return 590_000_000 + SPLITS.index(split)*100_000 + CELLS.index(cell)*10_000 + index


def partitions(y):
    train, rest = train_test_split(np.arange(len(y)), test_size=72, stratify=y,
                                   random_state=38821)
    progress, secondary = train_test_split(rest, test_size=36, stratify=y[rest],
                                          random_state=38822)
    ids = train, progress, secondary
    if sha256(np.concatenate(ids).astype("<i8").tobytes()).hexdigest() != ORDER_SHA:
        raise ValueError("Wine partition drift")
    return ids


@lru_cache(maxsize=1)
def panels():
    x, y = load_wine(return_X_y=True)
    if sha256(x.astype("<f8").tobytes()+y.astype("<i8").tobytes()).hexdigest() != DATA_SHA:
        raise ValueError("Wine input drift")
    ids = partitions(y)
    scaler = StandardScaler().fit(x[ids[0]])
    return tuple((torch.from_numpy(scaler.transform(x[i]).astype(np.float32)),
                  torch.from_numpy(y[i].astype(np.int64))) for i in ids)


def _observe(model, opt, x, y, loss, accuracy, previous, cheap, state, step):
    """Use the image study's feature order and the same fixed 64-example batch."""
    batch_loss, g = gradient(model, x[:BATCH], y[:BATCH])
    w = vec(tuple(model.parameters())).detach()
    cheap.extend([loss, accuracy, batch_loss.item(), g.norm().item(), w.norm().item()])
    if previous is not None:
        dw, dg = w - previous[0], g - previous[1]
        length = dw.norm().clamp(min=1e-12)
        state.extend([length.item(), (dg.norm()/length).item(), ((dg @ dw)/length.square()).item()])
    if step == T:
        for key in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
            parts = [st[key] for st in opt.state.values() if key in st]
            state.append(vec(parts).norm().item() if parts else 0.)
        cheap.extend(state)
    return w, g


def _secondary(model, panel, split, hit):
    """Describe the state at its first hit. Never score an unsuccessful attempt."""
    if hit is None or split not in ("test", "shift"):
        return None
    with torch.no_grad():
        x, y = panel
        return (model(x).argmax(1) == y).sum().item() / len(y)


def _record(cell, split, index, target, *, probes=True):
    seed = seed_of(cell, split, index)
    (x, y), (u, v), secondary = panels()
    start = perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = nn.Sequential(nn.Linear(13, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(),
                              nn.Linear(32, 3)).float()
    scale = .5 if split == "shift" else 1.
    if scale != 1.:
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(scale)
    opt = (torch.optim.SGD(model.parameters(), lr=.08, momentum=.9) if cell == CELLS[0]
           else torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01))
    batches = torch.randint(len(y), (D, BATCH), generator=torch.Generator().manual_seed(
        seed + 1_000_000_000))
    previous, hit = None, None
    history, cheap, state, extra, control = [], [], [], [], []
    for step in range(D + 1):
        if step % 5 == 0:
            with torch.no_grad():
                logits = model(u)
                loss = F.cross_entropy(logits, v).item()
                accuracy = (logits.argmax(1) == v).sum().item() / len(v)
            if not np.isfinite(loss):
                raise ArithmeticError("nonfinite progress loss")
            history.append(accuracy)
            if accuracy >= target:
                hit = step
                break
            if step == D:
                break
            if step <= T and probes:
                previous = _observe(model, opt, x, y, loss, accuracy, previous, cheap, state, step)
                if step == T:
                    g = previous[1]
                    extra = curvature(model, x[:BATCH], y[:BATCH], g, seed + 2_000_000_000).tolist()
                    control = gradient_control(model, x, y, g)
        ids = batches[step]
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x[ids]), y[ids]).backward()
        opt.step()
    elapsed = perf_counter() - start
    if not np.isfinite(cheap + extra + control).all():
        raise ArithmeticError("nonfinite signal")
    heldout = _secondary(model, secondary, split, hit)
    return dict(cell=cell, seed=seed, split=split, index=index, method="Record", device="cpu",
                parameters=sum(p.numel() for p in model.parameters()), target=target, scale=scale,
                seconds=elapsed, hit=hit, stop=step, warning=False, peak=max(history), accuracy=history,
                cheap=cheap if len(cheap) == 24 else [], extra=extra, control=control,
                secondary=heldout)


def attempt(cell, split, index):
    """One record through first monitored hit or deadline at the frozen target."""
    seed_of(cell, split, index)
    raw = (HERE / "targets.json").read_bytes()
    if sha256(raw).hexdigest() != TARGET_SHA:
        raise ValueError("Wine target file drift")
    return _record(cell, split, index, json.loads(raw)[cell])


def calibrate():
    """Run exactly the 12 disposable pilot indices per setting, using only progress."""
    counts, goals = {}, {}
    for cell in CELLS:
        rows = [_record(cell, "pilot", i, 2.) for i in range(12)]
        counts[cell] = [[round(a*36) for a in r["accuracy"]] for r in rows]
        goals[cell] = sorted(r["peak"] for r in rows)[2]
    return counts, goals


if __name__ == "__main__":
    torch.set_num_threads(1)
    curves, targets = calibrate()
    for name, value in (("pilot", curves), ("targets", targets)):
        if value != json.loads((HERE / f"{name}.json").read_text()):
            raise RuntimeError(f"{name} does not reproduce, frozen files unchanged")
    print("Verified 24 calibration curves and two frozen Wine targets")
