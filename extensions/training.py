"""Seeded image training and optional single-checkpoint restart decisions."""
from itertools import product
import os
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from datasets_local import load_data

T, D, H = 10, 80, 4
CUTS = tuple(range(15, D + 1, 5))
CELLS = tuple("_".join(s) for s in product(("digits", "fashion"), ("resmlp", "conv"), ("sgd", "adamw")))
BATCH = 64
SPLITS = ("pilot", "fit", "tune", "test", "shift", "timing", "warm", "smoke")


def seed_of(cell, split, index, wave=0):
    if type(index) is not int or type(wave) is not int or not 0 <= index < 10000 or not 0 <= wave < 100:
        raise ValueError("bad seed coordinates")
    return 400_000_000 + 1_000_000*wave + 100_000*SPLITS.index(split) + 10000*CELLS.index(cell) + index


class ResidualMLP(nn.Module):
    def __init__(self, side):
        super().__init__()
        self.start = nn.Sequential(nn.Flatten(), nn.Linear(side**2, 128), nn.GELU())
        self.block = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        self.end = nn.Linear(128, 10)

    def forward(self, x):
        x = self.start(x)
        return self.end(x + self.block(x))


def network(arch, side):
    if arch == "resmlp":
        return ResidualMLP(side)
    if arch != "conv":
        raise ValueError(arch)
    return nn.Sequential(nn.Conv2d(1, 12, 3, stride=2, padding=1), nn.GELU(),
                         nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.GELU(),
                         nn.Flatten(), nn.Linear(24*(side//4)**2, 64), nn.GELU(), nn.Linear(64, 10))


def tensors(dataset, device, root=None):
    if device == "mps" and (not torch.backends.mps.is_available() or
                             os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"):
        raise RuntimeError("GPU required and fallback must be off")
    x, y, u, v = load_data(dataset, root=root, validation_limit=320)
    # Fixed, unchanging monitoring panel. Validation accuracy is never a test claim.
    return tuple(torch.as_tensor(a, device=device) for a in (x, y, u[:320], v[:320]))


def vec(params):
    return torch.cat([p.reshape(-1) for p in params])


def gradient(model, x, y):
    loss = F.cross_entropy(model(x), y)
    g = torch.autograd.grad(loss, tuple(model.parameters()))
    return loss.detach(), vec(g).detach()


def curvature(model, x, y, g, seed, delta=.01):
    """Central gradient differences, no full Hessian and no parameter drift."""
    params = tuple(model.parameters())
    base = [p.detach().clone() for p in params]
    noise = torch.randn(len(g), generator=torch.Generator().manual_seed(seed), dtype=g.dtype).to(g.device)
    out = []
    try:
        for direction in (g, noise):
            v = direction / direction.norm().clamp(min=1e-12)
            perturbed = []
            for sign in (1., -1.):
                with torch.no_grad():
                    pieces = v.split([p.numel() for p in params])
                    for p, w, dv in zip(params, base, pieces):
                        p.copy_(w + sign*delta*dv.reshape_as(p))
                perturbed.append(gradient(model, x, y)[1])
            hv = (perturbed[0] - perturbed[1]) / (2*delta)
            out.extend((v @ hv, hv.norm()))
    finally:
        with torch.no_grad():
            for p, w in zip(params, base):
                p.copy_(w)
    return torch.stack(out)


def gradient_control(model, x, y, g):
    """Four additional training minibatches, no weight perturbation."""
    directions = []
    for j in range(1, 5):
        ids = torch.arange(j*BATCH, (j+1)*BATCH, device=x.device) % len(y)
        directions.append(gradient(model, x[ids], y[ids])[1])
    samples = torch.stack(directions)
    norms = samples.norm(dim=1)
    alignment = (samples @ g) / (norms*g.norm()).clamp(min=1e-12)
    return [norms.mean().item(), norms.std().item(), alignment.mean().item(), alignment.std().item()]


def attempt(cell, seed, data, target=2., scale=1., method="Record", policy=None,
            control=False, secondary=None):
    """Record a full first-hit path or deploy one rule and stop on its actual action."""
    x, y, u, v = data
    device = x.device
    _, arch, opt = cell.split("_")
    if device.type == "mps":
        torch.mps.synchronize()
    start = perf_counter()
    torch.manual_seed(seed)
    model = network(arch, x.shape[-1])
    if scale != 1:
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(scale)
    model.to(device)
    optimizer = (torch.optim.SGD(model.parameters(), lr=.08, momentum=.9) if opt == "sgd"
                 else torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01))
    batch = torch.randint(len(y), (D, BATCH), generator=torch.Generator().manual_seed(seed + 1_000_000_000))
    batch = batch.to(device)
    stop = D if policy is None else policy.choices[method].cutoff
    if stop not in CUTS:
        raise ValueError("cutoff is outside the monitored grid")
    observed, cheap, extra = [], [], []
    warned = solved = False
    auxiliary, state, prev = [], [], None
    for step in range(D + 1):
        if step % 5 == 0:
            with torch.no_grad():
                logits = model(u)
                val_loss = F.cross_entropy(logits, v).item()
                accuracy = (logits.argmax(1) == v).sum().item() / len(v)
            if not np.isfinite(val_loss):
                raise ArithmeticError("nonfinite loss")
            observed.append(accuracy)
            solved = accuracy >= target
            if solved or step == stop:
                break
            if method == "Progress" and step == T:
                action = policy.predict_one(method, [[accuracy]])
                if action not in (T, stop):
                    raise ValueError("progress decision differs from frozen cutoff")
                if action == T:
                    warned = True
                    break
            if step <= T and method not in ("Fixed", "Progress"):
                loss, g = gradient(model, x[:BATCH], y[:BATCH])
                cheap.extend((val_loss, accuracy, loss.item(), g.norm().item(),
                              vec(tuple(model.parameters())).detach().norm().item()))
                w = vec(tuple(model.parameters())).detach()
                if prev is not None:
                    dw, dg = w - prev[0], g - prev[1]
                    length = dw.norm().clamp(min=1e-12)
                    state.extend((length.item(), (dg.norm()/length).item(),
                                  ((dg @ dw)/length.square()).item()))
                prev = (w, g)
                if step == T:
                    for key in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
                        pieces = [buff[key] for buff in optimizer.state.values() if key in buff]
                        state.append(vec(pieces).norm().item() if pieces else 0.)
                    cheap.extend(state)
                    if method == "Record" or (method.endswith("Rich") and not control):
                        extra = curvature(model, x[:BATCH], y[:BATCH], g, seed + 2_000_000_000).tolist()
                    if method == "Record" or (method.endswith("Rich") and control):
                        auxiliary = gradient_control(model, x, y, g)
                    if control and method.endswith("Rich"):
                        extra = auxiliary
                    if policy is not None:
                        action = policy.predict_one(method, [cheap], [cheap+extra])
                        if action not in (T, stop):
                            raise ValueError("decision is outside the monitored grid")
                        if action == step:
                            warned = True
                            break
        optimizer.zero_grad(set_to_none=True)
        ids = batch[step]
        F.cross_entropy(model(x[ids]), y[ids]).backward()
        optimizer.step()
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = perf_counter() - start
    generalization = None
    if secondary is not None and solved:
        with torch.no_grad():
            a, b = secondary
            generalization = (model(a).argmax(1) == b).sum().item() / len(b)
    if not np.isfinite(cheap + extra + auxiliary).all():
        raise ArithmeticError("nonfinite signal")
    return dict(cell=cell, seed=seed, method=method, parameters=sum(p.numel() for p in model.parameters()),
                target=target, scale=scale, device=device.type, seconds=elapsed,
                hit=step if solved else None, stop=step, warning=warned,
                peak=max(observed), accuracy=observed, cheap=cheap if len(cheap)==24 else [],
                extra=extra, control=auxiliary, secondary=generalization)


if __name__ == "__main__":
    import json
    from pathlib import Path
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent / "pilot"
    root.mkdir(exist_ok=True)
    targets = {}
    with (root/"calibration.jsonl").open("w") as log:
        for cell in CELLS:
            data = tensors(cell.split("_")[0], "cpu")
            trials = [attempt(cell, seed_of(cell, "pilot", i), data) for i in range(12)]
            for r in trials:
                log.write(json.dumps(r, allow_nan=False)+"\n")
            targets[cell] = float(np.quantile([r["peak"] for r in trials], .25, method="lower"))
            print(cell, trials[0]["parameters"], targets[cell], sum(r["seconds"] for r in trials), flush=True)
    (root/"targets.json").write_text(json.dumps(targets, indent=2)+"\n")
