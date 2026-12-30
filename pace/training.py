"""CPU validation scheduling on the fixed impact tasks and progress panels."""
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from time import perf_counter_ns as tick

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from impact import training as baseline
from impact.data import panels
from impact.training import BATCH, D, TASKS


GRID = frozenset(range(0, D + 1, 5))
PILOT = Path(baseline.__file__).with_name("pilot.json")
PILOT_SHA = "e9a9183b6a3eee72df70a81ad4356ea7ce67f09e7876584160f714513b891ef1"


@lru_cache(maxsize=2)
def _inputs(task, directory):
    raw = PILOT.read_bytes()
    if sha256(raw).hexdigest() != PILOT_SHA:
        raise ValueError("Impact calibration changed")
    target = json.loads(raw)[task]["target"]
    data = panels(task, directory)
    if len(data[1][1]) != 520 or not 0 < target <= 520:
        raise ValueError("Unexpected progress panel or target")
    return data, target


def load(task, root=None):
    """Cache verified tensors and target once per task and archive directory."""
    if task not in TASKS:
        raise ValueError("Unknown impact task")
    if root is None:
        root = os.getenv("IMPACT_DATA")
    if not root:
        raise ValueError("Set IMPACT_DATA or supply root")
    return _inputs(task, Path(root).resolve())


def run(task, seed, policy, lr=0.003, *, root=None, evaluate=False, shadow=False):
    """Time an AdamW attempt through a detected hit or 80 updates.

    None monitors every fifth step. A frozenset specifies static checks. A
    callable receives (step, stats, previous) at steps 5, 10, ... while live.
    Its two lists are snapshots. Each stats entry is the pre-update batch
    mean loss and number correct out of 64. Previous holds only paid progress
    checks, as (step, number correct out of 520). Always check 0 and 80.

    The result includes these histories as stats and checks, the integer
    target, completed updates as steps, and the first observed hit step
    (None on failure). Static runs collect no batch stats. elapsed_ns covers
    initialization, batch selection, training, policy and validation.
    validation_ns is the time spent in progress checks within elapsed_ns.
    holdout is secondary accuracy after timing on a hit only if evaluate=True.

    Set shadow=True only for a full passive trajectory. This records
    the first hit but continues until the horizon, with no holdout scoring.
    """
    if shadow and (evaluate or policy is not None):
        raise ValueError("A shadow requires full checks without holdout")
    if type(seed) is not int or not 0 <= seed <= 2**63-1-1_000_000_000:
        raise ValueError("Invalid training seed")
    if not isfinite(lr) or lr <= 0:
        raise ValueError("Invalid learning rate")
    adaptive = callable(policy)
    if policy is not None and not adaptive:
        if not isinstance(policy, frozenset) or any(type(i) is not int or i not in GRID for i in policy):
            raise ValueError("Expected a frozen subset of the five-step grid")
    ((x, y), (u, v), secondary), target = load(task, root)
    start = tick()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.shape[1], 128), nn.GELU(), nn.Linear(128, 64),
                              nn.GELU(), nn.Linear(64, 26)).float()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    batches = torch.randint(len(y), (D, BATCH), generator=torch.Generator().manual_seed(
        seed + 1_000_000_000))
    checks, stats = [], []
    validation_ns = 0
    hit = None
    for step in range(D+1):
        if step % 5 == 0:
            if adaptive and step:
                decision = policy(step, stats.copy(), checks.copy())
                if not isinstance(decision, (bool, np.bool_)):
                    raise TypeError("Validation policy must return a boolean")
                inspect = bool(decision) or step == D
            else:
                inspect = step in (0, D) or policy is None or step in policy
            if inspect:
                before = tick()
                with torch.no_grad():
                    logits = model(u)
                    loss = F.cross_entropy(logits, v).item()
                    correct = (logits.argmax(1) == v).sum().item()
                if not isfinite(loss):
                    raise ArithmeticError("Nonfinite progress loss")
                checks.append((step, correct))
                validation_ns += tick()-before
                if correct >= target and hit is None:
                    hit = step
                    if not shadow:
                        break
            if step == D:
                break
        ids = batches[step]
        opt.zero_grad(set_to_none=True)
        scores = model(x[ids])
        labels = y[ids]
        objective = F.cross_entropy(scores, labels)
        if adaptive:
            value = objective.detach().item()
            if not isfinite(value):
                raise ArithmeticError("Nonfinite minibatch loss")
            stats.append((value, (scores.detach().argmax(1) == labels).sum().item()))
        objective.backward()
        opt.step()
    elapsed = tick()-start
    holdout = None
    if evaluate and hit is not None:
        with torch.no_grad():
            a, b = secondary
            holdout = (model(a).argmax(1) == b).sum().item()/len(b)
    return dict(task=task, seed=seed, lr=lr, target=target, steps=step, hit=hit,
                checks=checks, holdout=holdout, stats=stats, elapsed_ns=elapsed,
                validation_ns=validation_ns)
