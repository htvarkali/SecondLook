"""Shared constants for the single intervention study."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "cache"
sys.path.insert(0, str(CACHE))
FREEZE = CACHE / "development" / "freeze.json"
FROZEN = "0e620e7adc8f36398c09ec4271a72e8dec408adcaaf341f30a679ec3a1c3c2c6"
TASKS = ("fashion", "kmnist")
COMMON = ("full", "uniform", "votes", "union", "bet", "single", "margin", "legacy")
LATER = ("late", "late_uniform", "late_single", "late_margin")
ARMS = COMMON + LATER
REPEATS = 2 * len(ARMS)
SOURCE = ("fast/collect.py", "fast/cutoff.cpp", "fast/cutoff.py", "fast/design.py",
          "fast/PROTOCOL.md", "fast/analyze_fast.py", "cache/audit.py", "priority/analyze.py")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings():
    if sha(FREEZE) != FROZEN:
        raise ValueError("Modified policy file")
    meta = json.loads(FREEZE.read_bytes())
    for name, digest in meta["signature"]["files"].items():
        if sha(HERE.parent/name) != digest:
            raise ValueError("Modified dependency " + name)
    return meta


def underlying(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return "margin" if arm == "legacy" else arm.removeprefix("late_")


def policy(plan, arm):
    return dict(plan, start=plan["late"]) if arm in LATER else plan


def orders(task):
    rng = np.random.default_rng(151001 + TASKS.index(task))
    for _ in range(2):
        permutation = rng.permutation(ARMS)
        for j in rng.permutation(len(ARMS)):
            yield np.roll(permutation, j).tolist()


def seed(task, i):
    return 141000 + TASKS.index(task)*1000 + i*10
