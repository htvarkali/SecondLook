"""Frozen split and ordering of the cross-campaign cache transfer."""
from pathlib import Path
import hashlib
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fast"))
import analyze_fast as af
from design import TASKS, FROZEN, settings, sha, SOURCE as BASE

ARMS = ("full","late","uniform","votes","union","bet","single","margin","legacy","python_uniform")
REPEATS = 20
SOURCE = BASE+("warm/design_warm.py","warm/runner.py","warm/analysis.py","warm/PROTOCOL.md")
N = 12_288


def key_digest(table):
    return hashlib.sha256(np.asarray(table,dtype="<u4").tobytes()).hexdigest()


def alias(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return "uniform" if arm=="python_uniform" else arm


def orders(task):
    rng = np.random.default_rng(171001+TASKS.index(task))
    for _ in range(2):
        permutation = rng.permutation(ARMS)
        for j in rng.permutation(len(ARMS)):
            yield np.roll(permutation,j).tolist()


def seed(task,i):
    return 161000+TASKS.index(task)*1000+i*10


def indices(task):
    return np.random.default_rng(172001+TASKS.index(task)).permutation(60000-2*N)


def split_digest(task):
    parent = np.random.default_rng(945910+TASKS.index(task)).permutation(60000)[:60000-2*N]
    return key_digest(parent[indices(task)])
