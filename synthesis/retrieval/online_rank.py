"""Frozen-catalog Hit@10 with exact invalidation by user. Apple silicon, macOS 15+."""
import ctypes as ct
from operator import index
from pathlib import Path
import subprocess
import weakref

import numpy as np

from rank import _array, _check

POLICIES = ("Census", "Dirty", "Lazy", "Witness", "EagerWitness", "Stack", "Recent",
            "Rescan", "Reserve")
_lib = None


class _Result(ct.Structure):
    _fields_ = [("passed", ct.c_int), ("hits", ct.c_int), ("rows", ct.c_int),
                ("reused", ct.c_int), ("slack", ct.c_int), ("pairs", ct.c_int64)]


def build(path):
    global _lib
    if _lib is not None:
        return _lib
    path = Path(path).resolve()
    if path.is_dir():
        path = path/"online.dylib"
    source = Path(__file__).resolve().with_name("online.cpp")
    subprocess.run(["clang++", "-std=c++17", "-O3", "-ffp-contract=off",
                    "-mmacosx-version-min=15.0", "-dynamiclib", str(source),
                    "-framework", "Accelerate", "-o", str(path)], check=True)
    lib = ct.CDLL(str(path))
    ptr, num = ct.c_void_p, ct.c_int
    lib.fit_items.argtypes = [ptr, num, num, ct.c_uint, ct.c_float, ptr, num]
    lib.online_create.argtypes = [ct.POINTER(ptr), ptr, num, num, ptr, ptr, ct.c_float, num]
    lib.online_advance.argtypes = [ptr, ptr, num]
    lib.online_check.argtypes = [ptr, num, ct.POINTER(_Result)]
    lib.online_destroy.argtypes = [ptr]
    lib.online_destroy.restype = None
    for f in (lib.fit_items, lib.online_create, lib.online_advance, lib.online_check):
        f.restype = ct.c_char_p
    _lib = lib
    return lib


def _validate(users, items, seed):
    if _lib is None:
        raise RuntimeError("Call build(path) first")
    if not (0 < index(users) < 2**26 and 0 < index(items) <= 65536 and 0 <= index(seed) < 2**32):
        raise ValueError("Unsupported dimensions or seed")


def pretrain(users, items, seed, rate, triples):
    _validate(users, items, seed)
    table = np.empty((items, 32), dtype=np.float32)
    _check(_lib.fit_items(table.ctypes.data, users, items, seed, rate,
                          _array(triples, 3), len(triples)))
    return table


class Engine:
    """All users start at zero, independent of seed. Each row has one held-out target."""

    def __init__(self, items, seed, targets, popular, rate, policy):
        self.n = len(targets)
        _validate(self.n, len(items), seed)
        if targets.ndim != 1 or popular.shape != (len(items),):
            raise ValueError("Expected one-dimensional targets and movie permutation")
        targets = np.ascontiguousarray(targets)
        popular = np.ascontiguousarray(popular)
        self.handle = ct.c_void_p()
        _check(_lib.online_create(ct.byref(self.handle), _array(items, 32, np.float32),
                                  len(items), self.n, _array(targets[:, None], 1),
                                  _array(popular[:, None], 1), rate, POLICIES.index(policy)))
        self.close = weakref.finalize(self, _lib.online_destroy, self.handle)

    def advance(self, events):
        if not self.close.alive:
            raise RuntimeError("Engine closed")
        _check(_lib.online_advance(self.handle, _array(events, 6), len(events)))

    def check(self, target):
        if not self.close.alive:
            raise RuntimeError("Engine closed")
        target = index(target)
        if not 0 <= target <= self.n:
            raise ValueError("Invalid hit target")
        out = _Result()
        _check(_lib.online_check(self.handle, target, ct.byref(out)))
        return dict(passed=bool(out.passed), hits=out.hits, rows=out.rows, pairs=out.pairs,
                    reused=out.reused, slack=out.slack)
