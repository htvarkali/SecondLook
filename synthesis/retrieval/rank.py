"""Single-threaded exact quantized retrieval, on Apple silicon with macOS 15+."""
import ctypes as ct
from operator import index
from pathlib import Path
import subprocess
import weakref

import numpy as np

_lib = None
_MODES = ("matrix", "nested", "row", "priority")


class _Result(ct.Structure):
    _fields_ = [("pass_count", ct.c_int), ("passed", ct.c_int), ("measured", ct.c_int),
                ("pairs", ct.c_int64)]


def build(path):
    """Compile once in this process. Path is a dylib filename or existing directory."""
    global _lib
    if _lib is not None:
        return _lib
    path = Path(path).resolve()
    if path.is_dir():
        path = path / "rank.dylib"
    source = Path(__file__).resolve().with_suffix(".cpp")
    subprocess.run(["clang++", "-std=c++17", "-O3", "-ffp-contract=off",
                    "-mmacosx-version-min=15.0", "-dynamiclib", str(source),
                    "-framework", "Accelerate", "-o", str(path)], check=True)
    lib = ct.CDLL(str(path))
    ptr, num = ct.c_void_p, ct.c_int
    lib.sl_create.argtypes = [ct.POINTER(ptr), num, num, ct.c_uint, ct.c_float,
                              num, ptr, num, ptr, ptr, num]
    lib.sl_destroy.argtypes = [ptr]
    lib.sl_destroy.restype = None
    lib.sl_train.argtypes = [ptr, ptr, num]
    lib.sl_score.argtypes = [ptr, ptr, num, num, num, ptr, ct.POINTER(_Result)]
    for f in (lib.sl_create, lib.sl_train, lib.sl_score):
        f.restype = ct.c_char_p
    _lib = lib
    return lib


def _array(x, columns, dtype=np.int32):
    if (x.ndim != 2 or x.shape[1] != columns or x.dtype != dtype or
            not x.flags.c_contiguous or not x.flags.aligned or len(x) >= 2**30):
        raise ValueError(f"Expected contiguous {dtype} array with {columns} columns")
    return x.ctypes.data


def _check(error):
    if error:
        raise ValueError(error.decode())


class Model:
    """For data_rank.load output. The interaction pairs define the exclusion mask."""

    def __init__(self, data, seed, rate, popular):
        if _lib is None:
            raise RuntimeError("Call build(path) first")
        self.items = index(data["n_items"])
        users = index(data["n_users"])
        pairs, queries, seen = data["pairs"], data["queries"], data["seen"]
        self.size = len(queries)
        if not (0 < self.items <= 65536 and 0 < users == len(seen) < 2**26 and
                0 < self.size < 2**26 and 0 <= index(seed) < 2**32):
            raise ValueError("Unsupported dimensions or seed")
        self.handle = ct.c_void_p()
        _check(_lib.sl_create(ct.byref(self.handle), users, self.items, index(seed), rate,
                              bool(popular), _array(pairs, 2), len(pairs),
                              _array(seen, self.items, np.uint8), _array(queries, 2), self.size))
        self.close = weakref.finalize(self, _lib.sl_destroy, self.handle)

    def train(self, triples):
        if not self.close.alive:
            raise RuntimeError("Model closed")
        _check(_lib.sl_train(self.handle, _array(triples, 3), len(triples)))

    def score(self, depths, target, mode):
        if not self.close.alive:
            raise RuntimeError("Model closed")
        depths = list(map(index, depths))
        target = index(target)
        if mode == "row" and not depths:
            depths = [self.items]
        if (not depths or depths[-1] != self.items or
                any(b <= a for a, b in zip([0]+depths, depths))):
            raise ValueError("Depths must increase from positive to n_items")
        if not 0 <= target <= self.size:
            raise ValueError("Invalid hit target")
        vector = ct.c_int32 * len(depths)
        live, result = vector(), _Result()
        _check(_lib.sl_score(self.handle, vector(*depths), len(depths), target,
                             _MODES.index(mode), live, ct.byref(result)))
        return dict(pass_count=result.pass_count, passed=bool(result.passed),
                    pairs=result.pairs, live=live[:result.measured])
