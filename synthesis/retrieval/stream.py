"""Native online checkpoints for a caller-owned frozen-catalog engine."""
import ctypes as ct
from operator import index
from pathlib import Path
import subprocess

import numpy as np

import online_rank
from rank import _array, _check

_lib = None


class _Result(ct.Structure):
    _fields_ = [(name, ct.c_int64) for name in
                ("hit", "checks", "rows", "pairs", "reused", "inferred", "events")]


def build(path):
    """Compile the in-process loop once after online_rank.build, before timing."""
    global _lib
    if _lib is not None:
        return _lib
    if online_rank._lib is None:
        raise RuntimeError("Call online_rank.build(path) first")
    path = Path(path).resolve()
    if path.is_dir():
        path = path / "stream.dylib"
    if path == Path(online_rank._lib._name):
        raise ValueError("Use separate library paths for online_rank and stream")
    source = Path(__file__).resolve().with_suffix(".cpp")
    subprocess.run(["clang++", "-std=c++17", "-O3", "-ffp-contract=off",
                    "-mmacosx-version-min=15.0", "-dynamiclib", str(source),
                    "-framework", "Accelerate", "-o", str(path)], check=True)
    lib = ct.CDLL(str(path))
    lib.sl_stream.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int,
                              ct.c_int, ct.c_int, ct.c_int, ct.POINTER(_Result)]
    lib.sl_stream.restype = ct.c_char_p
    _lib = lib
    return lib


def run(engine, events, target, cadence, first, skip):
    """Train through the first observed pass or the horizon, including skipped tails.

    Check indices start at one. 'inferred' counts certified failures only,
    excluding the unmonitored prefix before 'first'. A zero hit means failure.
    """
    if _lib is None:
        raise RuntimeError("Call stream.build(path) first")
    if not isinstance(engine, online_rank.Engine):
        raise TypeError("Expected an online_rank.Engine")
    if not engine.close.alive:
        raise RuntimeError("Engine closed")
    target, cadence, first = map(index, (target, cadence, first))
    if not 0 <= target <= engine.n:
        raise ValueError("Invalid hit target")
    if not isinstance(skip, (bool, np.bool_)):
        raise TypeError("skip must be a boolean")
    pointer = _array(events, 6)
    count = len(events)
    if not (0 < cadence < 2**31 and 1 <= first <= (count + cadence - 1) // cadence):
        raise ValueError("Invalid cadence or first check")
    result = _Result()
    _check(_lib.sl_stream(engine.handle, pointer, count, target, cadence, first,
                          int(skip), ct.byref(result)))
    return {name: getattr(result, name) for name, _ in result._fields_}
