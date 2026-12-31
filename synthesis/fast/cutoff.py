"""Drop-in exact threshold tables, with an optional native interval kernel."""

import ctypes as ct
from importlib.util import module_from_spec, spec_from_file_location
from operator import index
import os
from pathlib import Path


def _reference_function():
    # Resolve the original implementation without relying on sys.path order.
    path = Path(__file__).resolve().parents[1] / "priority" / "search.py"
    spec = spec_from_file_location("_secondlook_search", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cutoffs


def _load_kernel():
    path = os.environ.get("SECONDLOOK_CUTOFF_LIB")
    if not path or not Path(path).is_absolute():
        return None
    try:
        kernel = ct.CDLL(path).secondlook_cutoffs_v1
    except (OSError, AttributeError):
        return None
    kernel.argtypes = [ct.c_uint32] * 4 + [ct.POINTER(ct.c_uint32)]
    kernel.restype = ct.c_int
    return kernel


_reference = _reference_function()
_kernel = _load_kernel()


def native_available():
    """Whether the optional shared library was loaded at import time."""
    return _kernel is not None


def cutoffs(M, n, max_errors, permille):
    """Return exactly the integer tuple produced by priority/search.cutoffs."""
    args = tuple(map(index, (M, n, max_errors, permille)))
    M, n, max_errors, permille = args
    if _kernel is None or not (0 <= n <= M < 2**31 and max_errors >= 0
                               and 0 <= permille <= 1000):
        return _reference(*args)
    last = min(max_errors, M)
    table = (ct.c_uint32 * (last + 1))()
    if _kernel(M, n, last, permille, table) != 1:
        return _reference(*args)
    suffix = 0 if permille == 1000 else n + 1
    return tuple(table) + (suffix,) * (max_errors - last)
