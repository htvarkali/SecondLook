"""Controlled input boundary for net.cpp. Requires one BLAS thread."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
B, H = 8, 128
FIELDS = 'ns hit checks seen dense pairs propagated sort_ns correct'.split()


class Engine:
    def __init__(self, folder):
        lib = Path(folder).resolve() / 'libnet8.so'
        cmd = ['c++', '-O3', '-std=c++17', '-ffp-contract=off', '-shared',
               '-fPIC', str(HERE/'net.cpp'), '-o', str(lib)]
        self.blas = None
        if sys.platform == 'darwin':
            assert os.environ['VECLIB_MAXIMUM_THREADS'] == '1'
            cmd += ['-framework', 'Accelerate']
        else:
            assert os.environ['OPENBLAS_NUM_THREADS'] == '1'
            root = Path(np.__file__).resolve().parent.parent / 'numpy.libs'
            so, = root.glob('libscipy_openblas64_*.so*')
            self.blas = ct.CDLL(str(so)).scipy_cblas_dgemm64_
        subprocess.run(cmd, check=True)
        self.run = ct.CDLL(str(lib)).run8
        self.run.argtypes = [ct.c_void_p]*11
        self.run.restype = ct.c_int

    def trial(self, data, goal, cfg, stride=1, start=1, trace=False, full=False):
        train, ty, panel, labels, w, v = data
        n, d = panel.shape
        c, steps = v.shape[1], len(ty)//B
        block, window, rank = cfg
        block = min(block or n, n)
        if not (1 <= steps <= 512 and 1 <= stride <= steps and 1 <= start <= steps
                and 0 <= rank <= steps and rank % stride == 0 and 0 <= window <= 128
                and 1 <= n <= 4096 and 1 <= block <= n and 1 <= d <= 640
                and 2 <= c <= 32 and 1 <= goal <= n+1):
            raise ValueError('invalid experiment')
        params = [n,d,c,steps,stride,goal,block,window,rank,start,int(bool(full))]
        if not all(isinstance(x, (int, np.integer)) for x in params):
            raise ValueError('integer parameters required')
        for x, shape, bounds, dtype in (
            (train,(steps*B,d),(-7,7),np.float64), (ty,(steps*B,),(0,c-1),np.int32),
            (panel,(n,d),(-7,7),np.float64), (labels,(n,),(0,c-1),np.int32),
            (w,(d,H),(-2**24,2**24),np.float64), (v,(H,c),(-2**21,2**21),np.float64)
        ):
            if not (x.shape == shape and x.dtype == dtype and x.flags.c_contiguous
                    and x.flags.aligned and bounds[0] <= x.min() and x.max() <= bounds[1]
                    and (dtype is np.int32 or np.array_equal(x, np.rint(x)))):
                raise ValueError('invalid input')
        if trace and steps*n*c > 8000000:
            raise ValueError('oversize trace')
        scores = np.full((steps,n,c), np.nan) if trace else None
        stats = np.zeros(len(FIELDS), np.int64)
        counts = np.full(steps, -1, np.int32)
        arrays = (*data, np.array(params, np.int32), stats, counts)
        code = self.run(*(x.ctypes.data for x in arrays),
                        scores.ctypes.data if trace else None, self.blas)
        if code:
            raise RuntimeError('trial failed')
        return dict(zip(FIELDS, stats.tolist(), strict=True)), counts, scores


def prepare(data, seed, steps, ordered=False):
    x, y, val, target = data
    rng = np.random.Generator(np.random.PCG64(seed))
    if steps*B > len(x):
        raise ValueError('too few examples')
    if ordered:
        ids = (rng.integers(len(x))+np.arange(steps*B)) % len(x)
    else:
        ids = rng.permutation(len(x))[:steps*B]
    w = np.rint(np.clip(rng.normal(0, .5, (x.shape[1],H)), -16, 16)*2**20)
    v = np.rint(np.clip(rng.normal(0, .06, (H,int(y.max())+1)), -8, 8)*2**18)
    return (x[ids].astype(np.float64), y[ids], val.astype(np.float64), target, w, v)
