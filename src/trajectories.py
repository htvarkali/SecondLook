"""Deterministic starts, compiled first hits and independent NumPy diagnostics."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from gen import Net, SET

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / 'configs/study.json'
CFG = json.loads(SPEC.read_text())
CACHE = ROOT / '.study'
RESULTS = ROOT / 'results/study'
SOURCE = ROOT / 'src/first_hit.c'
NEVER = 1_000_000_000


def library():
    """Build a local C99 shared library, never download a binary."""
    CACHE.mkdir(exist_ok=True)
    lib = CACHE / ('hits-' + hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16] + '.so')
    if not lib.is_file():
        mode = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
        out = lib.with_suffix('.' + str(os.getpid()) + '.tmp')
        subprocess.run([os.getenv('CC', 'cc'), '-std=c99', '-O3', '-ffp-contract=off',
                        '-fPIC', mode, str(SOURCE), '-o', str(out), '-lm'], check=True)
        out.replace(lib)
    f = ctypes.CDLL(str(lib)).first_hit
    f.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags='C_CONTIGUOUS'),
                  np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
                  *([ctypes.c_int] * 4), ctypes.c_double, ctypes.c_double]
    f.restype = ctypes.c_int
    return f


def train(net, starts, deadline, workers=4):
    weights = np.array(starts, dtype=np.float64, order='C', copy=True)
    if weights.ndim != 2 or weights.shape[1] != net.p or not len(weights):
        raise ValueError('wrong parameter shape')
    hit = np.empty(len(weights), dtype=np.int32)
    f = library()

    def run(pair):
        w, h = pair
        if f(w, h, len(w), net.d, net.m, deadline, CFG['learning_rate'], CFG['success_below']):
            raise ValueError('unsupported network or nonfinite trajectory')

    parts = min(workers * 4, len(weights))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, zip(np.array_split(weights, parts), np.array_split(hit, parts))))
    return hit, weights


def initial(i, split):
    name, radius, deadline = CFG['settings'][i]
    net = Net(*SET[name])
    size = (CFG['development_fit'] + CFG['development_tune'],
            CFG['evaluation'], CFG['low_radius_evaluation'])[split]
    rng = np.random.default_rng(np.random.SeedSequence([CFG['root_seed'], split, i]))
    radius = 1 if split == 2 else radius
    return net, deadline, rng.uniform(-radius, radius, (size, net.p))


def diagnostics(net, w, tangent=True):
    """Record prefixes of unconstrained paths. The policy only sees surviving starts."""
    w = w.copy()
    early, late, fields = [], [], {}
    if tangent:
        identity = np.eye(net.p)
        jac = np.broadcast_to(identity, (len(w), net.p, net.p)).copy()
    for t in range(1001):
        g = net.grad(w)
        if (t <= 100 and t % 10 == 0) or t % 100 == 0:
            pair = np.column_stack((np.log(net.loss(w)), np.log(np.linalg.norm(g, axis=1)+1e-12)))
            if t <= 100:
                early.append(pair)
            if t % 100 == 0:
                late.append(pair)
        if t < 100 and tangent:
            jac = (identity-net.hess(w)) @ jac
        if t == 100:
            ev = np.linalg.eigvalsh(net.hess(w))
            sp = np.column_stack((ev[:, 0], ev[:, 1], ev[:, -1], ev.sum(axis=1)))
            normalized = sp / np.maximum(1e-12, abs(ev).max(axis=1, keepdims=True))
            fields.update(Matched=pair, Curvature=np.column_stack((pair, sp)),
                          Width=np.column_stack((pair, sp, ev[:, net.m-1])),
                          Weights=w.copy(), TransferCurvature=np.column_stack((pair, normalized)))
            if tangent:
                sv = np.linalg.svd(jac, compute_uv=False)
                fields['Tangent'] = np.log(np.maximum(sv, 1e-15))/100
                fields['floor'] = (sv <= 1e-15).sum(axis=1)
                fields['ill'] = sv[:, -1] < 1e-12 * sv[:, 0]
        if t < 1000:
            w -= g
    fields.update(History=np.column_stack(early), Late=np.column_stack(late))
    return fields


def generate(i, split):
    name = CFG['settings'][i][0]
    net, deadline, starts = initial(i, split)
    if max(net.check()) > 1e-8:
        raise ArithmeticError('derivative check failed')
    hits, end = train(net, starts, deadline)
    assert np.array_equal(net.loss(end) < CFG['success_below'], hits <= deadline)
    parts = [diagnostics(net, w) for w in np.array_split(starts, max(1, len(starts)//250))]
    arrays = {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}
    if any(not np.isfinite(v).all() for v in arrays.values()):
        raise ArithmeticError('nonfinite diagnostics')
    np.savez(CACHE / f'{split}-{i}.npz', hit=hits, **arrays)
    print('split', split, name, 'n', len(hits), 'misses', int((hits==NEVER).sum()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['development','evaluation'])
    phase = parser.parse_args().phase
    if phase == 'evaluation':
        from policies import verify_freeze
        verify_freeze()
    for split in ([0] if phase == 'development' else [1,2]):
        for i in range(int(split == 2),len(CFG['settings'])):
            generate(i,split)
