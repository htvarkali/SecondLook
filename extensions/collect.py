"""Deterministic CPU collection in phase-specific, resumable local JSON shards.

Call collect() from a guarded main function when using multiple workers.
The caller enforces the approved study phase and policy freeze.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import numpy as np
import sklearn
import torch

import datasets_local
import training as tr

HERE = Path(__file__).resolve().parent
SIZES = {"development": {"fit": 128, "tune": 64}, "evaluation": {"test": 256, "shift": 64}}
CHUNK = 16
PANEL = 320
SOURCES = ("collect.py", "training.py", "datasets_local.py", "PROTOCOL.md", "pilot/targets.json",
           "requirements.txt", "../requirements.txt")
FIELDS = {"cell", "seed", "method", "parameters", "target", "scale", "device", "hit", "stop",
          "warning", "peak", "accuracy", "cheap", "extra", "control", "secondary"}


def _bytes(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _digest(data):
    return hashlib.sha256(_bytes(data)).hexdigest()


def _write(path, data):
    payload = _bytes(data)
    with NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as f:
        tmp = Path(f.name)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _sources():
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in SOURCES}


@lru_cache(maxsize=2)
def _inputs(name, phase, data_root):
    evaluation = phase == "evaluation"
    x, y, u, v = datasets_local.load_data(name, root=data_root,
                                         validation_limit=None if evaluation else PANEL)
    expected = {"digits": 360, "fashion": 2000}[name] if evaluation else PANEL
    if len(x) != len(y) or len(u) != expected or len(v) != expected:
        raise ValueError("Inconsistent training or validation partition")
    sha = hashlib.sha256()
    for array in (x, y, u, v):
        sha.update(_bytes([array.shape, array.dtype.str]))
        sha.update(memoryview(array).cast("B"))
    # Keep withheld examples out of the monitoring tensors' backing storage.
    data = tuple(torch.from_numpy(a) for a in (x, y, u[:PANEL].copy(), v[:PANEL].copy()))
    secondary = tuple(torch.from_numpy(a[PANEL:]) for a in (u, v)) if evaluation else None
    return data, secondary, sha.hexdigest()


@dataclass(frozen=True)
class Shard:
    phase: str
    cell: str
    split: str
    first: int
    count: int
    wave: int
    target: float
    data_root: Path
    input_sha: str

    @property
    def filename(self):
        return f"{self.cell}-{self.split}-{self.first:04}.json"

    @property
    def scale(self):
        return 0.5 if self.split == "shift" else 1.0


def _run(shard):
    data, secondary, actual = _inputs(shard.cell.split("_")[0], shard.phase, shard.data_root)
    if actual != shard.input_sha:
        raise ValueError("Worker data differ from manifest")
    rows = []
    for index in range(shard.first, shard.first + shard.count):
        seed = tr.seed_of(shard.cell, shard.split, index, shard.wave)
        record = tr.attempt(shard.cell, seed, data, target=shard.target,
                            scale=shard.scale, method="Record", secondary=secondary)
        rows.append(dict({key: record[key] for key in FIELDS}, index=index, split=shard.split))
    return rows


def _validate(shard, rows):
    if not isinstance(rows, list) or len(rows) != shard.count:
        raise ValueError("Wrong shard row count")
    for i, row in enumerate(rows, shard.first):
        seed = tr.seed_of(shard.cell, shard.split, i, shard.wave)
        metadata = dict(cell=shard.cell, split=shard.split, index=i, seed=seed,
                        scale=shard.scale, target=shard.target, device="cpu", method="Record",
                        warning=False)
        if (set(row) != FIELDS | {"split", "index"} or row["parameters"] <= 0 or
                any(row[key] != value for key, value in metadata.items())):
            raise ValueError("Mismatched cell, seed, order or attempt metadata")
        accuracy = row["accuracy"]
        first = next((5*j for j, value in enumerate(accuracy) if value >= shard.target), None)
        stop = tr.D if first is None else first
        if (stop > tr.D or row["stop"] != stop or row["hit"] != first or
                len(accuracy) != 1 + stop//5 or not all(0 <= v <= 1 for v in accuracy)
                or row["peak"] != max(accuracy)):
            raise ValueError("Inconsistent first hit or monitoring path")
        for key, size in (("cheap", 24), ("extra", 4), ("control", 4)):
            features = row[key]
            if len(features) != (size if stop > tr.T else 0) or not all(map(math.isfinite, features)):
                raise ValueError("Missing or out-of-scope probe values")
        if stop > tr.T and row["cheap"][1:12:5] != accuracy[:3]:
            raise ValueError("Checkpoint accuracy differs from monitoring path")
        value = row["secondary"]
        if shard.phase == "evaluation" and first is not None:
            if value is None or not 0 <= value <= 1:
                raise ValueError("Missing secondary accuracy on evaluation hit")
        elif value is not None:
            raise ValueError("Unexpected secondary observation")


def _init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def _completed(jobs, workers):
    if workers == 1:
        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            for job in jobs:
                yield job, _run(job)
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(deterministic, warn_only=warn)
    elif jobs:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(_run, job): job for job in jobs}
            for completed in as_completed(futures):
                yield futures[completed], completed.result()


@contextmanager
def _exclusive(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _inputs.cache_clear()
        try:
            yield
        finally:
            _inputs.cache_clear()


def collect(phase, output, data_root, wave=0, workers=3):
    """Collect only the requested phase. Missing shards resume, invalid ones halt."""
    if phase not in SIZES or type(workers) is not int or workers not in (1, 2, 3):
        raise ValueError("Use development or evaluation with one to three workers")
    if type(wave) is not int or not 0 <= wave < 100:
        raise ValueError("Invalid wave")
    output, data_root = Path(output).resolve(), Path(data_root).resolve()
    if output.is_relative_to(HERE.parent) and not output.is_relative_to(HERE.parent / ".study"):
        raise ValueError("Repository-local shards belong in ignored .study scratch")
    folder = output / f"{phase}-w{wave:02}"
    with _exclusive(folder):
        sources = _sources()
        targets = json.loads((HERE / "pilot/targets.json").read_text())
        if set(targets) != set(tr.CELLS) or not all(0 <= t <= 1 for t in targets.values()):
            raise ValueError("Invalid calibration targets")
        data_sha = {name: _inputs(name, phase, data_root)[2]
                    for name in sorted({cell.split("_")[0] for cell in tr.CELLS})}
        jobs = [Shard(phase, cell, split, first, min(CHUNK, n-first), wave, targets[cell],
                      data_root, data_sha[cell.split("_")[0]])
                for cell in tr.CELLS for split, n in SIZES[phase].items()
                for first in range(0, n, CHUNK)]
        manifest = dict(phase=phase, wave=wave, cells=tr.CELLS, sizes=SIZES[phase], chunk=CHUNK,
                        sources=sources, arrays=data_sha, python=platform.python_version(),
                        machine=platform.machine(), torch=torch.__version__, numpy=np.__version__,
                        sklearn=sklearn.__version__)
        run_id = _digest(manifest)
        meta = folder / "manifest.json"
        paths = {folder / job.filename for job in jobs}
        existing = set(folder.glob("*.json"))
        if existing - paths - {meta}:
            raise ValueError("Unexpected shards")
        if meta.exists():
            if meta.read_bytes() != _bytes(manifest):
                raise ValueError("Stale input manifest")
        elif existing:
            raise ValueError("Orphan shards without a manifest")
        else:
            _write(meta, manifest)

        def read(job):
            payload = json.loads((folder / job.filename).read_bytes())
            if payload["run"] != run_id or _digest(payload["rows"]) != payload["digest"]:
                raise ValueError("Corrupt or stale shard")
            _validate(job, payload["rows"])
            return payload["rows"]

        missing = []
        for job in jobs:
            if folder / job.filename in existing:
                read(job)
            else:
                missing.append(job)
        for job, rows in _completed(missing, workers):
            _validate(job, rows)
            _write(folder / job.filename, dict(run=run_id, digest=_digest(rows), rows=rows))

        if _sources() != sources or meta.read_bytes() != _bytes(manifest):
            raise ValueError("Inputs changed during collection")
        if set(folder.glob("*.json")) != paths | {meta}:
            raise ValueError("Wrong final shard set")
        result = {}
        for job in jobs:
            result.setdefault((job.cell, job.split), []).extend(read(job))
        seeds = {row["seed"] for records in result.values() for row in records}
        expected = len(tr.CELLS) * sum(SIZES[phase].values())
        if len(seeds) != expected:
            raise ValueError("Incomplete or overlapping seed coverage")
        return result
