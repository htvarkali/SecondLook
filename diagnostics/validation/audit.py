"""Audit a pinned DeepOBS snapshot. No target, test metric, or decision is scored."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
REV = "3da285abf9786e823aaef6d0fc0c9c98ef5d6d83"
ROOT = f"https://raw.githubusercontent.com/fsschneider/DeepOBS_Baselines/{REV}"
SEEDS = range(42, 52)
GRID_SEED = 42


@dataclass(frozen=True)
class Setting:
    epochs: int
    batch: int
    steps_per_epoch: int
    rate_label: str
    grid_rate: float


SETTINGS = {
    "cifar10_3c3d": Setting(100, 128, 390, "3.9810717055e-04", 0.00039810717055349735),
    "cifar100_allcnnc": Setting(350, 256, 195, "1.e-03", 0.001),
    "svhn_wrn164": Setting(160, 128, 500, "1.5848931925e-04", 0.00015848931924611142),
}


@dataclass(frozen=True)
class Entry:
    task: str
    seed: int
    timestamp: str
    size: int
    digest: str

    def url(self):
        s = SETTINGS[self.task]
        return (f"{ROOT}/{self.task}/AdamOptimizer/num_epochs__{s.epochs}"
                f"__batch_size__{s.batch}__beta1__9.e-01__beta2__9.99e-01"
                f"__epsilon__1.e-08__lr__{s.rate_label}/"
                f"random_seed__{self.seed}__{self.timestamp}.json")


def manifest(path=HERE / "archive.csv"):
    with path.open(encoding="ascii", newline="") as f:
        rows = [Entry(r["task"], int(r["seed"]), r["timestamp"], int(r["bytes"]), r["sha256"])
                for r in csv.DictReader(f)]
    expected = {(t, s) for t in SETTINGS for s in SEEDS}
    if len(rows) != len(expected) or {(r.task, r.seed) for r in rows} != expected:
        raise ValueError("missing, unexpected or duplicate task/seed")
    if len({r.digest for r in rows}) != len(rows) or sum(r.size for r in rows) != 38_206_933:
        raise ValueError("duplicate file or unexpected archive size")
    for r in rows:
        if not (0 < r.size <= 2_000_000 and re.fullmatch(r"[a-f0-9]{64}", r.digest)
                and re.fullmatch(r"[0-9]{4}(?:-[0-9]{2}){5}", r.timestamp)):
            raise ValueError("malformed archive entry")
    return rows


def check_index(index, rows):
    """Optional independent check against the pinned recursive GitHub file list."""
    if index.get("sha") != REV or index.get("truncated") is not False:
        raise ValueError("wrong revision or incomplete tree")
    blobs = {m["path"]: m["size"] for m in index["tree"] if m["type"] == "blob"}
    selected = {r.url().removeprefix(ROOT + "/"): r.size for r in rows}
    for task in SETTINGS:
        rates = {}
        for path, size in blobs.items():
            if path.startswith(task + "/AdamOptimizer/"):
                group, filename = path.rsplit("/", 1)
                seed = int(filename.split("__")[1])
                if seed in rates.setdefault(group, {}):
                    raise ValueError("duplicate seed at one grid setting")
                rates[group][seed] = (path, size)
        if len(rates) != 36 or any(GRID_SEED not in group for group in rates.values()):
            raise ValueError("unexpected grid size or seed membership")
        repeated = dict(pair for group in rates.values() if len(group) > 1 for pair in group.values())
        if repeated != {k: v for k, v in selected.items() if k.startswith(task + "/")}:
            raise ValueError("manifest differs from repeated settings")


def read_log(entry, cache, fetch):
    """Allow explicit retrieval only. Require exact bytes before parsing or caching."""
    path = cache / (entry.digest + ".json")
    if path.exists():
        with path.open("rb") as f:
            raw = f.read(entry.size + 1)
    elif fetch:
        raw = subprocess.check_output([
            "curl", "-q", "--fail", "--silent", "--show-error", "--proto", "=https",
            "--max-filesize", str(entry.size), "--max-time", "45", entry.url(),
        ], timeout=50)
    else:
        raise FileNotFoundError(f"missing {path.name}, run audit.py --fetch")
    if len(raw) != entry.size or sha256(raw).hexdigest() != entry.digest:
        raise ValueError(f"{entry.task}/{entry.seed} size or SHA-256 mismatch")
    if not path.exists():
        cache.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    return json.loads(raw.decode("utf-8"))


def check_series(log, key, n):
    values = log.get(key)
    if type(values) is not list or len(values) != n:
        raise ValueError(f"missing or wrong length for {key}, expected {n}")
    for i, value in enumerate(values):
        if (type(value) not in (float, int) or not math.isfinite(value)
                or value < 0 or (key == "train_accuracies" and value > 1)):
            raise ValueError(f"invalid {key} at index {i}")
    return tuple(values)


def training_curves(log, task, seed):
    """Return training-only series, including the epoch-zero evaluation."""
    s = SETTINGS[task]
    expected = {
        "testproblem": task, "optimizer": "AdamOptimizer", "random_seed": seed,
        "num_epochs": s.epochs, "batch_size": s.batch, "train_log_interval": 1,
        "learning_rate": s.grid_rate if seed == GRID_SEED else float(s.rate_label),
        "lr_sched_epochs": None, "lr_sched_factors": None, "weight_decay": None,
        "hyperparams": {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8},
    }
    for key, value in expected.items():
        if key not in log or log[key] != value or type(log[key]) is not type(value):
            raise ValueError(f"unexpected {key}")
    return (check_series(log, "train_losses", s.epochs + 1),
            check_series(log, "train_accuracies", s.epochs + 1),
            check_series(log, "minibatch_train_losses", s.epochs * s.steps_per_epoch))


def audit(cache, fetch=False, index=None):
    rows = manifest()
    if index is not None:
        check_index(json.loads(index.read_text(encoding="utf-8")), rows)
    seen = {t: set() for t in SETTINGS}
    for entry in rows:
        log = read_log(entry, cache, fetch)
        try:
            loss, acc, _ = training_curves(log, entry.task, entry.seed)
            signature = sha256(json.dumps([loss, acc], allow_nan=False).encode()).digest()
            if signature in seen[entry.task]:
                raise ValueError("duplicate epoch training curve")
            seen[entry.task].add(signature)
        except ValueError as exc:
            raise ValueError(f"{entry.task}/{entry.seed} {exc}") from exc
    return [
        dict(task=t, bytes=sum(r.size for r in rows if r.task == t),
             files=len(seen[t]), candidate_seeds=sum(r.seed != GRID_SEED for r in rows if r.task == t),
             epoch_pairs=len(seen[t]) * (s.epochs + 1),
             minibatch_losses=len(seen[t]) * s.steps_per_epoch * s.epochs)
        for t, s in SETTINGS.items()
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="download missing pinned JSON via curl")
    parser.add_argument("--cache", type=Path, default=HERE / ".study")
    parser.add_argument("--index", type=Path, help="also verify a local recursive GitHub tree")
    args = parser.parse_args()
    print(json.dumps(audit(args.cache, args.fetch, args.index), indent=2))
