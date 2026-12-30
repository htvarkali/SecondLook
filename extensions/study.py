"""Lock development-only inputs, run separate stages and replay their evidence."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import sklearn
import torch

from decisions import fit
from training import CELLS, T, D, CUTS, H, seed_of

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / ".study" / "data"
LOCKED = ("datasets_local.py", "training.py", "decisions.py", "fallback.py", "timing.py",
          "collect.py", "study.py", "analyze_wave.py", "requirements.txt", "PROTOCOL.md",
          "pilot/targets.json", "../requirements.txt")
SEEDS = (0, 1, 2)
GPU_N = 21


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path, data):
    """Never silently replace an existing result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite different evidence in {path.name}")
        return
    temp = path.with_suffix(".new")
    temp.write_bytes(data)
    temp.replace(path)


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def save_rows(path, rows):
    import io
    buf = io.StringIO(newline="")
    out = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow({k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in row.items()})
    put(path, buf.getvalue().encode())


def arrays(rows, signal="extra"):
    times = np.array([np.inf if r["hit"] is None else r["hit"] for r in rows])
    # No features needed for early successes. They retain first-hit precedence.
    cheap = np.array([r["cheap"] if t > T else [0.]*24 for t, r in zip(times, rows)])
    more = np.array([r[signal] if t > T else [0.]*4 for t, r in zip(times, rows)])
    if cheap.shape != (len(rows), 24) or more.shape != (len(rows), 4):
        raise ValueError("wrong signal width")
    return times, cheap, np.column_stack([cheap, more])


def forests(data, cell, seed):
    trained = []
    for feature in ("extra", "control"):
        trained.append(fit(arrays(data[cell, "fit"], feature), arrays(data[cell, "tune"], feature),
                           t=T, deadline=D, cutoffs=CUTS, h=H, seed=seed, trees=128))
    return trained


def tree_digest(model):
    """Hash learned split, missing-value and leaf data, avoiding pickle and padding bytes."""
    h = hashlib.sha256()
    if isinstance(model, float):
        h.update(encode(model).encode())
    else:
        for est in model.estimators_:
            tree = est.tree_
            for key in ("children_left", "children_right", "feature", "threshold",
                        "missing_go_to_left", "value"):
                a = getattr(tree, key)
                h.update(str((a.dtype, a.shape)).encode())
                h.update(a.tobytes())
    return h.hexdigest()


def spec(policy):
    return {**policy.spec(), "forest_hashes": {k: tree_digest(v) for k, v in policy.models.items()}}


def boundary(tuning):
    times = np.array([np.inf if r["hit"] is None else r["hit"] for r in tuning])
    count = int((times <= T).sum())
    return {"cutoff_10_solves": count,
            "cutoff_10_cost": float(np.minimum(times, T).sum()/count) if count else None}


def metadata(wave):
    from datasets_local import SHA256
    return dict(wave=wave, code={name: digest(ROOT/name) for name in LOCKED}, data=SHA256,
                python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                sklearn=sklearn.__version__, machine=platform.machine(), gpu_n=GPU_N)


def save_records(out, name, data):
    buf = "".join(encode(r)+"\n" for key in sorted(data) for r in data[key])
    put(out / f"{name}.jsonl", buf.encode())


def load_records(path, wave, counts):
    records = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        cell, split = row["cell"], row["split"]
        j = len(records[cell, split])
        if (split not in counts or row["index"] != j or row["seed"] != seed_of(cell, split, j, wave)
                or row["method"] != "Record" or row["device"] != "cpu"):
            raise ValueError("Unexpected split, engine, order or seed")
        records[cell, split].append(row)
    if {k: len(v) for k,v in records.items()} != {(c,s): n for c in CELLS for s,n in counts.items()}:
        raise ValueError("Incomplete attempt records")
    return records


def policy_specs(records):
    result = {}
    for cell in CELLS:
        result[cell] = {"boundary": boundary(records[cell, "tune"])}
        for seed in SEEDS:
            p, control = forests(records, cell, seed)
            result[cell][str(seed)] = {"main": spec(p), "gradient_control": spec(control)}
    return result


def freeze(out, wave, records):
    save_records(out, "development", records)
    document = {**metadata(wave), "development": digest(out/"development.jsonl"),
                "policy": policy_specs(records)}
    put(out/"lock.json", (json.dumps(document, sort_keys=True, indent=2, allow_nan=False)+"\n").encode())


def verify(out, wave, refit=True):
    doc = json.loads((out/"lock.json").read_text())
    for key, value in metadata(wave).items():
        if doc[key] != value:
            raise ValueError("Changed lock input: " + key)
    if digest(out/"development.jsonl") != doc["development"]:
        raise ValueError("Changed development data")
    data = load_records(out/"development.jsonl", wave, {"fit":128, "tune":64})
    if refit and policy_specs(data) != doc["policy"]:
        raise ValueError("Forest or tuning replay differs from lock")
    return data


def score(out, wave, dev):
    from analyze_wave import analyze
    records = load_records(out/"evaluation.jsonl", wave, {"test":256, "shift":64})
    tables = defaultdict(list)
    for cell in CELLS:
        for seed in SEEDS:
            p, control = forests(dev, cell, seed)
            for split in ("test", "shift"):
                values = analyze(cell, split, records[cell, split], p, control, seed)
                for name, rows in values.items():
                    tables[name].extend(rows)
    for name, rows in tables.items():
        save_rows(out/(name+".csv"), rows)


def gpu(out, wave, dev, cache, data):
    from timing import run_timing
    from analyze_wave import gpu_analysis
    targets = json.loads((ROOT/"pilot/targets.json").read_text())
    records = []
    for cell in CELLS:
        path = cache / ("metal-" + digest(out/"lock.json")) / (cell+".json")
        if not path.exists():
            p, control = forests(dev, cell, 0)
            rows = list(run_timing(cell, p, targets[cell], GPU_N, root=data,
                                   wave=wave, control_policy=control))
            put(path, encode(rows).encode())
        rows = json.loads(path.read_text())
        expected = {(seed_of(cell,"timing",i,wave),m) for i in range(GPU_N)
                    for m in ("Fixed","MissCheap","MissRich","TimeCheap","TimeRich","Progress","TimeControl")}
        if (len(rows) != len(expected) or {(r["seed"], r["method"]) for r in rows} != expected or
                any(r["device"]!="mps" or r["cell"]!=cell or r["seconds"]<=0 for r in rows)):
            raise ValueError("GPU cell is incomplete")
        records.extend(rows)
        print("GPU measured", cell, len(rows), flush=True)
    save_rows(out/"gpu.csv", records)
    for name, rows in gpu_analysis(records).items():
        save_rows(out/(name+".csv"), rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("development", "verify", "evaluation", "timing", "report", "replay"))
    parser.add_argument("--out", type=Path, default=ROOT/"results"/"wave-0")
    parser.add_argument("--wave", type=int, default=0)
    parser.add_argument("--workers", type=int, choices=(1,2,3), default=3)
    parser.add_argument("--cache", type=Path, default=DATA.parent/"image-cache")
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    torch.set_num_threads(1)
    stage, out, wave = args.stage, args.out.resolve(), args.wave
    if stage == "development":
        from collect import collect
        results = collect(stage, args.cache, args.data, wave=wave, workers=args.workers)
        freeze(out, wave, results)
    elif stage in ("verify", "evaluation", "replay", "timing"):
        dev = verify(out, wave)
        if stage == "evaluation":
            from collect import collect
            results = collect(stage, args.cache, args.data, wave=wave, workers=args.workers)
            save_records(out, "evaluation", results)
        if stage in ("evaluation","replay"):
            score(out, wave, dev)
        if stage == "timing":
            gpu(out, wave, dev, args.cache, args.data)
    elif stage == "report":
        from report import render
        put(out / "REPORT.md", render(out).encode())
    print("Completed", stage, "wave", wave, flush=True)


if __name__ == "__main__":
    main()
