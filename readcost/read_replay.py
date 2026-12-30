"""Verify timing receipts and reproduce all statistical decisions on CPU."""

import argparse
import json
from pathlib import Path

from read_audit import audit
from read_stats import analyze
from read_live import BASE, ROOT, frozen
from live import digest, encode


def replay(path):
    session = json.loads((path / "session.json").read_bytes())
    raw = (path / "attempts.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    cal = json.loads((ROOT / "late/calibration/session.json").read_bytes())
    total = sum(r["audit_ns"] + r["wall_ns"] for r in rows)
    if (
        session["sha256"] != digest(raw)
        or session["files"] != frozen()
        or session["splits"] != cal["splits"]
        or session["device"] != "mps"
        or session["count"] != 256
        or len(rows) != 256
        or any(
            session["versions"][k] != cal[k]
            for k in ("torch", "numpy", "scipy", "python", "pillow", "threads")
        )
        or min(session["load_ns"], session["warm_ns"]) <= 0
        or session["elapsed_ns"] < total + session["load_ns"] + session["warm_ns"]
    ):
        raise ValueError("Session mismatch")
    integrity = audit(rows, json.loads((BASE / "policies.json").read_bytes()))
    summary, md = analyze(rows, integrity)
    md += f"\n\nThe session took {session['elapsed_ns'] / 1e9:.3f} seconds including {session['load_ns'] / 1e9:.3f} seconds loading data and {session['warm_ns'] / 1e9:.3f} seconds warming up. [Frozen design](../PROTOCOL.md) · [Analysis](analysis.json)\n"
    return summary, md


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=BASE / "results")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    summary, md = replay(args.input)
    args.out.mkdir(exist_ok=True, parents=True)
    for file, text in [("analysis.json", encode(summary) + "\n"), ("REPORT.md", md)]:
        with (args.out / file).open("x") as f:
            f.write(text)
    print("Integrity", summary["integrity"]["passed"], "decision", summary["passed"])
