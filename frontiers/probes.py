"""Run or byte-check one bounded post-study sensitivity analysis."""
import argparse
import csv
from dataclasses import replace
import io
from math import gcd, log
from pathlib import Path
import re
import sys

import numpy as np

from diagnostics.inference import pilot, validate

ROOT = Path(__file__).resolve().parent
N, TRIALS, SEED = 256, 512, 913051


def parse(text):
    """Return a normalized study request. The key excludes the request number."""
    lines = [s.strip() for s in text.splitlines() if re.match(r"^\s*Probe\s+[0-9]", s)]
    if len(lines) != 1:
        raise ValueError("Expected exactly one Probe number line")
    match = re.fullmatch(r"Probe +([1-9][0-9]*) *\| *(law|budget|trees) *\| *(.+)", lines[0])
    if not match:
        raise ValueError("Bad Probe syntax")
    number, kind, params = match.groups()
    if kind == "law":
        tokens = params.split()
        valid = set(pilot.support())
        weights = {}
        if not 2 <= len(tokens) <= 8:
            raise ValueError("Expected two to eight states")
        for token in tokens:
            if not re.fullmatch(r"[0-9]+,[0-9]+,[01],[0-9]+", token):
                raise ValueError("Use hit,cost,success,weight for each state")
            hit, cost, solved, weight = map(int, token.split(","))
            state = (hit, cost, solved)
            if state not in valid or state in weights or not 1 <= weight <= 1000:
                raise ValueError("Invalid or repeated state or weight")
            weights[state] = weight
        if not any(s for _, _, s in weights) or not any(c for _, c, _ in weights):
            raise ValueError("At least one reference solve is needed for the ratio")
        unit = gcd(*weights.values())
        value = " ".join(f"{a},{b},{s},{w//unit}" for (a,b,s),w in sorted(weights.items()))
    else:
        if not re.fullmatch(r"[0-9]+", params):
            raise ValueError("Expected an integer")
        value = int(params)
        if kind == "budget" and not 5 <= value <= 95:
            raise ValueError("Budget must be between 5 and 95 percent")
        if kind == "trees" and (value not in range(16, 257, 16) or value == 128):
            raise ValueError("Expected a multiple of 16 from 16 to 256 other than 128")
    return dict(number=int(number), kind=kind, key=f"{kind} | {value}")


def _law(value):
    states = [tuple(map(int, s.split(","))) for s in value.split()]
    rows, weights = [s[:3] for s in states], [s[3] for s in states]
    ratio = validate.oracle_ratio(rows, weights)
    statistic = "size" if ratio <= validate.TARGET else "power"
    counts = np.random.default_rng(SEED).multinomial(N, np.array(weights)/sum(weights), size=TRIALS)
    output = []
    flags = {}
    for name, directions in (("paired", 32), ("axes", 1)):
        score = pilot.batch_scores(rows, counts, h=validate.PRICE, rho=float(validate.TARGET),
                                   directions=directions, **pilot.refinement(N))
        threshold = log(1/validate.ALPHA)
        if np.any(abs(score-threshold) < 1e-10):
            raise ArithmeticError("Log score too near threshold")
        flags[name] = score >= threshold
        k = int(flags[name].sum())
        output.append(dict(method=name, n=N, replicates=TRIALS, seed=SEED,
                           oracle_ratio=str(ratio), statistic=statistic, rejected=k, rate=k/TRIALS))
    diff = flags["paired"].astype(int)-flags["axes"].astype(int)
    note = [
        f"The exact oracle to reference cost ratio is {ratio} ({float(ratio):.6f}). "
        f"The null includes ratios at or below {validate.TARGET}. "
        f"The empirical {statistic} at this law was {output[0]['rate']:.3%} for the paired mixture "
        f"and {output[1]['rate']:.3%} for the two coordinate directions.",
        f"The paired minus axes rejection rate was {diff.mean():+.3%} "
        f"(paired Monte Carlo standard error {diff.std(ddof=1)/TRIALS**.5:.3%}). "
        f"Both methods used the same {TRIALS} multinomial samples of {N} starts, seed {SEED}, "
        "the full logical support, checkpoint 10, fee 4, 128 intervals, the refinement stake and rejection threshold 20.",
        "State fields give hit (85 means a miss), reference cost, reference success and relative weight. "
        "The oracle knows the future and may abandon at 10. A rejection rules against a 15% saving. "
        "One simulated law cannot establish uniform size or general superiority. "
        "Zero observed rejections or disagreements do not imply zero population probability.",
    ]
    return output, note


def _budget(bundle, rows, percent):
    """At most floor(percent * live / 100) purchases on tuning survivors. Never split ties."""
    p = bundle.primary
    live = [r["cheap"] for r in rows if r["hit"] is None or r["hit"] > pilot.T]
    if p.price is None or not live:
        return bundle
    ranked = sorted(p.value(np.asarray(live, dtype=float)), reverse=True)
    floor = max(float(validate.PRICE), float(ranked[len(live)*percent//100]))
    return replace(bundle, primary=replace(p, gate_floor=floor),
                   control=replace(bundle.control, gate_floor=floor))


def _wine(kind, value):
    # Legacy image imports in frontiers.study expect the extensions path.
    path = str(ROOT.parent/"extensions")
    if path not in sys.path:
        sys.path.insert(0, path)
    from . import study
    from .comparisons import fit, evaluate

    data = study.load(study.OUT/"development.jsonl", study.FIT)
    scored = study.load(study.OUT/"raw.jsonl", study.TEST)
    output = []
    for cell in study.CELLS:
        train, tune = data[cell,"fit"], data[cell,"tune"]
        original = fit(train, tune)
        variant = (_budget(original, tune, value) if kind == "budget"
                   else fit(train, tune, trees=value))
        for split in study.TEST:
            rows = scored[cell, split]
            baseline = {r["method"]: r for r in evaluate(original, rows)[0]}
            for r in evaluate(variant, rows)[0]:
                method = r["method"]
                if method == "OracleMimic":
                    continue
                old = baseline[method]
                delta = None if old["cost"] is None or r["cost"] is None else r["cost"]-old["cost"]
                output.append(dict(cell=cell, split=split, method=method, n=r["n"],
                                   cutoff=r["cutoff"], gate_floor=variant.primary.gate_floor,
                                   bought=r["bought"], solves=r["solves"], spend=r["spend"],
                                   cost=r["cost"], original_bought=old["bought"],
                                   original_cost=old["cost"], delta=delta))
    note = [
        "This reuses the fixed published Wine starts. We refit only decision forests with seed zero. "
        "We used no new network runs. Costs include abandoned training and four update equivalents "
        "per paid survivor. Each delta is the modified minus original cost per solve. Blanks mark "
        "undefined comparisons. Random rows report ratios of expected totals.",
        ("We cap purchases on tuning survivors by rounding the requested count down, rejecting ties "
         "at the first excluded score and retaining the fee floor of four. Deployment rates may differ."
         if kind == "budget" else
         "Changing tree count refits the forests and reselects the shared cutoff, credit and gate. "
         "The original has 128 trees. Changes combine these effects."),
        "| Setting | Split | Selective purchases | Original cost | Modified cost | Wait cost |",
        "|---|---|---:|---:|---:|---:|",
    ]
    def fmt(x):
        return "–" if x is None else f"{x:.3f}"
    for r in output:
        if r["method"] == "Selective":
            wait = next(a["cost"] for a in output if a["cell"] == r["cell"]
                        and a["split"] == r["split"] and a["method"] == "Wait")
            note.append(f"| {r['cell']} | {r['split']} | {r['bought']:.0f} | "
                        f"{fmt(r['original_cost'])} | {fmt(r['cost'])} | {fmt(wait)} |")
    note.extend(["", "These are exploratory sensitivity checks on reused data. "
                 "They cannot validate a selected configuration or show a wall-time gain."])
    return output, note


def render(request):
    kind, value = request["key"].split(" | ")
    rows, paragraphs = _law(value) if kind == "law" else _wine(kind, int(value))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    lines = [f"# Probe {request['number']}", "", f"`{request['key']}`", ""]
    for paragraph in paragraphs:
        if lines[-1] and not paragraph.startswith("|"):
            lines.append("")
        lines.append(paragraph)
    lines += ["", "[Numerical results](probe.csv)", ""]
    return {"probe.csv": buffer.getvalue().encode(), "NOTE.md": "\n".join(lines).encode()}


def execute(stage, root):
    request = parse((root/"NEXT.md").read_text())
    folder = root/"results"/f"probe-{request['number']}"
    outputs = render(request)
    if folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("Unexpected result path")
    if stage == "run":
        folder.mkdir(parents=True, exist_ok=True)
    if not folder.is_dir() or any(f.is_symlink() or f.name not in outputs for f in folder.iterdir()):
        raise ValueError("Unexpected probe directory")
    for name, content in outputs.items():
        path = folder/name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Different result in {name}")
        if not path.exists() and stage != "run":
            raise ValueError(f"Missing result in {name}")
    for name, content in outputs.items():
        if stage == "run" and not (folder/name).exists():
            with (folder/name).open("xb") as f:
                f.write(content)
        if (folder/name).read_bytes() != content:
            raise ValueError(f"Failed verification of {name}")
    print("Verified probe "+stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "replay"))
    execute(parser.parse_args().stage, ROOT)
