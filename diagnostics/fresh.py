"""One frozen comparison on new starts. Use -m from root with PYTHONPATH=extensions."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from math import exp, fsum, isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import study as original
from .inference.certify import lower_bound
from .inference.pilot import MISS, refined_score, six_smallest
from .policies import fit
from .policies.paired import tables

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"extensions/results/wave-0"
LOCK = HERE/"freeze.json"
OUTPUT = HERE/"results/wave-2"
WAVE = 2
SIZES = {"test": 256, "shift": 64}
TABLES = ("actions.csv", "summary.csv", "scores.csv", "REPORT.md")


def trained():
    data = original.verify(OLD, 0, refit=False)
    preceding = json.loads((OLD/"lock.json").read_bytes())
    policies, specs = {}, {}
    for cell in sorted(original.CELLS):
        p = fit(data[cell, "fit"], data[cell, "tune"])
        if original.spec(p.base) != preceding["policy"][cell]["0"]["main"]:
            raise ValueError("Fitted reference changed in " + cell)
        policies[cell] = p
        specs[cell] = {**p.spec(), "wait_hash": original.tree_digest(p.delay) if p.delay else None}
    paths = sorted([HERE/"PROTOCOL.md", *HERE.rglob("*.py")])
    manifest = dict(wave=WAVE, counts=SIZES, old_lock=original.digest(OLD/"lock.json"),
                    code={str(x.relative_to(HERE)): original.digest(x) for x in paths}, policies=specs)
    return policies, (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def locked():
    policies, receipt = trained()
    if LOCK.read_bytes() != receipt:
        raise ValueError("Design or fit differs from freeze")
    return policies


def certify(actions):
    scores, exact = [], []
    for cell in sorted(original.CELLS):
        group = Counter((MISS if a["hit"] is None else a["hit"], a["cost"], int(a["success"]))
                        for a in actions if (a["cell"], a["split"], a["method"]) == (cell, "test", "Cheap"))
        if sum(group.values()) != SIZES["test"]:
            raise ValueError("Missing reference outcomes")
        statistic = refined_score(group)
        bound = lower_bound(group, refined=True)
        if not isclose(exp(statistic), float(bound), rel_tol=1e-9, abs_tol=1e-12):
            raise ArithmeticError("Rational and floating implementations disagree")
        scores.append(dict(cell=cell, log_e=statistic, numerator=bound.numerator, denominator=bound.denominator))
        exact.append(bound)
    global_e = sum(sorted(exact)[:6], Fraction(0))/6
    log_e = six_smallest([s["log_e"] for s in scores])
    if not isclose(exp(log_e), float(global_e), rel_tol=1e-9, abs_tol=1e-12):
        raise ArithmeticError("Global calculation disagrees")
    scores.append(dict(cell="six_smallest_mean", log_e=log_e, numerator=global_e.numerator,
                       denominator=global_e.denominator))
    return scores, global_e


def recorded(data, policies):
    actions, summary = tables(policies, data)
    if (len(actions),len(summary)) != (15360,96):
        raise ValueError("Incomplete tables")
    by_seed = {}
    for (cell, split), rows in data.items():
        for r in rows:
            if r["scale"] != (0.5 if split == "shift" else 1) or r["seed"] in by_seed:
                raise ValueError("Invalid initialization cohort")
            if (r["secondary"] is None) != (r["hit"] is None):
                raise ValueError("Missing secondary accuracy or spurious solve")
            if r["secondary"] is not None and not 0 <= r["secondary"] <= 1:
                raise ValueError("Invalid secondary accuracy")
            by_seed[r["seed"]] = r["secondary"]
    for s in summary:
        values = [by_seed[a["seed"]] for a in actions if a["success"] and
                  all(a[k] == s[k] for k in ("cell","split","method"))]
        if len(values) != s["solves"]:
            raise ValueError("Mismatched accepted solves")
        s["secondary_on_solves"] = fsum(values)/len(values) if values else None
    return actions, summary


def report(e, summary):
    outcome = ("Reject the six-setting feasibility claim." if e >= 20 else
               "Inconclusive. The experiment does not establish feasibility or rule it out.")
    lines = ["# Can buying a diagnostic at update 10 repay its cost?", "",
             "The primary global e-value, conservatively rounded down in the integer calculation, "
             f"is approximately **{float(e):.8g}**. The fixed threshold is 20. **{outcome}**", "",
             "The claim concerns at least 15% lower population work per solve in at least six of eight "
             "settings versus frozen Cheap, with every survivor paying four update equivalents even for perfect "
             "information. It excludes optional acquisition, later decisions, elapsed time and new tasks. "
             "This is one test conditional on the original development data.", "",
             "## Descriptive reference comparisons", "",
             "Charged work divided by solves. A dash indicates no solves. OracleMimic requires "
             "unavailable information. Read summary.csv for paired losses, purchases, gate coverage, "
             "decision disagreements and secondary accuracy conditional on a solve.", "",
             "| Split | Setting | Cheap | Paid | Selective | Wait | WaitAll | OracleMimic |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for split in SIZES:
        for cell in sorted(original.CELLS):
            costs = {s["method"]:s["cost"] for s in summary if (s["split"],s["cell"]) == (split,cell)}
            values = ["–" if costs[k] is None else f"{costs[k]:.3f}"
                      for k in ("Cheap","Paid","Selective","Wait","WaitAll","OracleMimic")]
            lines.append("| "+" | ".join([split,cell,*values])+" |")
    lines += ["", "Each setting uses 256 reference starts and 64 separate starts with half-scale "
              "initial weights and biases. The shift is descriptive. Each start is shared across methods. "
              "The eight settings reuse two datasets. These comparisons carry no separate significance claims.",
              "", "[Design](../../PROTOCOL.md) · [Exact numerators and denominators](scores.csv) · "
              "[All policies](summary.csv) · [Matched actions](actions.csv) · [Raw starts](raw.jsonl)"]
    return ("\n".join(lines)+"\n").encode()


def generate(data, policies, folder):
    actions, summary = recorded(data, policies)
    scores, e = certify(actions)
    for name, rows in zip(TABLES, (actions, summary, scores)):
        original.save_rows(folder/name, rows)
    original.put(folder/"REPORT.md", report(e, summary))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "verify", "historical", "run", "replay"))
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--data", type=Path)
    args = cli.parse_args()
    if args.mode == "freeze":
        original.put(LOCK, trained()[1])
    else:
        policies = locked()
        if args.mode == "historical":
            old = original.load_records(OLD/"evaluation.jsonl", 0, SIZES)
            actions, _ = recorded(old, policies)
            certify(actions)
        elif args.mode in ("run", "replay"):
            if args.mode == "run":
                if not args.cache or not args.data or any(OUTPUT.glob("*")):
                    raise ValueError("Need local cache and data paths and an empty destination")
                from collect import collect
                rows = collect("evaluation", args.cache, args.data, wave=WAVE, workers=3)
                original.save_records(OUTPUT, "raw", rows)
            data = original.load_records(OUTPUT/"raw.jsonl", WAVE, SIZES)
            if args.mode == "run":
                generate(data, policies, OUTPUT)
            else:
                with TemporaryDirectory() as temp:
                    generate(data, policies, Path(temp))
                    for name in TABLES:
                        if (Path(temp)/name).read_bytes() != (OUTPUT/name).read_bytes():
                            raise ValueError("Replay changed " + name)
    print("Verified diagnostics " + args.mode)


if __name__ == "__main__":
    main()
