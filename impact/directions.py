"""Offline, action-preserving test of two fixed orders for partial acquisition."""
import argparse
import csv
import io
from pathlib import Path
import re

import numpy as np
import torch

from diagnostics.policies.policy import CUTS, T
from . import study

ROOT = Path(__file__).resolve().parents[1]/"frontiers"
ORDERS = {"gradient": (24, 25), "noise": (26, 27)}


def partial(policy, cheap, first, pair):
    """Use only the cheap prefix and the two values of the first direction."""
    values = np.asarray([*cheap, *pair], dtype=np.float32)
    if len(cheap) != 24 or values.shape != (26,) or not np.isfinite(values).all():
        raise ValueError("Expected 24 cheap and two acquired finite inputs")
    known = dict(zip([*range(24), *ORDERS[first]], values.tolist()))
    j = tuple(CUTS).index(policy.cutoff)
    width, price = policy.cutoff-T, policy.price
    trees = policy.base.models["TimeRich"].estimators_
    guard = len(trees)*max(1e-9, 2e-12*(price+width))
    lower = upper = 0.
    for estimator in trees:
        tree = estimator.tree_
        pending, margins = [0], []
        while pending:
            node = pending.pop()
            f = tree.feature[node]
            if f < 0:
                leaf = tree.value[node, :, 0]
                margins.append(price*leaf[j]-width*leaf[len(CUTS)+j])
            elif f in known:
                child = tree.children_left if known[f] <= tree.threshold[node] else tree.children_right
                pending.append(child[node])
            else:
                # Both possible branches enclose every value of the missing pair.
                pending.extend((tree.children_left[node], tree.children_right[node]))
        lower += min(margins)
        upper += max(margins)
    return 1 if lower > guard else -1 if upper < -guard else 0


def compare(task, policy, runtime, refs, actions):
    """Count two gradient calls per direction and verify all gated decisions."""
    totals = []
    for first, columns in ORDERS.items():
        gated = pre_keep = pre_stop = post_keep = post_stop = 0
        for r in refs:
            seed = r["seed"]
            action = actions[seed, "Selective"]
            if not action["gate"]:
                continue
            gated += 1
            limit = actions[seed, "Paid"]["limit"]
            if action["limit"] != limit or limit not in (T, policy.cutoff):
                raise ValueError("Gated decision differs from paid reference")
            sign = runtime.check(r["cheap"])
            if sign:
                pre_keep += int(sign == 1)
                pre_stop += int(sign == -1)
            else:
                pair = [r["extra"][i-24] for i in columns]
                sign = partial(policy, r["cheap"], first, pair)
                post_keep += int(sign == 1)
                post_stop += int(sign == -1)
            # An undecided case still pays for both directions.
            actual = (policy.cutoff if sign == 1 else T if sign == -1
                      else runtime.paid(r["cheap"]+r["extra"], False))
            if sign not in (-1, 0, 1) or actual != limit:
                raise ValueError("Direction certificate or fallback changed a paid action")
        initial = pre_keep+pre_stop
        remaining = gated-initial
        extra = post_keep+post_stop
        totals.append(dict(task=task, first=first, starts=len(refs), gated=gated,
                           pre_keep=pre_keep, pre_stop=pre_stop, skip_both=initial,
                           first_measured=remaining, post_keep=post_keep, post_stop=post_stop,
                           skip_second=extra, conditional_share=extra/remaining if remaining else None,
                           full_pairs=remaining-extra, selective_calls=4*gated,
                           certified_calls=4*remaining, ordered_calls=4*remaining-2*extra,
                           paid_agreements=gated))
    return totals


def calculate():
    models = study.verify()
    raw = study.records(study.OUT, test=True)
    rows = []
    for task in study.TASKS:
        bundle, runtime = models[task]
        refs = raw[task, "test"]
        rows.extend(compare(task, bundle.primary, runtime, refs, study.reference_actions(bundle, refs)))
    return rows


def render(number, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    note = [
        f"# Probe {number} · Which direction should be measured first?", "",
        "We replay both orders on the same frozen impact records. The original certificate may "
        "skip both directions. Otherwise measure one central difference, then bound the paid "
        "decision with the other pair of coordinates unknown. Each tree follows known splits "
        "and retains both branches on unknown splits. The same strict margin guard applies. "
        "Every gated decision must match the full paid action, including stops.", "",
        "| Task | First | Gated | Skip both | Skip second / first measured | Share | "
        "Calls before ordering | Calls after ordering |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        share = "–" if r["conditional_share"] is None else f"{100*r['conditional_share']:.1f}%"
        note.append(f"| {r['task']} | {r['first']} | {r['gated']} | {r['skip_both']} | "
                    f"{r['skip_second']} / {r['first_measured']} | {share} | "
                    f"{r['certified_calls']} | {r['ordered_calls']} |")
    note += ["", "A missing share indicates no first direction was needed. Each measured "
             "direction costs two extra gradient calls. The before column includes the cheap "
             "certificate. The [full counts](probe.csv) also show unfiltered calls and forced "
             "keep and stop counts at both stages. Calls exclude training and prefix observations.",
             "", "This is an exploratory computation on reused outcomes. No network was retrained. "
             "The extra traversal, direction generation and runtime overhead are unmeasured. "
             "Fewer calls alone cannot establish faster training or validate choosing an order "
             "on a new task.", ""]
    return {"probe.csv": buf.getvalue().encode(), "NOTE.md": "\n".join(note).encode()}


def execute(stage, root=ROOT):
    lines = [s for s in (root/"NEXT.md").read_text().splitlines() if re.match(r"^\s*Probe\s+[0-9]", s)]
    match = re.fullmatch(r"Probe ([1-9][0-9]*) \| directions \| 2", lines[0]) if len(lines)==1 else None
    if not match or stage not in ("run", "replay"):
        raise ValueError("Expected one approved two-direction probe")
    number = int(match[1])
    folder = root/"results"/f"probe-{number}"
    if folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("Unexpected output path")
    outputs = render(number, calculate())
    if stage == "run":
        folder.mkdir(parents=True, exist_ok=True)
    if not folder.is_dir() or any(f.is_symlink() or f.name not in outputs for f in folder.iterdir()):
        raise ValueError("Unexpected output directory")
    for name, data in outputs.items():
        path = folder/name
        if path.exists() and path.read_bytes() != data:
            raise ValueError("Report changed "+name)
    for name, data in outputs.items():
        path = folder/name
        if stage == "run" and not path.exists():
            with path.open("xb") as f:
                f.write(data)
        if not path.is_file() or path.read_bytes() != data:
            raise ValueError("Missing or changed "+name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "replay"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    execute(args.stage)
    print("Verified directions "+args.stage)
