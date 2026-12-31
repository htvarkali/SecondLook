"""Rebuild the locked AG News contrasts from the public receipts."""
import argparse
from datetime import datetime
from replay import HERE, development, load, audit, TASKS, ARMS, N

REV = "11f08b32aae7ee15f8d646a2cf90a04fccf2379e"
RUN = "https://github.com/htvarkali/SecondLook/actions/runs/52935323813"
TITLES = {"average": "Pooled", "segments": "Two segments"}
HOSTS = {"local": "M1", "ci": "Linux"}


def pretty(key):
    return key.replace("_", " ").title()


def val(n):
    return "—" if n is None else f"{n:.2f}"


def fields(sequence):
    return "| " + " | ".join(map(str, sequence)) + " |"


def header(lines, columns):
    lines.extend(["", fields(columns), fields(["---"] + ["---:"]*(len(columns)-1))])


def contrast_lines(lines, results, strict):
    lines.append("\n#### " + ("Credit the original first hit only" if strict else "Credit any verified hit"))
    header(lines, ["First vs second", "Saving (%)", "Lower", "Upper", "Block 1", "Block 2", "Undefined"])
    for family, name in [("primary_vs", "Move"), ("later_vs", "Late Move")]:
        for arm in ARMS:
            if arm not in results[family]:
                continue
            row = results[family][arm]
            if strict:
                row = row["strict"]
            stats = [row["percent"], *row["ci9875"], *row["halves"]]
            lines.append(fields([name+" vs "+pretty(arm), *map(val, stats), row["undefined"]]))


def cell(lines, host, task, results, prices):
    arms = results["arms"]
    lines.append(f"\n### {host} · {TITLES[task]}")
    lines.append("\nTable construction in ms, split across 18 starts. "
                 + ", ".join(f"{pretty(k)} {val(v/1e6)}" for k,v in sorted(prices.items()))+".")
    header(lines, ["Arm", "Hits", "First", "Late", "Lost", "Delay", "Wrong", "Flips", "Invalid", "Items/hit"])
    for arm in ARMS:
        a = arms[arm]
        counts = [a[k] for k in ("verified", "strict", "delayed", "lost", "delay_updates",
                                 "wrong", "mismatch", "invalid")]
        lines.append(fields([pretty(arm), *counts, val(a["items_per_hit"])]))
    header(lines, ["Arm", "Setup", "Train", "Check", "Order", "ms/hit", "ms/first"])
    for arm in ARMS:
        a = arms[arm]
        costs = [a["ms_components"][k] for k in ("setup", "train", "check", "order")]
        lines.append(fields([pretty(arm), *map(val, costs+[a["ms_per_hit"], a["strict_ms"]])]))
    contrast_lines(lines, results, False)
    contrast_lines(lines, results, True)


def winner(record, metric):
    times = {k: a[metric] for k,a in record["arms"].items() if a[metric] is not None}
    return pretty(min(times, key=times.get)) if times else "—"


def build():
    freeze = development(HERE/"development", False)
    start = load(HERE/"development/session.json")["utc"]
    seconds = (datetime.fromisoformat(freeze["utc"])-datetime.fromisoformat(start)).total_seconds()
    findings, details = [], []
    for host, label in HOSTS.items():
        folder = HERE/"results"/host
        meta = load(folder/"session.json")
        if meta["phase"] != host or meta["revision"] != (REV if host=="ci" else None):
            raise ValueError("Wrong benchmark session")
        cells = audit(folder, freeze)
        env = meta["environment"]
        details.append(f"\n## {label} · {env['cpu']}")
        details.append(f"\n{env['os']} {env['machine']}, Python {env['python']}, "
                       f"PyTorch {env['torch']}, NumPy {env['numpy']}. Start {meta['utc']}.")
        for task in TASKS:
            record = cells[task]
            findings.append((label, task, record))
            cell(details, label, task, record, load(folder/f"{task}-00.json.gz")["prices"])
    lines = ["# Does moving current errors forward save training time?",
             "\n[Design](PROTOCOL.md) · [Frozen policies](development/freeze.json) · "
             f"[Linux run]({RUN}) · [Raw records](results) · [Reproduce](README.md)",
             "\nMove pays for a full check, sorts by margin, then promotes the smallest set of "
             "observed errors sufficient for rejection after each failed screen. It must see them again to reject. Fixed keeps "
             "the initial order. Both scan the entire panel to certify success."]
    header(lines, ["Host", "Model", "Fastest per hit", "Fastest per first", "Eligible", "Full + Uniform", "All controls"])
    for label, task, r in findings:
        lines.append(fields([label, TITLES[task], winner(r,"ms_per_hit"), winner(r,"strict_ms"),
                             *("yes" if r[k] else "no" for k in ("eligible","method","strongest"))]))
    basic, strong = [sum(int(r[k]) for _,_,r in findings) for k in ("method","strongest")]
    lines += [f"\nMove passed the Full and Uniform comparison in **{basic}/4** cells and "
              f"the all-control comparison in **{strong}/4**. Transfer requires four of four. "
              "The fastest columns are descriptive minima among nine arms. A win requires the "
              "preselected Move to save at least 3% and have a positive lower interval endpoint "
              "against each required competitor, with at least 14 Full hits, zero observed "
              "prediction differences or invalid acceptances and no first-hit changes by Move or Fixed.",
              "\n## Pilot choices",
              f"\nThe development session took {seconds:.1f} seconds from opening its receipt to "
              "sealing its choices, including warm-up, fitting and recording. This one-time "
              "research cost is separate from the deployment clocks. Policies were chosen on M1 "
              "and transferred unchanged. Each target used eight development trajectories."]
    header(lines, ["Model", "Parameters", "Target / 12,288", "Accuracy", "Late starts", "Subset updates"])
    for task in TASKS:
        p = freeze["tasks"][task]
        lines.append(fields([TITLES[task], f"{p['params']:,}", p["target"], f"{100*p['target']/N:.2f}%",
                             p["late"], ", ".join(map(str,p["schedule"]))]))
    lines += ["\n## Reading the tables",
              "\nTime is total charged time divided by successes. Each cell has 18 matched starts per "
              "arm in two blocks. Failed starts stay in the numerator. First credits the original "
              "full-grid crossing only. Late counts later successes, Lost counts original hits "
              "never recovered, Delay sums extra updates to later hits. Wrong counts erroneous "
              "early rejections, Flips counts observed prediction differences from the full panel, "
              "and Invalid counts unverified acceptances. Items are examples scored.",
              "\nComponents are milliseconds per verified success. Setup includes the table "
              "share. Order includes margin computation, sorting, initial packing or promotion. "
              "Indexed reads during validation are charged to Check. Training includes the tail of a "
              "failed sparse schedule. Loading, warm-up, audit and storage are excluded. "
              "Only the last column of the time table uses the strict denominator.",
              "\nPositive percentages favor the first named arm. Intervals are paired 98.75% "
              "percentiles over 20,000 matched draws. Undefined counts draws with zero hits on "
              "either side, excluded from the endpoints. A dash marks an undefined value. "
              "Intervals condition on this panel, device and table charges. They do not cover "
              "all competitors simultaneously. Both hosts share the same seeds. The 648 attempts "
              "represent 36 model-seed pairs, each run under nine rules on two CPUs."]
    return "\n".join(lines+details)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    dest = HERE/"REPORT.md"
    check = parser.parse_args().check
    result = build()
    if check:
        if dest.read_text() != result:
            raise SystemExit("Report differs")
        print("Report matches")
    else:
        dest.write_text(result)
