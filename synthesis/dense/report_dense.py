"""Render the verified Covertype summary. Run study_dense.py replay --test first."""
import argparse
from datetime import datetime
import gzip
from hashlib import sha256
import json
from pathlib import Path

from analysis_dense import ARMS, DRAWS, STARTS

HERE = Path(__file__).resolve().parent
N = 12_288


def name(arm):
    return arm.replace("_", " ").title()


def value(x):
    return "—" if x is None else f"{x:.2f}"


def row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def header(lines, *labels):
    lines.extend(["", row(*labels), row("---", *(["---:"]*(len(labels)-1)))])


def verified(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Receipt mismatch for {path.name}")
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def receipts():
    """Read the hash-linked phase records, with only one raw group needed for table prices."""
    pilot, test = HERE/"development", HERE/"results"
    result = json.loads((test/"complete.json").read_bytes())
    session = verified(test/"session.json", result["files"]["session.json"])
    frozen = verified(pilot/"freeze.json", session["anchor"])
    development = verified(pilot/"session.json", frozen["files"]["session.json"])
    if (development["phase"] != "develop" or session["phase"] != "evaluate"
            or development["inputs"] != session["inputs"]
            or development["sources"] != session["sources"]
            or not development["utc"] <= frozen["utc"] <= session["utc"] <= result["utc"]):
        raise ValueError("Inconsistent pilot and evaluation receipts")
    # Setup components in the summary already include a share of each table.
    # Recover the separate one-time prices from the first matched group.
    prices = verified(test/"00.json.gz", result["files"]["00.json.gz"])["prices"]
    return development, frozen, session, result["summary"], prices


def contrasts(lines, summary, strict):
    label = "Credit the original first hit only" if strict else "Credit any verified hit"
    lines.append("\n### " + label)
    header(lines, "Comparison", "Saving (%)", "Lower", "Upper", "Block 1", "Block 2", "Undefined")
    pairs = [("Proxy vs "+name(a), summary["proxy_vs"][a]) for a in ARMS if a != "proxy"]
    pairs.append(("Quota vs Old", summary["quota_vs_old"]))
    for pair, contrast in pairs:
        stats = contrast["strict"] if strict else contrast
        numbers = (stats["percent"], *stats["ci998"], *stats["halves"])
        lines.append(row(pair, *map(value, numbers), stats["undefined"]))


def build(development, frozen, session, summary, prices):
    plan = frozen["plan"]
    arms = summary["arms"]
    if set(arms) != set(ARMS) or any(v["starts"] != STARTS for v in arms.values()):
        raise ValueError("Incomplete paired evaluation")
    if set(prices) != {"uniform", "single", "margin", "quota"}:
        raise ValueError("Missing or unexpected table cost")
    elapsed = datetime.fromisoformat(frozen["utc"]) - datetime.fromisoformat(development["utc"])
    env = session["environment"]
    lines = [
        "# Ranking and repair on a dense Covertype classifier",
        "\n[Protocol](PROTOCOL.md) · [Pilot choices](development/freeze.json) · "
        "[Raw records](results) · [Analysis](analysis_dense.py)",
        f"\n{STARTS} matched starts under {len(ARMS)} rules produced {STARTS*len(ARMS)} attempts. "
        "Proxy trains a smaller classifier to rank examples before the first dense check. "
        "Quota searches for a sampled number of errors outside the previous witness set. "
        "Old always inspects the previous witnesses first. Every acceptance requires a full count.",
        "\n## Prespecified decisions",
    ]
    header(lines, "Test", "Passed")
    for key, label in [
        ("eligible", "Eligibility"),
        ("method", "Proxy vs Full and Uniform"),
        ("strongest", "Proxy vs all eight full-grid controls"),
        ("all", "Proxy vs all eleven controls, including delayed schedules"),
        ("quota_win", "Quota vs Old"),
    ]:
        lines.append(row(label, "yes" if summary[key] else "no"))
    lines += [
        "\nEligibility requires at least 20 Full hits, zero observed prediction differences "
        "or invalid acceptances in any arm, and first-hit agreement with Full for Fixed, "
        "Move, Old, Quota and Proxy. Each win requires eligibility, at least 3% savings "
        "per verified hit and a positive lower interval endpoint against every listed control. "
        "The full-grid comparison adds Single, Margin, Fixed, Move, Old and Quota to Full "
        "and Uniform. The last Proxy test also includes Late, Schedule and Late Move.",
        "\n## Costs and hits",
        "\nTotal charged time includes failed starts. Divide by verified successes for ms/hit. "
        "Divide the same numerator by successes at the original Full crossing for ms/first. "
        "A dash marks an undefined result. The four components are ms per verified hit.",
    ]
    header(lines, "Rule", "Hits", "First", "Setup", "Train", "Check", "Order", "ms/hit", "ms/first")
    for arm in ARMS:
        r = arms[arm]
        parts = [r["ms_components"][k] for k in ("setup", "train", "check", "order")]
        lines.append(row(name(arm), r["verified"], r["strict"], *map(value, parts),
                         value(r["ms_per_hit"]), value(r["strict_ms"])))
    lines += [
        "\nSetup includes model initialization and the allocated table share. Train includes "
        "the tail of a failed schedule. Order includes proxy training, proxy inference, initial shuffling, sorting, "
        "packing and witness updates outside the read loop. Check includes the per-check "
        "shuffles, quota draws and indexed reads for Old or Quota as applicable. "
        "Loading, pilot fitting, warm-up, offline audit and storage are excluded.",
        "\nTable construction is already charged above. Each rule pays for its table once "
        f"across {STARTS} starts. The mean share below is per start.",
    ]
    header(lines, "Rule", "Build (ms)", "Mean share (ms)")
    for arm in ("uniform", "single", "margin", "quota"):
        ms = prices[arm] / 1e6
        lines.append(row(name(arm), f"{ms:.4f}", f"{ms/STARTS:.4f}"))
    lines += [
        "\n### Decision audit",
        "\nLate counts successes after the first hit. Lost counts Full hits never recovered. "
        "Delay sums additional updates for late successes. Wrong counts erroneous early rejections, "
        "Flips counts observed prediction differences and Invalid counts unverified acceptances. "
        "Items/hit counts dense validation examples scored per verified hit. Proxy inference "
        "is charged separately in Order.",
    ]
    header(lines, "Rule", "Late", "Lost", "Delay", "Wrong", "Flips", "Invalid", "Items/hit")
    for arm in ARMS:
        r = arms[arm]
        counts = [r[k] for k in ("delayed", "lost", "delay_updates", "wrong", "mismatch", "invalid")]
        lines.append(row(name(arm), *counts, value(r["items_per_hit"])))
    lines += [
        "\n### Turnover on failed checks",
        "\nAfter the first check, count a cap violation when more than 128 previously "
        "observed witnesses are correct at a currently failing checkpoint. Each rule "
        "carries its own witness history. Quota implements a chunked version of the "
        "[unit-price policy](../scale/REPAIR.md). The theorem assumes a known cap, "
        "individual reads and a promised failure. Timing includes complete successes.",
    ]
    header(lines, "Rule", "Failing transitions", "Above cap", "Above cap (%)")
    for arm in ("old", "quota"):
        r = summary["turnover"][arm]
        count, violations = r["transitions"], r["outside_cap"]
        lines.append(row(name(arm), count, violations, value(100*violations/count if count else None)))
    lines += [
        "\n## Paired comparisons",
        "\nPositive percentages favor the first rule. Savings equal 100 times one minus the "
        "ratio of the two costs per credited hit. Lower and Upper are paired 99.8% percentile "
        f"endpoints over {DRAWS:,} draws of complete matched starts. The two blocks each "
        "contain twelve starts. Undefined counts draws excluded because either rule had "
        "zero credited hits. The intervals describe variation conditional on this panel, "
        "device and table allocation. They do not guarantee simultaneous coverage.",
    ]
    contrasts(lines, summary, False)
    contrasts(lines, summary, True)
    lines += [
        "\n## Pilot and scope",
        f"\nThe 54–1024–1024–7 classifier has {plan['params']:,} parameters. Its selected "
        f"SGD rate was {plan['rate']}. The target was {plan['target']:,} correct out of "
        f"{N:,} ({100*plan['target']/N:.2f}%). Rejection requires {N-plan['target']+1:,} "
        f"observed errors. Late starts at update {plan['late']}. Schedule checks updates "
        f"{', '.join(map(str, plan['schedule']))}.",
        f"\nPilot elapsed time was {elapsed.total_seconds():.2f} seconds from the development "
        "session timestamp to the freeze timestamp, including warm-up and selection. "
        "Eight pilot trajectories at update 120 determined the target. The evaluation uses "
        "different starts and a separate panel.",
        f"\nThe evaluation started at {session['utc']} on an Apple M1 CPU "
        f"({env['os']} {env['machine']}, Python {env['python']}, PyTorch {env['torch']}, "
        f"NumPy {env['numpy']}, {env['threads']} PyTorch thread). This measures time to "
        "an early threshold on a random split of spatially related rows. It does not "
        "establish time to convergence or performance in a new geographic region.",
    ]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build(*receipts())
    target = HERE/"REPORT.md"
    if args.check:
        if target.read_bytes() != report.encode("utf-8"):
            raise SystemExit("Dense report differs from verified inputs")
        print("Dense report matches")
    else:
        target.write_text(report, encoding="utf-8")
