"""Rebuild the exploratory schedule transfer appendix on the development rows."""

import argparse
from pathlib import Path

from collect import encode
from report import HERE, read_records
from transfer import transfer_report


def render_transfer(source, dest):
    rows, _, _ = read_records(source)
    folds, text = transfer_report(rows)
    intro = (
        "# Does the fitted schedule carry over?\n\n"
        "This extra diagnostic was designed during collection. It reuses the development logs. "
        "It does not change the [prespecified report](REPORT.md) or authorize new starts. "
        "[Per-fold decisions](folds.jsonl) include all fitted masks and replay charges.\n\n"
    )
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "TRANSFER.md").write_text(intro + text.strip() + "\n")
    (dest / "folds.jsonl").write_text("".join(encode(fold) + "\n" for fold in folds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render_transfer(args.input, args.out)
