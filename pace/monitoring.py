"""Run or verify the approved, post-release monitoring sensitivity study."""
import argparse
from pathlib import Path
import re

from . import study
from .envelope import produce

ROOT = study.BASE.parent / "frontiers"


def execute(stage, root=ROOT):
    lines = [s for s in (root/"NEXT.md").read_text().splitlines() if re.match(r"^\s*Probe\s+[0-9]", s)]
    match = re.fullmatch(r"Probe ([1-9][0-9]*) \| monitoring \| 1", lines[0]) if len(lines)==1 else None
    if not match or stage not in ("run", "replay"):
        raise ValueError("Expected one approved monitoring probe")
    number = int(match[1])
    folder = root/"results"/f"probe-{number}"
    if folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("Unexpected output path")
    study.replay()
    outputs = produce(study.read(study.OUT / "shadow.jsonl"), study.verify(), number)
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
    execute(args.stage)
    print("Verified monitoring "+args.stage)
