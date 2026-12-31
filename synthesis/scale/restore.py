"""Restore only the whitelisted CPU benchmark receipts from gh run view --log."""
import argparse
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import re

EXPECTED = {"session.json", "complete.json"} | {
    f"{model}-{i:02}.json.gz" for model in ("average", "segments") for i in range(18)
}


def restore(lines, target, revision):
    chunks = {name: [] for name in EXPECTED}
    final = None
    for line in lines:
        match = re.search(r"(?:^|\s)SL4 (\S+) (\d+) (\S+)\s*$", line)
        if match:
            name, index, data = match.groups()
            if name not in chunks or int(index) != len(chunks[name]) or len(data) > 3800:
                raise ValueError("Unexpected receipt or fragment sequence")
            chunks[name].append(data)
        end = re.search(r"(?:^|\s)SLDONE ([0-9a-f]{64})\s*$", line)
        if end:
            if final:
                raise ValueError("Multiple digests")
            final = end[1]
    raw = {k: b64decode("".join(parts), validate=True) for k, parts in chunks.items()}
    complete = raw.pop("complete.json")
    if sha256(complete).hexdigest() != final:
        raise ValueError("Missing or damaged completion record")
    if json.loads(complete)["files"] != {k: sha256(v).hexdigest() for k, v in raw.items()}:
        raise ValueError("Missing or damaged receipts")
    session = json.loads(raw["session.json"])
    if session["phase"] != "ci" or session["revision"] != revision or not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Wrong revision or mode")
    target.mkdir(parents=True, exist_ok=False)
    for name, data in {**raw, "complete.json": complete}.items():
        (target / name).write_bytes(data)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    with args.log.open(encoding="utf-8-sig") as stream:
        print(restore(stream, args.target, args.revision))
