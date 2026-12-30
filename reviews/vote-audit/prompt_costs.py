"""Record only the common per-call prompt length for each pilot question."""
import argparse
import csv
from pathlib import Path

import duckdb

from prepare import ROOT, download


def prompt_lengths(cache, effort):
    files = [download(cache, effort, i) for i in range(0, 36, 6)]
    src = duckdb.read_parquet(files)
    rows = duckdb.sql("""
        SELECT uuid, min(num_prompt_tokens), max(num_prompt_tokens),
               count(num_prompt_tokens), count(DISTINCT seed)
        FROM src WHERE seed BETWEEN 0 AND 63 GROUP BY uuid ORDER BY uuid
    """).fetchall()
    if len(rows) != 600 or any(
        n != 64 or seeds != 64 or low != high or low < 0
        for _, low, high, n, seeds in rows
    ):
        raise ValueError("Unexpected bank size or inconsistent prompt lengths")
    return [(uid, low) for uid, low, *_ in rows]


def prepare_prompts(cache):
    cache.mkdir(parents=True, exist_ok=True)
    rows = prompt_lengths(cache, "low")
    if rows != prompt_lengths(cache, "medium"):
        raise ValueError("Questions or prompt lengths differ across efforts")
    with (ROOT / "prompt_tokens.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["question", "prompt_tokens_per_draw"])
        writer.writerows((i, length) for i, (_, length) in enumerate(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    prepare_prompts(parser.parse_args().cache)
