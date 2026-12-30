"""Build question-level histograms from pinned Scorio Lite SuperGPQA files.

Needs Python 3.10+, DuckDB and curl. The offline analysis does not need them all.
Use --cache /path/to/directory to reuse shards. No model or dataset code runs.
"""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

import duckdb

ROOT = Path(__file__).resolve().parent
REVISION = '8a00506b9f016b7136b366f105f137d5947d5093'
URL = f'https://huggingface.co/datasets/harimo/scorio-lite/resolve/{REVISION}/meta-gpqa'
CHOICES = 'ABCDEFGHIJ'
INVALID = '_'
FIELDS = CHOICES + INVALID
N = 64


def download(cache, effort, index):
    file = cache / f'{effort}-{index}.parquet'
    if not file.exists():
        url = f'{URL}/gpt-oss-20b_{effort}/super_gpqa-{index:05d}.parquet'
        temporary = file.with_suffix('.part')
        subprocess.run(['curl', '-q', '-fsSL', '--retry', '2', '--max-time', '90',
                        url, '-o', str(temporary)], check=True)
        temporary.replace(file)
    return str(file)


def summarize(files, effort):
    src = duckdb.read_parquet(files)
    rows = duckdb.sql("""
        SELECT uuid, seed, ground_truth, evalscope_extracted_answer,
               evalscope_is_correct, num_completion_tokens, model_key
        FROM src WHERE seed BETWEEN 0 AND 63 ORDER BY uuid, seed
    """).fetchall()
    banks = {}
    for uid, seed, gold, answer, correct, tokens, model in rows:
        if model != f'gpt-oss-20b_{effort}' or gold not in set(CHOICES):
            raise ValueError('Unexpected release configuration or reference answer')
        answer = answer if answer in set(CHOICES) else INVALID
        if int(answer == gold) != correct:
            raise ValueError('Grading mismatch')
        target, counts, costs = banks.setdefault(uid, (gold, [0]*len(FIELDS), [0]*len(FIELDS)))
        if target != gold or seed != sum(counts) or tokens < 0:
            raise ValueError('Check missing seeds, labels or costs')
        k = FIELDS.index(answer)
        counts[k] += 1
        costs[k] += tokens
    if len(banks) != 600 or any(sum(c) != N for _, c, _ in banks.values()):
        raise ValueError('Expected 600 questions with 64 answers each')
    return banks


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    settings = {}
    for effort in ('low', 'medium'):
        files = [download(cache, effort, i) for i in range(0, 36, 6)]
        settings[effort] = summarize(files, effort)
    if settings['low'].keys() != settings['medium'].keys():
        raise ValueError('Settings use different questions')
    with (ROOT / 'histograms.csv').open('w', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['effort', 'question', 'gold'] + [
            f'{field}_{x}' for field in ('count','tokens') for x in CHOICES + 'X'])
        for effort, banks in settings.items():
            for i, uid in enumerate(sorted(banks)):
                gold, counts, costs = banks[uid]
                if gold != settings['low'][uid][0]:
                    raise ValueError('Reference mismatch across settings')
                writer.writerow([effort, i, gold, *counts, *costs])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path)
    args = parser.parse_args()
    if args.cache is None:
        with tempfile.TemporaryDirectory() as temp:
            prepare(Path(temp))
    else:
        prepare(args.cache)
