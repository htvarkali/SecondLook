"""Exact random-order replay for a fixed bank. Run python3 audit.py offline."""
from collections import defaultdict
import csv
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
LABELS = 'ABCDEFGHIJX'  # X pools malformed or empty responses and always loses credit.


@dataclass(frozen=True)
class Replay:
    target: float
    accuracy_one: float
    finish_probability: float
    corrected_variance: float
    shortcut_variance: float
    shortcut_bias: float
    expected_calls: float
    saved_tokens: float
    all_tokens: int


def plurality_credit(counts, gold):
    highest = max(counts)
    return float(counts[gold] == highest) / counts.count(highest)


def corrected_score(counts, gold):
    """Use only on the branch where two different answers caused full collection."""
    n = sum(counts)
    c = counts[gold]
    diff_pairs = n*(n-1) - sum(h*(h-1) for h in counts)
    if not diff_pairs:
        raise ValueError('The disagreement branch cannot see a unanimous bank')
    return (n*(n-1)*plurality_credit(counts, gold) - c*(c-1)) / diff_pairs


def replay(counts, costs, gold):
    """Integrate over every possible ordered pair without using later votes to stop."""
    n = sum(counts)
    pairs = n * (n - 1)
    same = sum(h*(h-1) for h in counts)
    c = counts[gold]
    a = c*(c-1) / pairs
    d = (pairs - same) / pairs
    value = plurality_credit(counts, gold)
    score = corrected_score(counts, gold) if d else 0.0
    if abs(a + d*score - value) > 1e-12:
        raise ArithmeticError('Expectation does not match the full vote')
    var = max(0.0, a + d*score**2 - value**2)
    naive = a + d*value
    naive_var = max(0.0, a + d*value**2 - naive**2)
    # A token is skipped if the first two agree and neither is its own answer.
    saved = sum(cost * (same - 2*(h-1)) / pairs for h, cost in zip(counts, costs))
    return Replay(value, c/n, d, var, naive_var, naive-value, 2+(n-2)*d, saved, sum(costs))


def read_data():
    runs = defaultdict(list)
    with (ROOT / 'histograms.csv').open(newline='') as file:
        for row in csv.DictReader(file):
            counts = [int(row[f'count_{x}']) for x in LABELS]
            costs = [int(row[f'tokens_{x}']) for x in LABELS]
            if sum(counts) != 64 or row['gold'] not in LABELS[:-1]:
                raise ValueError('Invalid histogram')
            runs[row['effort']].append(replay(counts, costs, LABELS.index(row['gold'])))
    return runs


def summarize(rows):
    m = len(rows)
    u = mean(r.finish_probability for r in rows)
    if not 0 < u < 1:
        raise ValueError('Random audit requires an interior completion probability')
    # Independent random completion with exactly the same expected answer count.
    # Score on unfinished cases = correctness averaged over two calls. On completed
    # cases the score is p + (F-p)/u with p the full-bank fraction correct.
    # Use the finite-population variance of the two-call mean on unfinished cases.
    random_var = sum((1-u) * (
        (62/126)*r.accuracy_one*(1-r.accuracy_one) +
        (r.target-r.accuracy_one)**2/u) for r in rows) / m**2
    bias = mean(r.shortcut_bias for r in rows)
    return {
        'questions': m,
        'target_percent': 100*mean(r.target for r in rows),
        'mean_calls': mean(r.expected_calls for r in rows),
        'calls_saved_percent': 100*(1-mean(r.expected_calls for r in rows)/64),
        'completion_tokens_saved_percent': 100*sum(r.saved_tokens for r in rows)/sum(r.all_tokens for r in rows),
        'corrected_rmse_pp': 100*sqrt(sum(r.corrected_variance for r in rows))/m,
        'random_audit_rmse_pp': 100*sqrt(random_var),
        'shortcut_bias_pp': 100*bias,
        'shortcut_rmse_pp': 100*sqrt(bias**2+sum(r.shortcut_variance for r in rows)/m**2),
    }


if __name__ == '__main__':
    for effort, sample in read_data().items():
        print(f'gpt-oss-20b ({effort})')
        for name, value in summarize(sample).items():
            print(f'  {name:<35} {value:10.5f}')
