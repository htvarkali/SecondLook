"""Reproduce the review tables from anonymized counts. No network or RNG."""
import csv
from dataclasses import dataclass
from math import floor, fsum, isclose, sqrt
from statistics import fmean, pvariance, variance
from typing import NamedTuple

from audit import LABELS, ROOT, Replay, replay
from subsets import Moments, subset_moments, vote_moments

N = 64
K = 31  # Largest odd subset strictly smaller than every matched panel size.


@dataclass(frozen=True)
class Bank:
    gold: int
    wrong: tuple[int, ...]
    prompt: int
    pilot: Replay

    def adaptive(self, target, corrected):
        """Conditional moments for a target that scores unanimous banks 0 or 1."""
        a = self.gold * (self.gold - 1) / (N * (N - 1))
        d = self.pilot.finish_probability
        if not d:
            return Moments(a, a)
        score = (target - a) / d if corrected else target
        return Moments(target if corrected else a + d * target, a + d * score**2)

    def random_finish(self, m, draws):
        """Unbiased 64-target score using every m-subset on completed banks."""
        u = (draws - m) / (N - m)
        if not 0 < u <= 1:
            raise ValueError("The completion probability must be in (0, 1]")
        prefix = vote_moments(self.gold, self.wrong, m)
        target = self.pilot.target
        completed = prefix.mean + (target - prefix.mean) / u
        return Moments(target, (1 - u) * prefix.second + u * completed**2)


def load_banks():
    with (ROOT / "prompt_tokens.csv").open(newline="") as file:
        prompts = {int(r["question"]): int(r["prompt_tokens_per_draw"]) for r in csv.DictReader(file)}
    groups = {"low": [], "medium": []}
    keys = {}
    with (ROOT / "histograms.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            i = int(row["question"])
            g = LABELS.index(row["gold"])
            h = [int(row[f"count_{x}"]) for x in LABELS]
            costs = [int(row[f"tokens_{x}"]) for x in LABELS]
            banks = groups[row["effort"]]
            if i != len(banks) or g != keys.setdefault(i, g) or g == len(LABELS) - 1:
                raise ValueError("Question sequence or reference mismatch")
            if sum(h) != N or min(h + costs) < 0 or any(c and not x for x, c in zip(h, costs)):
                raise ValueError("Malformed histogram or token total")
            pilot = replay(h, costs, g)
            gold = h.pop(g)
            banks.append(Bank(gold, tuple(sorted(filter(bool, h), reverse=True)), prompts[i], pilot))
    if len(prompts) != 600 or any(len(banks) != 600 for banks in groups.values()):
        raise ValueError("Expected 600 common questions at both settings")
    return groups


class Risk(NamedTuple):
    bias: float
    fixed_mse: float
    total_mse: float


def risk(scores, targets):
    """Questions are independent conditional on a fixed allocation size."""
    q = len(targets)
    means = [x.mean for x in scores]
    bias = fmean(means) - fmean(targets)
    fixed = bias**2 + fsum(x.variance for x in scores) / q**2
    return Risk(bias, fixed, fixed + pvariance(means) / q)


def mix(x, function):
    """One randomized sample size shared by all questions in a replay."""
    lower = floor(x)
    weight = x - lower
    low = function(lower)
    if weight == 0:
        return low
    high = function(lower + 1)
    return Risk(*((1 - weight) * a + weight * b for a, b in zip(low, high)))


def full_rows(targets, count):
    """Mean of U(64,64) on count questions chosen without replacement."""
    q = len(targets)
    return Risk(0., (1 / count - 1 / q) * variance(targets), pvariance(targets) / count)


def budget(banks, prompts):
    full = fsum(b.pilot.all_tokens + prompts * b.prompt * N for b in banks)
    used = fsum(b.pilot.all_tokens - b.pilot.saved_tokens
                + prompts * b.prompt * b.pilot.expected_calls for b in banks)
    return full, used, N * used / full


def analyze(effort, banks):
    budgets = {unit: budget(banks, prompts) for unit, prompts in
               [("completion", False), ("prompt_plus_completion", True)]}
    sizes = sorted({floor(t) + inc for _, _, t in budgets.values() for inc in (0, 1)})
    targets = [b.pilot.target for b in banks]
    direct = {n: [vote_moments(b.gold, b.wrong, n) for b in banks] for n in sizes}
    subsets = [subset_moments(b.gold, b.wrong, sizes, K) for b in banks]
    smaller = [s[sizes[0]].mean for s in subsets]
    original_draws = fmean(b.pilot.expected_calls for b in banks)
    for unit, (full, used, t) in budgets.items():
        def record(name, r, target=N, draws=t, cost=used):
            return dict(effort=effort, token_basis=unit, target_votes=target, method=name,
                        questions=len(banks), reference_pct=100 * fmean(targets if target == N else smaller),
                        expected_tokens=cost, full_tokens=int(full), mean_draws=draws,
                        bias_pp=100*r.bias, fixed_rmse_pp=100*sqrt(r.fixed_mse),
                        total_rmse_pp=100*sqrt(r.total_mse))

        def adaptive(values, corrected):
            return risk([b.adaptive(y, corrected) for b, y in zip(banks, values)], values)

        def subset_risk(values):
            return mix(t, lambda n: risk([s[n] for s in subsets], values))

        if not isclose(t * full / N, used, abs_tol=1e-7):
            raise ArithmeticError("Expected token costs differ")
        yield record("corrected", adaptive(targets, True), draws=original_draws)
        yield record("uncorrected", adaptive(targets, False), draws=original_draws)
        yield record("equal_draws", mix(t, lambda n: risk(direct[n], targets)))
        yield record("all_subsets_31_proxy", subset_risk(targets))
        yield record("all_subsets_64_random_questions",
                     mix(t * len(banks) / N, lambda q: full_rows(targets, q)))
        for m in (16, 31):
            yield record(f"random_completion_U{m}", risk([b.random_finish(m, t) for b in banks], targets))
        # A common, estimable target for literal all-subsets averaging.
        yield record("corrected", adaptive(smaller, True), K, original_draws)
        yield record("all_subsets_31", subset_risk(smaller), K)
        # Bracket the matched cost by its neighboring deterministic allocations.
        for n in (floor(t), floor(t) + 1):
            yield record(f"fixed_{n}", risk(direct[n], targets), draws=n, cost=full*n/N)
        yield record("complete_reference", full_rows(targets, len(banks)), draws=N, cost=full)


def main():
    rows = []
    for effort, banks in load_banks().items():
        print(f"Computing exact moments for {effort} effort...", flush=True)
        rows.extend(analyze(effort, banks))
    with (ROOT / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
