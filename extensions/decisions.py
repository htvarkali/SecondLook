"""Frozen first-hit policies from disjoint (hit, cheap, rich) cohorts."""
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

METHODS = ("Fixed", "MissCheap", "MissRich", "TimeCheap", "TimeRich", "Progress")
MULTIPLIERS = (.5, .75, 1., 1.25, 1.5, 2., 3.)


def _cohort(data, t, deadline):
    hit, cheap, rich = (np.asarray(x, dtype=float) for x in data)
    if (hit.ndim != 1 or not hit.size or np.isnan(hit).any() or (hit < 0).any()
            or np.any(hit != np.floor(hit))):
        raise ValueError("Expected nonnegative integer first hits or +inf")
    hit = np.minimum(hit, deadline + 1).astype(np.int64)
    for x in (cheap, rich):
        if x.ndim != 2 or len(x) != len(hit) or not x.shape[1] or not np.isfinite(x[hit > t]).all():
            raise ValueError("Expected aligned matrices with finite survivor features")
    return hit, cheap, rich


def _targets(hit, cuts, t):
    """Each work column is scaled to [0, 1] to balance the two regression targets."""
    left = hit[:, None] - t
    span = cuts - t
    return np.column_stack((left <= span, np.minimum(left, span) / span))


def _miss(model, x):
    return np.full(len(x), model) if isinstance(model, float) else model.predict_proba(x)[:, 1]


def _time_outputs(model, x, cuts, t):
    probability, fraction = np.split(model.predict(x), 2, axis=1)
    return probability, fraction * (cuts - t)


def _accuracy(x):
    """Checkpoint monitoring accuracy in the full prefix or a synthetic fixture."""
    return x[:, 11 if x.shape[1] >= 15 else 0]


@dataclass(frozen=True)
class Choice:
    cutoff: int
    threshold: float | None = None
    fallback: bool = False
    multiplier: float | None = None


def _select(hit, cuts, t, fee, candidates, *, time_rule=False):
    """Candidates yield (threshold or multiplier, continuation mask) in tie-break order."""
    best, choice = np.inf, None
    at_risk = hit[:, None] > t
    for threshold, keep in candidates:
        stop = np.where(at_risk & ~keep, t, cuts)
        spend = (np.minimum(stop, hit[:, None]) + fee * at_risk).sum(axis=0)
        solves = (hit[:, None] <= stop).sum(axis=0)
        cost = np.divide(spend, solves, out=np.full(len(cuts), np.inf), where=solves > 0)
        j = int(np.argmin(cost))
        if cost[j] < best:
            best = float(cost[j])
            choice = (Choice(int(cuts[j]), multiplier=threshold) if time_rule
                      else Choice(int(cuts[j]), threshold))
    return choice, best if choice is not None else None


def _fixed(hit, cuts, t):
    return _select(hit, cuts, t, 0., [(None, np.ones((len(hit), 1), dtype=bool))])


@dataclass(frozen=True)
class Policy:
    t: int
    deadline: int
    cutoffs: tuple
    h: float
    seed: int
    trees: int
    fit_value: float | None
    choices: dict
    models: dict

    def spec(self):
        """JSON-safe decision parameters. Recreate forests from the same fit rows."""
        return dict(t=self.t, deadline=self.deadline, cutoffs=list(self.cutoffs), h=self.h,
                    seed=self.seed, trees=self.trees, fit_value=self.fit_value,
                    choices={k: asdict(v) for k, v in self.choices.items()})

    def _predict(self, method, x):
        choice = self.choices[method]
        if not len(x) or method == "Fixed" or choice.fallback:
            return np.full(len(x), choice.cutoff, dtype=np.int64)
        if method == "Progress":
            keep = _accuracy(x) >= choice.threshold
        elif method.startswith("Miss"):
            keep = _miss(self.models[method], x) < choice.threshold
        else:
            p, work = _time_outputs(self.models[method], x, np.asarray(self.cutoffs), self.t)
            j = self.cutoffs.index(choice.cutoff)
            keep = choice.multiplier * self.fit_value * p[:, j] > work[:, j]
        return np.where(keep, choice.cutoff, self.t)

    def predict_one(self, method, cheap, rich=None):
        """Return one absolute stop for one survivor, calling only that method."""
        x = np.asarray(rich if method.endswith("Rich") else cheap, dtype=float)
        if x.ndim != 2 or x.shape[0] != 1 or not np.isfinite(x).all():
            raise ValueError("Expected one 2-D survivor row for the selected method")
        return int(self._predict(method, x)[0])

    def predict(self, cheap, rich):
        """Return absolute stop arrays for an already filtered survivor cohort."""
        cheap, rich = np.asarray(cheap, dtype=float), np.asarray(rich, dtype=float)
        if (cheap.ndim != 2 or rich.ndim != 2 or len(cheap) != len(rich)
                or not np.isfinite(cheap).all() or not np.isfinite(rich).all()):
            raise ValueError("Expected aligned, finite 2-D survivor matrices")
        return {k: self._predict(k, rich if k.endswith("Rich") else cheap) for k in METHODS}

    def evaluate(self, data):
        hit, cheap, rich = _cohort(data, self.t, self.deadline)
        alive = hit > self.t
        results = {}
        for method, stops in self.predict(cheap[alive], rich[alive]).items():
            planned = hit.copy()
            planned[alive] = stops
            stop = np.minimum(planned, hit)
            measured = alive & method.endswith("Rich")
            surcharge = self.h * measured
            results[method] = dict(planned=planned, stop=stop, cost=stop + surcharge,
                                   success=hit <= planned, warning=alive & (planned == self.t),
                                   measured=measured, surcharge=surcharge)
        return results


def fit(fit_data, tune_data, *, t, deadline, cutoffs, h, seed=0, trees=256):
    """Estimate forests and the reference value on fit, select rules on tune."""
    raw = np.asarray(cutoffs, dtype=float)
    if (not 0 <= t < deadline or int(t) != t or int(deadline) != deadline or raw.ndim != 1
            or not raw.size or np.any(raw != np.floor(raw)) or np.any((raw <= t) | (raw > deadline))):
        raise ValueError("Require integer cutoffs with 0 <= t < cutoff <= deadline")
    if not np.isfinite(h) or h < 1 or trees < 1 or int(trees) != trees:
        raise ValueError("Require h >= 1 and a positive integer tree count")
    cuts = np.unique(raw.astype(np.int64))
    train, a, b = _cohort(fit_data, t, deadline)
    tune, u, v = _cohort(tune_data, t, deadline)
    if a.shape[1] != u.shape[1] or b.shape[1] != v.shape[1]:
        raise ValueError("Feature dimensions differ across cohorts")
    _, value = _fixed(train, cuts, t)
    fixed, _ = _fixed(tune, cuts, t)
    fixed = fixed or Choice(int(cuts[-1]), fallback=True)
    fallback = Choice(fixed.cutoff, fallback=True)
    choices, models = {"Fixed": fixed}, {}
    train_alive, tune_alive = train > t, tune > t
    progress = _accuracy(u)
    levels = np.unique(progress[tune_alive])
    candidates = ((float(q), progress[:, None] >= q) for q in [0., *levels[levels > 0.]])
    selected, _ = _select(tune, cuts, t, 0., candidates)
    choices["Progress"] = selected if selected and tune_alive.any() else fallback
    params = dict(n_estimators=int(trees), min_samples_leaf=5, max_features="sqrt",
                  random_state=int(seed), n_jobs=1)
    for suffix, x, z, fee in (("Cheap", a, u, 0.), ("Rich", b, v, float(h))):
        miss, time = "Miss" + suffix, "Time" + suffix
        choices[miss] = choices[time] = fallback
        if not train_alive.any() or not tune_alive.any():
            continue
        x = x[train_alive]
        y = train[train_alive] > deadline
        models[miss] = (float(y[0]) if np.all(y == y[0])
                        else RandomForestClassifier(**params).fit(x, y))
        scores = np.zeros(len(tune))
        scores[tune_alive] = _miss(models[miss], z[tune_alive])
        levels = np.quantile(scores[tune_alive], np.linspace(.2, .98, 40), method="linear")
        candidates = ((float(q), scores[:, None] < q) for q in [*levels, 2.])
        selected, _ = _select(tune, cuts, t, fee, candidates)
        choices[miss] = selected or fallback
        if value is not None:
            models[time] = RandomForestRegressor(**params).fit(x, _targets(train[train_alive], cuts, t))
            prob = np.zeros((len(tune), len(cuts)))
            work = np.zeros_like(prob)
            prob[tune_alive], work[tune_alive] = _time_outputs(models[time], z[tune_alive], cuts, t)
            candidates = ((a, a * value * prob > work) for a in MULTIPLIERS)
            selected, _ = _select(tune, cuts, t, fee, candidates, time_rule=True)
            choices[time] = selected or fallback
    return Policy(int(t), int(deadline), tuple(map(int, cuts)), float(h), int(seed),
                  int(trees), value, choices, models)


def summarize(results):
    rows = []
    for method, record in results.items():
        solved = int(record["success"].sum())
        spend = float(record["cost"].sum())
        rows.append(dict(method=method, n=len(record["cost"]), solves=solved,
                         success_rate=float(record["success"].mean()),
                         warnings=int(record["warning"].sum()),
                         measured_rate=float(record["measured"].mean()), spend=spend,
                         cost=spend/solved if solved else None))
    return rows


def paired(results, method, reference, seed=0, B=5000, alpha=.005):
    """Paired percentile interval for relative cost per solve, in percent."""
    if B < 1 or not 0 < alpha < 1:
        raise ValueError("Require B >= 1 and alpha strictly between 0 and 1")
    a, b = results[method], results[reference]
    n = len(a["cost"])
    if not n or any(r[k].shape != (n,) for r in (a, b) for k in ("cost", "success")):
        raise ValueError("Expected paired nonempty records")

    def delta(index):
        ca, cb = (r["cost"][index].sum(axis=-1) for r in (a, b))
        sa, sb = (r["success"][index].sum(axis=-1) for r in (a, b))
        valid = (sa > 0) & (sb > 0) & (cb > 0)
        return 100 * (np.divide(ca*sb, cb*sa, where=valid, out=np.full(np.shape(ca), np.nan)) - 1)

    point = delta(slice(None))
    draws = np.full(B, np.nan)
    if np.isfinite(point):
        rng = np.random.default_rng(seed)
        for i in range(0, B, 256):
            count = min(B-i, 256)
            draws[i:i+count] = delta(rng.integers(n, size=(count, n)))
    valid = int(np.isfinite(draws).sum())
    low, high = (map(float, np.quantile(draws, [alpha/2, 1-alpha/2]))
                 if valid == B else (None, None))
    return dict(method=method, reference=reference,
                pct=float(point) if np.isfinite(point) else None, low=low, high=high,
                valid_boot=valid, n_boot=B)
