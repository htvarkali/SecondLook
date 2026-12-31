"""Small shared-slot games from LEVELS.md. Only solve() needs SciPy."""
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from math import fsum, isfinite

ROOT = (frozenset(), frozenset())
TOL = 1e-8


@dataclass
class Solution:
    saving: float
    by_placement: dict  # deficient set -> expected saving, including surplus cases
    policy: dict        # (sound, deficient) -> {unqueried index: probability}
    prior: dict         # deficient set -> adversary probability
    upper: float        # best response to prior in the reduced game


def _subsets(groups, q):
    for n in range(q+1):
        yield from map(frozenset, combinations(groups, n))


def _reward(prices, private, sound, deficient):
    return fsum(private[i] if i in sound else price
                for i, price in enumerate(prices) if i not in deficient)


def replay(prices, private, q, policy):
    """Independently propagate the normalized strategy for each possible placement."""
    groups = frozenset(range(len(prices)))
    target = len(groups)-q
    for (sound, deficient), law in policy.items():
        if (sound & deficient or not (sound | deficient) <= groups or
                len(sound) >= target or len(deficient) > q or
                law.keys() != groups-sound-deficient or
                not all(isfinite(p) and p >= 0 for p in law.values()) or
                abs(fsum(law.values())-1) > TOL):
            raise ValueError("invalid query distribution")

    savings = {}
    for placement in _subsets(groups, q):
        active = {ROOT: 1.}
        mass = value = 0.
        while active:
            following = defaultdict(float)
            for (sound, deficient), weight in active.items():
                if len(sound) == target:
                    mass += weight
                    value += weight*_reward(prices, private, sound, deficient)
                    continue
                for i, p in policy[sound, deficient].items():
                    if p:
                        child = ((sound, deficient | {i}) if i in placement else
                                 (sound | {i}, deficient))
                        following[child] += weight*p
            active = following
        if abs(mass-1) > TOL:
            raise RuntimeError(f"terminal mass {mass} for {placement}")
        savings[placement] = value
    return savings


def _best_response(prices, private, q, prior):
    """Optimize against a fixed prior. Values include the consistent prior mass."""
    groups = frozenset(range(len(prices)))

    @cache
    def value(sound, deficient):
        if len(sound) == len(groups)-q:
            mass = fsum(p for placement, p in prior.items()
                        if deficient <= placement and sound.isdisjoint(placement))
            return mass*_reward(prices, private, sound, deficient)
        return max(value(sound | {i}, deficient) +
                   (value(sound, deficient | {i}) if len(deficient) < q else 0.)
                   for i in groups-sound-deficient)

    return value(*ROOT)


def solve(prices, private, q):
    """Maximize worst-case group saving given B_i, ell_i and 1 <= q < m."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    prices, private = tuple(map(float, prices)), tuple(map(float, private))
    m = len(prices)
    if type(q) is not int or not 1 <= q < m:
        raise ValueError("expected an integer 1 <= q < number of groups")
    if len(private) != m or not all(isfinite(b) and b > 0 and 0 <= ell <= b
                                    for b, ell in zip(prices, private)):
        raise ValueError("expected finite B_i > 0 and 0 <= ell_i <= B_i for each group")

    # Column zero is the guaranteed saving in units of the largest price.
    # Eliminate y by storing the incoming x columns at each state.
    scale = max(prices)
    groups = frozenset(range(m))
    placements = {s: j for j, s in enumerate(_subsets(groups, q))}
    incoming = {ROOT: []}
    pending = [ROOT]
    actions = {}
    equations, bounds = [], []
    columns = 1
    for state in pending:
        sound, deficient = state
        unqueried = groups-sound-deficient
        if len(sound) == m-q:
            reward = _reward(prices, private, sound, deficient)/scale
            for extra in _subsets(unqueried, q-len(deficient)):
                row = placements[deficient | extra]
                bounds.extend((row, j, -reward) for j in incoming[state])
            continue
        row = len(actions)
        equations.extend((row, j, -1.) for j in incoming[state])
        actions[state] = {}
        for i in sorted(unqueried):
            actions[state][i] = columns
            equations.append((row, columns, 1.))
            children = [(sound | {i}, deficient)]
            if len(deficient) < q:
                children.append((sound, deficient | {i}))
            for child in children:
                if child not in incoming:
                    incoming[child] = []
                    pending.append(child)
                incoming[child].append(columns)
            columns += 1
    bounds.extend((row, 0, 1.) for row in placements.values())

    def matrix(entries, rows):
        r, c, values = zip(*entries)
        return coo_matrix((values, (r, c)), shape=(rows, columns)).tocsr()

    flow, payoff = matrix(equations, len(actions)), matrix(bounds, len(placements))
    initial = [1.] + [0.]*(len(actions)-1)
    result = linprog([-1.] + [0.]*(columns-1), A_ub=payoff, b_ub=[0.]*len(placements),
                     A_eq=flow, b_eq=initial, bounds=[(None, None)]+[(0, None)]*(columns-1),
                     method="highs",
                     options={"primal_feasibility_tolerance": 1e-9,
                              "dual_feasibility_tolerance": 1e-9})
    if not result.success or result.status != 0:
        raise RuntimeError(f"LP status {result.status}: {result.message}")
    x = result.x
    if (not all(map(isfinite, x)) or min(x) < -TOL or
            max(abs(flow @ x - initial)) > TOL or max(payoff @ x) > TOL):
        raise RuntimeError("LP feasibility check failed")

    policy = {}
    for state, choices in actions.items():
        weights = {i: max(0., float(x[j])) for i, j in choices.items()}
        total = fsum(weights.values())
        # Unreachable states can use any legal distribution.
        policy[state] = {i: w/total if total else 1/len(weights) for i, w in weights.items()}
    savings = replay(prices, private, q, policy)
    worst = min(savings.values())
    if abs(worst/scale-x[0]) > TOL:
        raise RuntimeError("replayed guarantee disagrees with LP objective")

    # HiGHS minimizes the negated objective. Its inequality marginals have
    # the opposite sign from the probabilities in the adversary's mixture.
    weights = -result.ineqlin.marginals
    if (not all(map(isfinite, weights)) or min(weights) < -TOL or
            abs(fsum(weights)-1) > TOL):
        raise RuntimeError("invalid LP adversary distribution")
    total = fsum(max(0., w) for w in weights)
    prior = {s: max(0., float(weights[j]))/total for s, j in placements.items()}
    upper = _best_response(prices, private, q, prior)
    if abs(upper-worst)/scale > TOL:
        raise RuntimeError("best response disagrees with policy guarantee")
    return Solution(worst, savings, policy, prior, upper)
