"""Exact one-probe decisions for the laminar quota game in HIERARCHY.md.

>>> state = plan([1]*6, 3, [(range(2), 1), (range(4), 2)])
>>> state.value, state.probabilities[0]
(Fraction(5, 1), Fraction(90, 323))
>>> after_miss = state.observe(0, hit=False)
>>> dict(after_miss.probabilities)  # The second item must now be inspected.
{1: Fraction(1, 1)}
"""
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Mapping


ONE = Fraction(1)
ZERO = Fraction(0)


@dataclass(frozen=True)
class Decision:
    """An exact remaining minimax bill and next-probe law on original indices.

    Draw one index from probabilities, inspect it and call observe. An empty
    law means the target is met. Unnecessary locations are skipped internally.
    """

    target: int
    value: Fraction
    probabilities: Mapping[int, Fraction]
    _prices: Mapping[int, Fraction] = field(repr=False)
    _caps: Mapping[frozenset[int], int] = field(repr=False)

    def observe(self, index: int, hit: bool) -> "Decision":
        """Return a new decision without mutating this state or charging sunk cost."""
        if type(index) is not int or index not in self.probabilities:
            raise ValueError("choose a location in the current probe law")
        if type(hit) is not bool:
            raise TypeError("hit must be a boolean")
        prices = {i: c for i, c in self._prices.items() if i != index}
        caps = _remove(self._caps, {index}, miss=not hit)
        return _solve(prices, self.target-int(hit), caps)


def plan(prices, target: int, quotas=()) -> Decision:
    """Start an exact search. Prices are positive integers or Fractions.

    Each quota is (iterable of distinct zero-based indices, minimum hit count).
    Groups must be nested or disjoint. At least one placement of exactly target
    hits must be feasible. Repeated constraints use the tightest bound.
    """
    costs = {}
    for i, price in enumerate(prices):
        if type(price) not in (int, Fraction) or price <= 0:
            raise ValueError("prices must be positive integers or Fractions")
        costs[i] = Fraction(price)
    if type(target) is not int or not 0 <= target <= len(costs):
        raise ValueError("invalid hit target")
    caps = {frozenset(costs): len(costs)-target}
    for indices, minimum in quotas:
        labels = tuple(indices)
        if any(type(i) is not int or i not in costs for i in labels):
            raise ValueError("group includes an unknown location")
        group = frozenset(labels)
        if len(group) != len(labels):
            raise ValueError("duplicate location within a group")
        if type(minimum) is not int or not 0 <= minimum <= len(group):
            raise ValueError("invalid minimum hit count")
        if group:
            caps[group] = min(caps.get(group, len(group)), len(group)-minimum)
    return _solve(costs, target, caps)


def _remove(caps, removed, *, miss):
    """Deletion for a hit or skip, contraction for a single observed miss."""
    result = {}
    for group, cap in caps.items():
        if miss and group & removed:
            cap -= 1
            if cap < 0:
                raise ValueError("observed miss contradicts a promised hit quota")
        rest = group - removed
        if rest:
            result[rest] = min(result.get(rest, len(rest)), cap)
    return result


def _terms(left, right, size):
    for a in range(min(len(left), size)):
        for b in range(min(len(right), size-a)):
            yield a, b


def _tree(prices, caps):
    """Build truncated polynomials in postorder and record each binary merge."""
    owner = {i: j for j, i in enumerate(prices)}
    width = [1]*len(prices)
    nodes = [[ONE, ONE/c] if caps.get(frozenset([i]), 1) else [ONE]
             for i, c in prices.items()]
    merges = []
    for group in sorted(caps, key=len):
        if len(group) <= 1:
            continue
        children = list(dict.fromkeys(owner[i] for i in group))
        if sum(width[j] for j in children) != len(group):
            raise ValueError("groups must be nested or disjoint")
        parent = children[0]
        for child in children[1:]:
            left, right = nodes[parent], nodes[child]
            size = min(len(left)+len(right)-1, caps[group]+1)
            rows = [ZERO]*size
            for a, b in _terms(left, right, size):
                rows[a+b] += left[a]*right[b]
            merges.append((parent, child))
            width.append(width[parent]+width[child])
            parent = len(nodes)
            nodes.append(rows)
        for i in group:
            owner[i] = parent
    return nodes, merges


def _marginals(prices, nodes, merges, level):
    """Reverse one normalized root coefficient through the convolution tree."""
    grad = [[ZERO]*len(row) for row in nodes]
    grad[-1][level] = ONE / nodes[-1][level]
    for j in reversed(range(len(merges))):
        left, right = merges[j]
        adj = grad[len(prices)+j]
        for a, b in _terms(nodes[left], nodes[right], len(adj)):
            grad[left][a] += adj[a+b]*nodes[right][b]
            grad[right][b] += adj[a+b]*nodes[left][a]
    return {i: grad[j][1]/c if len(grad[j]) > 1 else ZERO
            for j, (i, c) in enumerate(prices.items())}

def _solve(prices, target, caps):
    def decision(value, law):
        return Decision(target, value, MappingProxyType(law),
                        MappingProxyType(prices), MappingProxyType(caps))

    if not prices:
        return decision(ZERO, {})
    nodes, merges = _tree(prices, caps)
    root = nodes[-1]
    r = len(prices)-target
    if len(root) != r+1:
        raise ValueError("no feasible placement has exactly the requested hit count")
    if target == 0:
        return decision(ZERO, {})
    if r == 0:
        return decision(sum(prices.values()), {next(iter(prices)): ONE})

    value = sum(prices.values()) - root[r-1]/root[r]
    p = _marginals(prices, nodes, merges, r)
    for i in prices:
        if p[i] == 0:
            return decision(value, {i: ONE})
    skipped = {i for i in prices if p[i] == 1}
    if skipped:
        # Every largest feasible miss set contains these locations. Deleting
        # all of them reduces rank by exactly their count, preserving target.
        kept = {i: c for i, c in prices.items() if i not in skipped}
        return _solve(kept, target, _remove(caps, skipped, miss=False))

    s = _marginals(prices, nodes, merges, r-1)
    weights = {}
    for i in prices:
        if p[i] == s[i]:
            return decision(value, {i: ONE})
        # The common saving ratio cancels from the inverse-gap law.
        weights[i] = p[i]*(1-p[i]) / (p[i]-s[i])
    total = sum(weights.values())
    return decision(value, {i: w/total for i, w in weights.items()})
