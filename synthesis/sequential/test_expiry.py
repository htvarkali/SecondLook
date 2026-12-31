"""Small exact games for EXPIRY.md. These tests never open an image archive."""
from fractions import Fraction
from itertools import combinations, product
import math
import unittest


def correct(row, truth, k=1):
    return truth in sorted(range(len(row)), key=lambda j: (-row[j], j))[:k]


def expiries(table, labels, steps, k):
    first = [next((a for a, cols in enumerate(steps, 1) if j in cols), len(steps)+1)
             for j in range(len(table[0]))]
    ans = []
    for row, y in zip(table, labels, strict=True):
        remain = sorted((first[j] for j in range(len(row))
                         if (row[j], -j) > (row[y], -y)), reverse=True)
        ans.append(0 if len(remain) < k else min(first[y], remain[k-1]))
    return ans


def simple_game(events, outcomes, initial, threshold):
    """One update per step, one row per dynamic class, static rival in every row."""
    status = list(initial)
    h = len(events)
    deadlines = []
    for t in range(h+1):
        if sum(status) >= threshold:
            return deadlines, t
        dates = [t if hit else next((i+1 for i in range(t, h) if events[i] == j), h+1)
                 for j, hit in enumerate(status)]
        deadlines.append(sorted(dates)[threshold-1])
        if t < h:
            status[events[t]] = outcomes[t]
    return deadlines, None


def greedy(q, hit, horizon, force=False):
    cuts = [0]
    while cuts[-1] not in (hit, horizon):
        end = q[cuts[-1]]
        if end > horizon and not force:
            break
        cuts.append(min(end, horizon))
    return cuts


def partitions(q, hit, horizon, force):
    """Enumerate every subset of checkpoints and filter by certificate legality."""
    end = hit if hit is not None else horizon
    for count in range(end+1):
        for subset in combinations(range(1, end+1), count):
            cuts = [0, *subset]
            if (force or hit is not None) and cuts[-1] != end:
                continue
            if cuts[-1] < end and q[cuts[-1]] <= horizon:
                continue
            if all(b <= q[a] for a, b in zip(cuts, cuts[1:])):
                yield cuts


def bill(events, cuts, price):
    return sum(price(set(events[a:b])) for a, b in zip(cuts, cuts[1:]))


def cycle(m, r, succeed=True):
    block = list(range(1, m+1))
    events = [0, *block, *block, 0]*r
    outcomes = [0]*len(events)
    if succeed:
        outcomes[-m-1:] = [1]*(m+1)
    return events, outcomes


class ExpiryChecks(unittest.TestCase):
    def test_arbitrary_entries_ties_and_top_k(self):
        labels = (0, 2)
        for bits in product(range(2), repeat=6):
            table = [bits[:3], bits[3:]]
            for order in product(range(3), repeat=2):
                steps = [{j} for j in order]
                for k in (1, 2):
                    times = expiries(table, labels, steps, k)
                    for s in (0, 1, 2):
                        touched = sorted(set(order[:s]))
                        possible = set()
                        for replacements in product((-1, 2), repeat=2*len(touched)):
                            tmp = [list(r) for r in table]
                            for (i, j), value in zip(product(range(2), touched), replacements):
                                tmp[i][j] = value
                            possible.add(tuple(correct(row, y, k) for row, y in zip(tmp, labels)))
                        maximal = tuple(e <= s for e in times)
                        self.assertIn(maximal, possible)
                        self.assertTrue(all(sum(row) <= sum(maximal) for row in possible))
                        self.assertTrue(all(all(b <= a for a, b in zip(maximal, row))
                                            for row in possible))

    def test_simultaneous_and_delayed_updates(self):
        table = [[1, 1, 0], [1, 0, 0]]
        labels = (2, 0)
        self.assertEqual(expiries(table, labels, [{1}, set(), {0}], 1), [3, 0])
        self.assertEqual(expiries(table, labels, [{1}, set(), {0}], 2), [1, 0])
        self.assertEqual(expiries(table, labels, [{0, 1}], 1), [1, 0])
        self.assertEqual(expiries(table, labels, [{2}], 1), [1, 0])
        self.assertEqual(expiries(table, labels, [{1}], 1), [2, 0])

    def test_exhaustive_partitions(self):
        prices = (lambda s: len(s), lambda s: 2+sum(1+j*j for j in s),
                  lambda s: 1+max(s, default=0), lambda s: math.sqrt(len(s)))
        initial = [0]*3
        h = 4
        checked = 0
        for events, path, threshold in product(product(range(3), repeat=h),
                                               product(range(2), repeat=h), (1, 2, 3)):
            q, hit = simple_game(events, path, initial, threshold)
            self.assertEqual(q, sorted(q))
            for force in (True, False):
                choices = list(partitions(q, hit, h, force))
                cuts = greedy(q, hit, h, force)
                self.assertIn(cuts, choices)
                self.assertEqual(len(cuts), min(map(len, choices)))
                for price in prices:
                    opt = min(bill(events, x, price) for x in choices)
                    overhead = price(set(range(3))) if hit is None and not force else 0
                    self.assertLessEqual(bill(events, cuts, price), 2*opt+overhead+1e-12)
                checked += 1
        self.assertEqual(checked, 7776)

    def test_truncating_to_the_top_rivals(self):
        for b in (1, 2, 7):
            for rounds in (1, 9, 50):
                events = list(range(1, b+1))*rounds+[0]
                # Truth zero. The omitted rival b+1 beats it throughout.
                row = [0, *range(b+1, 0, -1)]
                cuts = [0]
                while cuts[-1] < len(events):
                    suffix = [{j} for j in events[cuts[-1]:]]
                    step = expiries([row[:-1]], [0], suffix, 1)[0]
                    cuts.append(cuts[-1]+step)
                self.assertEqual(bill(events, cuts, len), b*rounds+1)
                full = expiries([row], [0], [{j} for j in events], 1)[0]
                self.assertEqual(full, len(events))
                self.assertEqual(bill(events, [0, full], len), b+1)

    def test_extremal_paths_and_terminal_cost(self):
        for m in (1, 2, 10, 100):
            for success in (True, False):
                r = 3
                events, status = cycle(m, r, success)
                q, hit = simple_game(events, status, [0]*(m+1), m+1)
                g = greedy(q, hit, len(events))
                p = [0]
                for _ in range(r):
                    p.extend([p[-1]+1, p[-1]+2*m+2])
                self.assertTrue(all(b <= q[a] for a, b in zip(p, p[1:])))
                self.assertEqual(bill(events, g, len), 2*r*(m+1))
                self.assertEqual(bill(events, p, len), r*(m+2))
            events = list(range(m+1))
            q, hit = simple_game(events, [0]*(m+1), [0]*(m+1), m+1)
            self.assertEqual(greedy(q, hit, m+1), [0, m+1])
            self.assertEqual(q[1], m+2)
            self.assertEqual(bill(events, [0, 1], len), 1)

    def test_first_purchase_conflict(self):
        for m in range(1, 6):
            events, late = cycle(m, 1)
            beta = m/math.sqrt(2)

            def price(columns):
                return beta + len(columns)

            for is_early, path in enumerate((late, [1]*len(events))):
                q, hit = simple_game(events, path, [0]*(m+1), m+1)
                choices = list(partitions(q, hit, len(events), False))
                bad = [x for x in choices if (x[1] < m+1) == bool(is_early)]
                lower = (2*beta+m+1 if is_early else 2*beta+2*m+2)
                upper = (beta+m+1 if is_early else 2*beta+m+2)
                self.assertAlmostEqual(min(bill(events, x, price) for x in bad), lower)
                self.assertLessEqual(min(bill(events, x, price) for x in choices), upper+1e-12)

    def test_single_column_bid_reduction(self):
        for n in range(2, 7):
            # Giving the dummy classes permanently correct rows makes the
            # simple_game representation equivalent to omitting those rows.
            events, first = [], [0]
            for j in range(1, n+1):
                events.extend(range(n, n+n*min(j+1, n)))
                events.append(j-1)
                first.append(len(events))
            events.extend(range(n, n+n*n))
            events.extend(range(n))
            initial = [0]*n + [1]*(n*n)
            reference = [1]*len(events)
            _, hit = simple_game(events, reference, initial, len(initial))
            self.assertEqual(hit, first[n])
            cases = []
            for k in range(1, n+1):
                outcomes = reference.copy()
                outcomes[first[k]-1] = 0
                q, end = simple_game(events, outcomes, initial, len(initial))
                self.assertEqual(end, first[n]+n*n+k)
                self.assertEqual(q[0], first[n])
                self.assertEqual(q[first[k]], end)
                comparator = bill(events, [0, first[k], end], len)
                self.assertLessEqual(comparator, n*(n+k+3))
                cases.append((k, q, end))

            # Exercise early, middle and late cuts inside dummy blocks,
            # including snapshots that the extraction rule discards.
            slots = [(None, a, (a+b)//2, b-1) for a, b in zip(first[1:], first[2:])]
            for probes in product(*slots):
                cuts = [0] + [t for t in probes if t is not None] + [hit]
                bids, selected = [0], [0]
                for t in cuts[1:]:
                    j = sum(s <= t for s in first[1:])
                    if j > bids[-1]:
                        bids.append(min(j+1, n))
                        self.assertGreaterEqual(bill(events, [selected[-1], t], len), n*bids[-1])
                        selected.append(t)
                self.assertEqual(bids[-1], n)
                for k, q, end in cases:
                    # Before this observation the histories coincide. After
                    # seeing the failure, jump straight to its next update.
                    observed = next(i for i, t in enumerate(cuts) if t >= first[k])
                    last = next(i for i, b in enumerate(bids) if b >= k)
                    self.assertLessEqual(selected[last], cuts[observed])
                    self.assertEqual(q[cuts[observed]], end)
                    cost = bill(events, cuts[:observed+1]+[end], len)
                    due = sum(b for prev, b in zip(bids, bids[1:]) if prev < k)
                    self.assertGreaterEqual(cost, n*n+n*due)

    def test_bid_bounds_for_all_small_sequences(self):
        # Use integer bids in units of 1/n. Include sequences the calendar
        # might never produce to check the algebra separately.
        for n in range(2, 13):
            for mask in range(1 << (n-1)):
                bids = [j for j in range(1, n) if mask & (1 << (j-1))] + [n]
                costs = [n + sum(bids[:i+1]) for i, bid in enumerate(bids)
                         for _ in range(bid-(bids[i-1] if i else 0))]
                self.assertEqual(len(costs), n)
                self.assertGreaterEqual(sum(costs), 2*n*n)
                ratio = max(Fraction(cost, n+k+3) for k, cost in enumerate(costs, 1))
                ratio = max(1, ratio)
                self.assertGreaterEqual(ratio*(ratio-1)+4*ratio**2/n, 1)


if __name__ == '__main__':
    unittest.main()
