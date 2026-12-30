"""Check the randomized fallback proof on finite atomic first-hit laws."""
import itertools
import unittest


def ratio(t, a, b, h, w, law):
    """An atom is (mass, hit, warning). Masses need not be normalized."""
    ka = kb = sa = sb = 0
    gamma = max((t+h)/(t+1), (b+h)/a)
    for mass, hit, warns in law:
        limit = t if warns and hit > t else b
        cost = min(hit, limit) + h*(hit > t)
        slack = gamma*min(hit, a) + int(0 < hit <= limit) - cost
        if slack < -1e-12:
            raise AssertionError('pointwise bound violated')
        ka += mass*min(hit, a)
        kb += mass*cost
        sa += mass*(hit <= a)
        sb += mass*(hit <= limit)
    if not sa or not ka:
        return None
    return (ka + w*kb)/(sa + w*sb)/(ka/sa), 1+w*gamma


class TestFallback(unittest.TestCase):
    def test_atomic_laws(self):
        atoms = [(1, hit, warn) for hit in range(10) for warn in (False, True)]
        for t, a, b, h in itertools.product([1, 2], [3, 7], [3, 8], [1, 2, 8]):
            for law in itertools.combinations_with_replacement(atoms, 2):
                result = ratio(t, a, b, h, 1.25, law)
                if result:
                    self.assertLessEqual(result[0], result[1]+1e-12)

    def test_sharp_terms(self):
        value, upper = ratio(2, 9, 3, 5, .5, [(1, 3, True)])
        self.assertAlmostEqual(value, upper)
        value, upper = ratio(2, 3, 9, 5, .5, [(1, 3, True), (10**10, 100, False)])
        self.assertAlmostEqual(value, upper)
