import unittest

from analyze import subset
from run_transfer import SPARSE, STEPS, TARGET


class TestSchedules(unittest.TestCase):
    def test_transient_and_failed(self):
        def row(hits):
            return {
                "checks": [
                    dict(
                        step=i,
                        count=TARGET if i in hits else 0,
                        update_ns=3,
                        paths=[dict(mode="direct", ns=2)],
                    )
                    for i in STEPS
                ]
            }

        rows = [row({300, 800}), row(set()), row({500})]
        ends, costs, u, f = subset(rows, STEPS)
        self.assertEqual([x["step"] for x in ends], [300, 1200, 500])
        self.assertEqual((len(costs), u, f), (14, 42, 28))
        ends, costs, u, f = subset(rows, SPARSE)
        self.assertEqual([x["step"] for x in ends], [800, 1200, 1200])
        self.assertEqual((len(costs), u, f), (13, 78, 26))
