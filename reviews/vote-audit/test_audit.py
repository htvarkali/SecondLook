"""Check the formulas by enumerating every possible first pair in small banks."""
import itertools
import unittest
from statistics import mean, pvariance
from audit import read_data, corrected_score, replay, summarize


class AuditTests(unittest.TestCase):
    def test_all_three_label_banks(self):
        for n in range(2, 12):
            for a in range(n+1):
                for b in range(n+1-a):
                    counts = [a, b, n-a-b]
                    labels = [x for x in range(3) for _ in range(counts[x])]
                    sizes = [i*i + 1 for i in range(n)]
                    costs = [sum(s for s, t in zip(sizes, labels) if t == x) for x in range(3)]
                    winners = [x for x in range(3) if counts[x] == max(counts)]
                    target = (0 in winners)/len(winners)
                    exact = replay(counts, costs, 0)
                    scores, skipped, naive = [], [], []
                    for i, j in itertools.permutations(range(n), 2):
                        if labels[i] == labels[j]:
                            scores.append(int(labels[i] == 0))
                            naive.append(int(labels[i] == 0))
                            skipped.append(sum(sizes)-sizes[i]-sizes[j])
                        else:
                            scores.append(corrected_score(counts, 0))
                            naive.append(target)
                            skipped.append(0)
                    self.assertAlmostEqual(mean(scores), target)
                    self.assertAlmostEqual(pvariance(scores), exact.corrected_variance)
                    self.assertAlmostEqual(pvariance(naive), exact.shortcut_variance)
                    self.assertAlmostEqual(mean(skipped), exact.saved_tokens)
                    self.assertGreaterEqual(min(scores), -0.5)
                    self.assertLessEqual(max(scores), 1.5)

    def test_pilot(self):
        data = read_data()
        for setting, target in [('low', 42.66666666667), ('medium', 49.41666666667)]:
            stats = summarize(data[setting])
            self.assertEqual(stats['questions'], 600)
            self.assertAlmostEqual(stats['target_percent'], target)


if __name__ == '__main__':
    unittest.main()
