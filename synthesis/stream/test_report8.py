import copy
import unittest
import numpy as np
import report8 as report
import study8 as study


class Analysis(unittest.TestCase):
    def test_minimum_reselected(self):
        # In these two pairs the fast control switches. Treating the first control
        # as fixed in both resamples would miss the negative lower endpoint.
        times = np.array([[8,42,43,44,45,7,1],[50,10,41,43,45,14,1]])
        draws = np.eye(2,dtype=int)*2
        data = report.compare(times,draws)
        self.assertEqual(data['best'],'Cut')
        self.assertAlmostEqual(data['save'],1-21/52)
        self.assertAlmostEqual(data['low'],np.quantile([1-7/8,1-14/10],.05/12))
        self.assertEqual(data['paired'],1)

    def test_and_recompute(self):
        dev,hosts = report.load()
        self.assertEqual(report.tables(dev,hosts),(study.HERE/'TABLES.md').read_text())
        self.assertEqual(sum(report.tuning(dev).values()),33715999520)

    def test_attempts_and_first_crossings(self):
        _,hosts = report.load()
        for machine in hosts.values():
            rows = [r for name in study.DATASETS for r in machine[name]['rows']]
            self.assertEqual(len(rows),144)
            self.assertEqual(sum(r['runs']['Full']['hit']>0 for r in rows),117)
            pairs = [(r['runs']['Full']['hit'],r['runs']['Delay']['hit']) for r in rows]
            self.assertEqual([(a,b) for a,b in pairs if a!=b],[(76,140)])

    def test_reject_bad_hits_and_locks(self):
        dev,hosts = report.load()
        altered = copy.deepcopy(dev)
        altered['har']['cells']['iid1']['policies']['Window'][1] += 1
        with self.assertRaises(AssertionError):
            report.freeze(altered)
        wrong = hosts['linux']
        wrong['har']['rows'][0]['runs']['Full']['hit'] += 1
        with self.assertRaises(AssertionError):
            report.audit(wrong,dev)

if __name__=='__main__':
    unittest.main()
