"""Reconstruction checks for the paired and uninterrupted measurements."""
import unittest
import numpy as np
import campaign_report as report
import study7 as s


class Costs(unittest.TestCase):
    def test_direct_and_paired(self):
        for corpus in s.SETS:
            meta,runs,direct=report.load(corpus)
            self.assertEqual(len(runs),600)
            self.assertEqual(set(direct),{'Segment','Rank'})
            self.assertGreater(meta['charged_ns'],0)
            for row in runs:
                exact=[v['hit'] for k,v in row['runs'].items() if k!='LateBlock']
                self.assertEqual(len(set(exact)),1)
                self.assertTrue(np.all(np.asarray(row['truth'])>=0))

    def test_report(self):
        self.assertEqual((s.HERE/'COSTS.md').read_text(),'\n'.join(report.report())+'\n')
