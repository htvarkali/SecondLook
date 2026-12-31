import json
import unittest

import shift9 as study
import shift_report9
import replay9
import study8 as s


class Schedule(unittest.TestCase):
    def test_locked_intervention(self):
        plan = study.plan()
        self.assertEqual(plan, json.loads(study.LOCK.read_bytes()))
        for task, cells in plan['cells'].items():
            for name, arms in cells.items():
                stride = s.CELLS[name][1]
                delay, start, full = arms['Delay']
                cfg, other, flag = arms['Shift']
                self.assertEqual((delay[:2], start, full), (cfg[:2], other, flag))
                if (task, name) == ('gas', 'iid4'):
                    self.assertEqual(delay, cfg)
                else:
                    self.assertEqual(delay[-1], 16)
                    self.assertIn(cfg[-1], range(start, start+stride))
                    self.assertEqual(cfg[-1] % stride, 0)

    def test_evidence(self):
        raw = json.loads((s.HERE/'shift9.json').read_bytes())
        lock = study.plan()
        self.assertEqual(shift_report9.report(raw, lock),
                         (s.HERE/'SHIFT_RESULTS9.md').read_text())
        raw['usps']['rows'][0]['runs']['Shift']['hit'] = 999
        with self.assertRaises(RuntimeError):
            study.validate(raw, lock)

    def test_replay_report(self):
        records = json.loads((s.HERE/'replay9.json').read_bytes())
        self.assertEqual(replay9.report(records), (s.HERE/'REPLAY9.md').read_text())


if __name__ == '__main__':
    unittest.main()
