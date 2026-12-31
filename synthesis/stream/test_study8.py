from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch
import tempfile
import numpy as np
import study8 as s


class TestStudy(unittest.TestCase):
    def test_paired_collection(self):
        rng = np.random.default_rng(8)
        x = rng.integers(-7,8,(208,24)).astype(np.float32)
        y = rng.integers(3,size=len(x),dtype=np.int32)
        panel = x,y,x[:129],y[:129]
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
                patch.multiple(s,STEPS=20,DEV=range(3),TEST=range(5,7)):
            engine = s.Engine(folder)
            pilot = s.pilot(engine,panel)
            result = s.evaluate(engine,panel,pilot)
            self.assertEqual(len(result['rows']),6)
            for r in result['rows']:
                self.assertEqual(set(r['runs']),set(s.ARMS))
                for a in ('Full','Dual','Eager'):
                    self.assertEqual(r['runs'][a]['seen'],r['runs'][a]['checks']*129)

    def test_log(self):
        raw = np.random.default_rng(87).bytes(20973)
        with redirect_stdout(io.StringIO()) as stream:
            s.emit(raw)
        self.assertEqual(raw,s.restore(stream.getvalue()))
        with self.assertRaises(ValueError):
            s.restore(stream.getvalue().replace('STREAM8_SHA ','STREAM8_SHA a'))
