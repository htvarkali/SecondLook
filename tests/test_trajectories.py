import unittest
import numpy as np
from trajectories import CFG, initial, diagnostics, train, NEVER


class SimulationTests(unittest.TestCase):
    def test_next_iterate(self):
        for i in range(5):
            net, _, p = initial(i, 0)
            p = p[:24]
            hit, end = train(net, p, 1)
            self.assertTrue((hit == NEVER).all())
            np.testing.assert_allclose(end, p-net.grad(p), atol=2e-14)

    def test_first_hit_inclusive(self):
        net, _, w = initial(0, 0)
        w = w[:10]
        h, end = train(net, w, 5000)
        expected = np.full(len(w), NEVER)
        slow = w.copy()
        for t in range(5001):
            expected[(expected==NEVER) & (net.loss(slow)<.01)] = t
            if t<5000:
                slow -= net.grad(slow)
        np.testing.assert_array_equal(h, expected)
        s = np.where(h<NEVER)[0][0]
        self.assertEqual(train(net, w[[s]], int(h[s])-1)[0][0], NEVER)
        self.assertEqual(train(net, w[[s]], int(h[s]))[0][0], h[s])
        self.assertEqual(train(net, end[[s]], 0)[0][0], 0)

    def test_features_and_split(self):
        net, _, w = initial(0, 0)
        self.assertEqual(w.shape, (2000,9))
        self.assertEqual(CFG['warning_step'],100)
        self.assertEqual(CFG['learning_rate'],1.)
        self.assertEqual(CFG['success_below'],.01)
        self.assertEqual(len({row.tobytes() for split in range(3)
            for row in initial(0, split)[2]}),4500)
        f=diagnostics(net,w[:3])
        for key in ['History','Late']:
            self.assertEqual(f[key].shape,(3,22))
        np.testing.assert_equal(f['Curvature'][:,:2],f['Matched'])
        np.testing.assert_equal(f['History'][:,-2:],f['Matched'])
        np.testing.assert_equal(f['Width'][:,-1],f['Curvature'][:,3])
        np.testing.assert_equal(f['Late'][:,2:4],f['Matched'])
        a=w[:3].copy()
        for _ in range(100):
            a -= net.grad(a)
        np.testing.assert_allclose(a, f['Weights'])
