"""Synthetic holdout, stream and BPR checks. No GroupLens files are needed."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from data_rank import _split, load, triples


def fixture():
    rows = []
    for u in (11, 22, 35, 47, 51, 60):
        # 10 positives. Items 3 and 8 tie for latest rating. Item 11 is low.
        for i in range(1, 12):
            star = 2 if i == 11 else 4 + (i % 2)
            stamp = 80 if i in (3, 8) else i
            rows.append((u, 17*i, star, stamp))
    # Under threshold: retain all nine but never issue a query for this user.
    rows.extend((70, 17*i, 5, i) for i in range(1, 10))
    # Low-only user, low-only item. Both IDs are represented in the input.
    rows.append((99, 204, 3, 99))
    return np.array(rows[::-1], dtype=np.int32)


class RankData(unittest.TestCase):
    def test_split(self):
        rows = fixture()
        dev, test = (_split(rows, phase) for phase in (True, False))
        self.assertEqual((dev["n_users"], dev["n_items"]), (8, 12))
        self.assertEqual(dev["meta"], test["meta"])
        json.dumps(dev["meta"])
        np.testing.assert_array_equal(dev["pairs"], test["pairs"])
        np.testing.assert_array_equal(dev["seen"], test["seen"])
        self.assertEqual((len(dev["queries"]), len(test["queries"])), (2, 4))
        all_queries = np.concatenate((dev["queries"], test["queries"]))
        self.assertEqual(sorted(all_queries[:, 0]), list(range(6)))
        self.assertTrue((all_queries[:, 1] == 7).all())
        self.assertEqual(dev["seen"].dtype, np.uint8)
        self.assertFalse(dev["seen"][all_queries[:, 0], all_queries[:, 1]].any())
        self.assertEqual(int(dev["seen"][6].sum()), 9)
        self.assertEqual(dev["pairs"].shape, (63, 2))
        self.assertFalse(dev["seen"][:, 10:].any())
        for arr in (dev["pairs"], dev["queries"], test["queries"]):
            self.assertEqual(arr.dtype, np.int32)
            self.assertTrue(arr.flags.c_contiguous)
        np.testing.assert_array_equal(_split(rows[::-1], True)["pairs"], dev["pairs"])

    def test_passes_horizon_and_negative_support(self):
        data = _split(fixture(), True)
        n = len(data["pairs"])
        a = triples(data, 18, 3*n+5)
        self.assertEqual(a.dtype, np.int32)
        self.assertTrue(a.flags.c_contiguous)
        for epoch in range(3):
            segment = a[epoch*n:(epoch+1)*n, :2]
            self.assertEqual(sorted(map(tuple, segment)), sorted(map(tuple, data["pairs"])))
        self.assertFalse(data["seen"][a[:, 0], a[:, 2]].any())
        for count in (0, 1, n, n+1, 2*n+5):
            np.testing.assert_array_equal(a[:count], triples(data, 18, count))
        np.testing.assert_array_equal(a, triples(_split(fixture(), False), 18, len(a)))
        # If only the query item is unseen, it must remain a possible negative.
        data = dict(pairs=np.array([[0, 0]], dtype=np.int32),
                    queries=np.array([[0, 999]], dtype=np.int32),
                    seen=np.ones((1, 1000), dtype=np.uint8))
        data["seen"][0, 999] = 0
        self.assertTrue((triples(data, 12, 50)[:, 2] == 999).all())
        data["seen"][0, 999] = 1
        with self.assertRaises(ValueError):
            triples(data, 12, 1)

    def test_bad_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"not_data.zip"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "digest"):
                load(path, False)

    def test_bpr_kernel(self):
        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("C++17 compiler unavailable")
        source = r"""
#include "train_rank.hpp"
#include <cassert>
#include <algorithm>
int main() {
    sl::BPR net(2, 3, 17, .05f), ref(2, 3, 17, .05f), other(2, 3, 19, .05f);
    assert(net.user == ref.user && net.item == ref.item && net.user != other.user);
    const std::int32_t samples[] = {0, 1, 2, 1, 0, 2, 0, 2, 1};
    net.train(samples, 3);
    for (int i=0;i<3;++i) ref.train(samples+3*i,1);
    assert(net.user == ref.user && net.item == ref.item);
    net.train(nullptr, 0);
    const float lr = .05f;
    const auto old_user = ref.user, old_item = ref.item;
    double gap = 0;
    for (int k=0;k<32;++k)
        gap += double(old_user[k]) * (double(old_item[32+k])-old_item[64+k]);
    double g = 1.0 / (1.0+std::exp(gap));
    ref.train(samples, 1);
    for (int k=0;k<32;++k) {
        double u = old_user[k], p = old_item[32+k], q = old_item[64+k];
        assert(std::fabs(ref.user[k] - (u+lr*(g*(p-q)-.001*u))) < 3e-8);
        assert(std::fabs(ref.item[32+k] - (p+lr*(g*u-.001*p))) < 3e-8);
        assert(std::fabs(ref.item[64+k] - (q+lr*(-g*u-.001*q))) < 3e-8);
        assert(ref.user[32+k] == old_user[32+k] && ref.item[k] == old_item[k]);
    }
    const std::int32_t bad[] = {0, 2, 2};
    try { ref.train(bad, 1); return 1; } catch(const std::out_of_range&) {}
}
"""
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder)/"bpr_check"
            subprocess.run([compiler, "-x", "c++", "-std=c++17", "-O3", "-ffp-contract=off",
                            "-I", str(Path(__file__).resolve().parent), "-o", str(binary), "-"],
                           input=source, text=True, check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
