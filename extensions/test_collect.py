"""Synthetic fixtures for resume, isolation, worker and provenance checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import collect as c

TRAIN_ATTEMPT = c.tr.attempt


def fake_data(name, root, *, validation_limit):
    total = {"digits": 360, "fashion": 2000}[name]
    n = total if validation_limit is None else validation_limit
    x = np.zeros((16, 1, 8, 8), dtype=np.float32)
    y = np.arange(16, dtype=np.int64) % 10
    u = np.zeros((n, 1, 8, 8), dtype=np.float32)
    v = np.zeros(n, dtype=np.int64)
    u[320:] = 1
    v[320:] = 9
    return x, y, u, v


def fake_attempt(cell, seed, data, target, scale, method, secondary):
    if torch.get_num_threads() != 1 or not torch.are_deterministic_algorithms_enabled():
        raise AssertionError("Expected deterministic single-thread work")
    x, y, u, v = data
    if len(u) != 320 or u.sum().item() or v.sum().item() or x.sum().item():
        raise AssertionError("Secondary examples entered the attempt")
    if secondary is not None:
        a, b = secondary
        expected = 40 if cell.startswith("digits") else 1680
        if len(a) != expected or not (a == 1).all() or not (b == 9).all():
            raise AssertionError("Incorrect secondary panel")
    hit = [0, 10, 15, 80, None][seed % 5]
    stop = 80 if hit is None else hit
    path = [0.0] * (1 + stop//5)
    if hit is not None:
        path[-1] = 1.0
    return dict(cell=cell, seed=seed, method=method, target=target, device="cpu",
                scale=scale, parameters=200, stop=stop, hit=hit, warning=False,
                peak=max(path), accuracy=path, cheap=[0.0]*24 if stop > 10 else [],
                extra=[0.5]*4 if stop > 10 else [], control=[0.2]*4 if stop > 10 else [],
                secondary=0.5 if secondary is not None and hit is not None else None,
                seconds=0.1, raw_images=x)


def fake_worker(job):
    # Spawn imports a clean module, so install the synthetic backend inside each child.
    with patch.object(c.datasets_local, "load_data", fake_data), patch.object(c.tr, "attempt", fake_attempt):
        return c._run(job)


class CollectionTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        here = self.root / "extensions"
        for source in c.SOURCES:
            path = here / source
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text("synthetic input")
        (here / "pilot/targets.json").write_text(json.dumps(dict.fromkeys(c.tr.CELLS, 0.75)))
        self.output = self.root / ".study" / "scratch"
        self.sizes = {"development": {"fit": 17, "tune": 2}, "evaluation": {"test": 5, "shift": 3}}
        self.install(patch.object(c, "HERE", here))
        self.install(patch.object(c, "SIZES", self.sizes))
        self.loader = self.install(patch.object(c.datasets_local, "load_data", side_effect=fake_data))
        self.attempts = self.install(patch.object(c.tr, "attempt", side_effect=fake_attempt))

    def install(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def collect(self, phase="development", wave=0, workers=1):
        return c.collect(phase, self.output, self.root / "data", wave=wave, workers=workers)

    def test_ordered_split_coverage_and_no_secondary_in_development(self):
        dev = self.collect()
        self.assertTrue(all(k.kwargs["validation_limit"] == 320 for k in self.loader.call_args_list))
        self.assertTrue(all(k.kwargs["secondary"] is None for k in self.attempts.call_args_list))
        self.assertFalse((self.output / "evaluation-w00").exists())
        self.loader.reset_mock()
        evaluation = self.collect("evaluation")
        self.assertTrue(all(k.kwargs["validation_limit"] is None for k in self.loader.call_args_list))
        seeds = set()
        for phase, cohort in [("development", dev), ("evaluation", evaluation)]:
            self.assertEqual(set(cohort), {(cell, k) for cell in c.tr.CELLS for k in self.sizes[phase]})
            for (cell, split), rows in cohort.items():
                self.assertEqual(len(rows), self.sizes[phase][split])
                for index, row in enumerate(rows):
                    self.assertNotIn("seconds", row)
                    self.assertNotIn("raw_images", row)
                    self.assertEqual(row["scale"], 0.5 if split == "shift" else 1.)
                    self.assertEqual((row["index"], row["split"]), (index, split))
                    self.assertEqual(row["seed"], c.tr.seed_of(cell, split, index))
                    self.assertNotIn(row["seed"], seeds)
                    seeds.add(row["seed"])
                    observed = phase == "evaluation" and row["hit"] is not None
                    self.assertEqual(row["secondary"], 0.5 if observed else None)

    def test_resume_only_incomplete_shards_and_isolate_wave(self):
        first = self.collect()
        self.attempts.reset_mock()
        self.assertEqual(self.collect(), first)
        self.attempts.assert_not_called()
        folder = self.output / "development-w00"
        path = next(folder.glob("*-fit-0000.json"))
        saved = path.read_bytes()
        path.unlink()
        self.assertEqual(self.collect(), first)
        self.assertEqual(self.attempts.call_count, 16)
        self.assertEqual(path.read_bytes(), saved)
        second = self.collect(wave=1)
        self.assertNotEqual(second, first)
        self.assertEqual(self.collect(), first)

    def test_spawn_two_workers_gives_identical_records(self):
        serial = self.collect("evaluation")
        self.output = self.output.parent / "parallel"
        with patch.object(c, "_run", fake_worker):
            parallel = self.collect("evaluation", workers=2)
        self.assertEqual(parallel, serial)

    def test_training_schema_with_generated_images(self):
        # One real CPU optimizer on generated arrays. No dataset reads.
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        with patch.object(c.tr, "attempt", TRAIN_ATTEMPT):
            try:
                _, _, sha = c._inputs("digits", "development", self.root)
                job = c.Shard("development", "digits_conv_adamw", "fit", 0, 1, 0,
                              0.75, self.root, sha)
                [(done, records)] = list(c._completed([job], workers=1))
                c._validate(done, records)
                self.assertEqual(records[0]["device"], "cpu")
                self.assertIsNone(records[0]["secondary"])
            finally:
                c._inputs.cache_clear()

    def test_input_and_source_changes_invalidate_shards(self):
        self.collect()
        self.attempts.reset_mock()
        def altered(*args, **kwargs):
            data = fake_data(*args, **kwargs)
            data[0][0] += 1
            return data
        with patch.object(c.datasets_local, "load_data", altered), self.assertRaisesRegex(ValueError, "Stale"):
            self.collect()
        (c.HERE / "training.py").write_text("different source")
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.collect()
        self.attempts.assert_not_called()

    def test_detect_tampering_even_when_row_digest_is_recomputed(self):
        self.collect()
        folder = self.output / "development-w00"
        path = next(folder.glob("*-fit-0000.json"))
        original = path.read_bytes()
        payload = json.loads(original)
        payload["digest"] = "bad"
        path.write_bytes(c._bytes(payload))
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            self.collect()
        for edit in (lambda rows: rows.pop(), lambda rows: rows.reverse(),
                     lambda rows: rows[0].update(seed=7), lambda rows: rows[0].update(secondary=0.2),
                     lambda rows: rows[0].update(peak=-1), lambda rows: rows[0].update(cheap=[1])):
            payload = json.loads(original)
            edit(payload["rows"])
            payload["digest"] = c._digest(payload["rows"])
            path.write_bytes(c._bytes(payload))
            with self.assertRaises(ValueError):
                self.collect()
        path.write_bytes(original)
        (folder / "unexpected.json").write_bytes(original)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            self.collect()

    def test_reject_unsupported_configuration_before_loading(self):
        for args in [("pilot", 0, 1), ("evaluation", 0, 4), ("development", -1, 1)]:
            with self.assertRaises(ValueError):
                self.collect(*args)
        with self.assertRaises(ValueError):
            c.collect("development", self.root / "public", self.root / "data")
        self.loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
