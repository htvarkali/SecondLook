"""Numerical and deployment checks on synthetic images, including optional Metal."""
from copy import deepcopy
from itertools import product
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

import training as tr


def flat(tensors):
    return torch.cat([x.flatten() for x in tensors])


def artificial_images():
    rng = torch.Generator().manual_seed(43)
    templates = torch.randn(10, 1, 8, 8, generator=rng)
    labels = torch.arange(100) % 10
    train = templates[labels] + 0.1 * torch.randn(100, 1, 8, 8, generator=rng)
    return train, labels, templates, torch.arange(10)


def rule(method, decision, cutoff=20):
    return SimpleNamespace(choices={method: SimpleNamespace(cutoff=cutoff)},
                           predict_one=Mock(return_value=decision))


def independent_run(arch, optimizer, seed, data, updates, snapshots=None):
    """No probing, no policy. Independently replay the prescribed optimizer and batches."""
    x, y, u, v = data
    torch.manual_seed(seed)
    model = tr.network(arch, 8)
    if optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=0.08, momentum=0.9)
    rng = torch.Generator().manual_seed(seed + 10**9)
    batches = torch.randint(len(y), (tr.D, 64), generator=rng)
    accuracy = []
    for step in range(updates + 1):
        if step % 5 == 0:
            with torch.no_grad():
                accuracy.append(int((model(u).argmax(1) == v).sum()) / len(v))
        if snapshots is not None and step in (0, 5, 10):
            snapshots.append((deepcopy(model), deepcopy(opt.state_dict()["state"])))
        if step < updates:
            ids = batches[step]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x[ids]), y[ids]).backward()
            opt.step()
    return accuracy, flat(model.parameters()).detach(), torch.get_rng_state()


def reference_features(snapshots, data):
    """Reconstruct all 24 first-order features from saved models and optimizer states."""
    x, y, u, v = data
    base, weights, grads = [], [], []
    for model, state in snapshots:
        train_loss = F.cross_entropy(model(x[:64]), y[:64])
        logits = model(u)
        grad = flat(torch.autograd.grad(train_loss, tuple(model.parameters()))).double()
        params = flat(model.parameters()).detach().double()
        weights.append(params)
        grads.append(grad)
        base.extend([F.cross_entropy(logits, v).item(), int((logits.argmax(1) == v).sum()) / len(v),
                     train_loss.item(), grad.norm().item(), params.norm().item()])
    for dw, dg in zip(torch.diff(torch.stack(weights), dim=0), torch.diff(torch.stack(grads), dim=0)):
        base.extend([dw.norm().item(), float(dg.norm() / dw.norm()), float((dg @ dw) / (dw @ dw))])
    for key in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
        base.append(sum(float(entry[key].double().square().sum())
                        for entry in state.values() if key in entry)**0.5)
    return torch.tensor(base)


class TrainingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        if torch.backends.mps.is_available():
            self.addCleanup(torch.mps.set_rng_state, torch.mps.get_rng_state())

    def test_directions_against_autograd_hessian_vector_products(self):
        # Compute exact products before any in-place parameter perturbation.
        for arch, side, dtype in product(("resmlp", "conv"), (8, 28),
                                         (torch.float32, torch.float64)):
            with self.subTest(arch=arch, side=side, dtype=dtype):
                torch.manual_seed(686)
                model = tr.network(arch, side).to(dtype)
                x = torch.randn(8, 1, side, side, dtype=dtype)
                y = torch.arange(8)
                params = tuple(model.parameters())
                loss = F.cross_entropy(model(x), y)
                g = flat(torch.autograd.grad(loss, params, create_graph=True))
                noise = torch.randn(len(g), dtype=dtype, generator=torch.Generator().manual_seed(123))
                products, expected = [], []
                for direction in (g.detach(), noise):
                    v = direction / direction.norm()
                    hv = flat(torch.autograd.grad(g @ v, params, retain_graph=True))
                    products.append(hv)
                    expected.extend([v @ hv, hv.norm()])

                gradient, samples = tr.gradient, []

                def capture(*args):
                    value, grad = gradient(*args)
                    samples.append(grad)
                    return value, grad

                with patch.object(tr, "gradient", capture):
                    actual = tr.curvature(model, x, y, g.detach(), 123)
                self.assertEqual(len(samples), 4)
                for hv, plus, minus in zip(products, samples[::2], samples[1::2]):
                    diff = (plus - minus) / 0.02  # implementation step is 0.01
                    self.assertLess(float((diff - hv).norm() / hv.norm()), 0.001)
                torch.testing.assert_close(actual, torch.stack(expected), rtol=0.001, atol=2e-6)

    def test_probe_preserves_parameters_gradients_and_random_stream_on_error_too(self):
        torch.manual_seed(9)
        model = tr.network("conv", 8)
        x, y = torch.randn(5, 1, 8, 8), torch.arange(5)
        F.cross_entropy(model(x), y).backward()
        params = tuple(model.parameters())
        weights = flat(params).detach()
        cached_grad = flat(p.grad for p in params)
        state = torch.get_rng_state()
        for fail in (False, True):
            if fail:
                with patch.object(tr, "gradient", side_effect=RuntimeError("injected failure")):
                    with self.assertRaisesRegex(RuntimeError, "injected failure"):
                        tr.curvature(model, x, y, cached_grad, 72)
            else:
                _, g = tr.gradient(model, x, y)
                self.assertTrue(torch.equal(g, cached_grad))
                tr.curvature(model, x, y, g, 72)
            self.assertTrue(torch.equal(flat(params), weights))
            self.assertTrue(torch.equal(flat(p.grad for p in params), cached_grad))
            self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_four_additional_gradients_against_independent_minibatches(self):
        torch.manual_seed(17)
        for arch, n in product(("conv", "resmlp"), (100, 320)):
            model = tr.network(arch, 8)
            x, y = torch.randn(n, 1, 8, 8), torch.arange(n) % 10
            weights = flat(model.parameters()).detach()
            state = torch.get_rng_state()
            order = list(range(n)) * 4
            gradients = []
            for start in range(0, 320, 64):
                ids = order[start:start+64]
                loss = F.cross_entropy(model(x[ids]), y[ids])
                gradients.append(flat(torch.autograd.grad(loss, tuple(model.parameters()))))
            norms = torch.stack([v.norm() for v in gradients[1:]])
            cosines = torch.stack([F.cosine_similarity(gradients[0], v, dim=0) for v in gradients[1:]])
            expected = torch.stack([norms.mean(), norms.std(), cosines.mean(), cosines.std()])
            with patch.object(tr, "gradient", wraps=tr.gradient) as probe:
                actual = tr.gradient_control(model, x, y, gradients[0])
            self.assertEqual(probe.call_count, 4)
            torch.testing.assert_close(torch.tensor(actual), expected, rtol=1e-5, atol=1e-6)
            self.assertTrue(torch.equal(weights, flat(model.parameters())))
            self.assertTrue(torch.equal(torch.get_rng_state(), state))

    @unittest.skipUnless(torch.backends.mps.is_available() and
                         os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0",
                         "Requires Apple Metal without CPU fallback")
    def test_cpu_and_metal_probes_on_identical_float32_inputs(self):
        for arch in ("resmlp", "conv"):
            torch.manual_seed(111)
            cpu = tr.network(arch, 8)
            x, y = torch.randn(8, 1, 8, 8), torch.arange(8)
            gpu = deepcopy(cpu).to("mps")
            u, v = x.to("mps"), y.to("mps")
            loss, g = tr.gradient(cpu, x, y)
            probe = tr.curvature(cpu, x, y, g, 312)
            gpu_loss, gpu_g = tr.gradient(gpu, u, v)
            ctrl_x, ctrl_y = torch.randn(320, 1, 8, 8), torch.arange(320) % 10
            control = tr.gradient_control(cpu, ctrl_x, ctrl_y, g)
            state = torch.mps.get_rng_state()
            gpu_control = tr.gradient_control(gpu, ctrl_x.to("mps"), ctrl_y.to("mps"), gpu_g)
            torch.testing.assert_close(torch.tensor(gpu_control), torch.tensor(control),
                                       rtol=0.001, atol=1e-5)
            gpu_probe = tr.curvature(gpu, u, v, gpu_g, 312)
            self.assertTrue(torch.equal(torch.mps.get_rng_state(), state))
            self.assertTrue(torch.equal(flat(cpu.parameters()), flat(gpu.parameters()).cpu()))
            torch.testing.assert_close(gpu_loss.cpu(), loss, rtol=1e-5, atol=1e-6)
            self.assertLess(float((gpu_g.cpu() - g).norm() / g.norm()), 1e-4)
            torch.testing.assert_close(gpu_probe.cpu(), probe, rtol=0.001, atol=1e-5)

    def test_deployment_matches_unprobed_training(self):
        data = artificial_images()
        factory = tr.network
        for arch, optimizer in product(("conv", "resmlp"), ("sgd", "adamw")):
            cell = f"digits_{arch}_{optimizer}"
            snapshots = []
            accuracy, final, rng = independent_run(arch, optimizer, 123, data, 20, snapshots)
            record = tr.attempt(cell, 123, data)
            self.assertEqual(record["stop"], tr.D)
            self.assertIsNone(record["hit"])
            self.assertEqual(record["accuracy"][:5], accuracy)
            self.assertEqual(len(record["cheap"]), 24)
            torch.testing.assert_close(torch.tensor(record["cheap"]), reference_features(snapshots, data),
                                       atol=2e-6, rtol=2e-5)
            self.assertEqual(record["cheap"][11], record["accuracy"][2])
            self.assertEqual(len(record["extra"]), 4)
            self.assertEqual(len(record["control"]), 4)
            for method, control in (("Fixed", False), ("TimeCheap", False),
                                    ("TimeRich", False), ("TimeRich", True)):
                with self.subTest(cell=cell, method=method, control=control):
                    policy = rule(method, 20)
                    models = []

                    def capture(*args):
                        model = factory(*args)
                        models.append(model)
                        return model

                    with (patch.object(tr, "network", capture),
                          patch.object(tr, "curvature", wraps=tr.curvature) as probe,
                          patch.object(tr, "gradient_control", wraps=tr.gradient_control) as aux):
                        result = tr.attempt(cell, 123, data, method=method, policy=policy, control=control)
                    self.assertEqual(probe.call_count, int(method == "TimeRich" and not control))
                    self.assertEqual(aux.call_count, int(control))
                    self.assertEqual(result["accuracy"], accuracy)
                    self.assertEqual(result["stop"], 20)
                    self.assertIsNone(result["hit"])
                    self.assertFalse(result["warning"])
                    self.assertTrue(torch.equal(flat(models[0].parameters()), final))
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                    self.assertEqual(result["cheap"], [] if method == "Fixed" else record["cheap"])
                    paid = record["control"] if control else record["extra"]
                    self.assertEqual(result["extra"], paid if method == "TimeRich" else [])
                    if method == "Fixed":
                        policy.predict_one.assert_not_called()
                    else:
                        policy.predict_one.assert_called_once_with(
                            method, [record["cheap"]], [record["cheap"] + result["extra"]])

    def test_hits_precede_probes_and_actions(self):
        data = artificial_images()
        for target, expected in ((0., 0), (0.4, 5), (0.9, 10)):
            policy = rule("TimeRich", tr.T)
            with patch.object(tr, "curvature", side_effect=AssertionError("probe after hit")):
                r = tr.attempt("digits_conv_adamw", 123, data, target=target,
                               method="TimeRich", policy=policy)
            policy.predict_one.assert_not_called()
            self.assertEqual((r["hit"], r["stop"], r["warning"]), (expected, expected, False))
            self.assertEqual((r["cheap"], r["extra"]), ([], []))

    def test_warning_first_hit_and_cutoff_precedence(self):
        data = artificial_images()
        for optimizer, target, first in (("sgd", 0.8, 20), ("adamw", 1., 15)):
            cell = "digits_conv_" + optimizer
            path, _, _ = independent_run("conv", optimizer, 123, data, 25)
            self.assertEqual(next(i*5 for i, a in enumerate(path) if a >= target), first)
            for decision in (tr.T, 20):
                policy = rule("TimeRich", decision)
                result = tr.attempt(cell, 123, data, target=target, method="TimeRich", policy=policy,
                                    secondary=data[2:])
                self.assertEqual(result["secondary"], path[first//5] if decision >= first else None)
                policy.predict_one.assert_called_once()
                self.assertEqual(result["stop"], min(first, decision))
                self.assertEqual(result["hit"], first if decision >= first else None)
                self.assertEqual(result["warning"], decision == tr.T)
                self.assertEqual(result["accuracy"], path[:result["stop"]//5 + 1])

    def test_progress_uses_accuracy_alone_and_never_probes(self):
        data = artificial_images()
        for decision in (tr.T, 20):
            policy = rule("Progress", decision)
            with patch.object(tr, "gradient", side_effect=AssertionError("unnecessary probe")):
                result = tr.attempt("digits_conv_sgd", 123, data, method="Progress", policy=policy)
            self.assertEqual(result["stop"], decision)
            self.assertEqual(result["warning"], decision == tr.T)
            policy.predict_one.assert_called_once_with("Progress", [[result["accuracy"][2]]])
            self.assertEqual((result["cheap"], result["extra"], result["control"]), ([], [], []))

    def test_invalid_cutoff_or_decision_is_rejected(self):
        for cutoff, action in ((11, 15), (20, 11), (20, 15)):
            with self.assertRaises(ValueError):
                tr.attempt("digits_conv_sgd", 123, artificial_images(), method="TimeCheap",
                           policy=rule("TimeCheap", action, cutoff))

    def test_seed_ranges_do_not_overlap(self):
        # Each cell/split/wave reserves one contiguous interval per random stream.
        starts = []
        for cell, split, wave in product(tr.CELLS, tr.SPLITS, range(100)):
            lower = tr.seed_of(cell, split, 0, wave)
            self.assertEqual(tr.seed_of(cell, split, 9999, wave), lower + 9999)
            starts.extend(lower + offset for offset in (0, 10**9, 2 * 10**9))
        starts.sort()
        self.assertTrue(all(y - x >= 10000 for x, y in zip(starts, starts[1:])))
        for index, wave in ((-1, 0), (10000, 0), (0, -1), (0, 100), (.5, 0), (0, .01)):
            with self.assertRaises(ValueError):
                tr.seed_of(tr.CELLS[0], "test", index, wave)


if __name__ == "__main__":
    unittest.main()
