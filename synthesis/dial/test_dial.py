"""Plain-assert tests for dial.py. No device work; small panels only."""

import itertools
import os
from math import comb

import numpy as np
import pytest
import torch

import dial

N, L = 14, (4, 8, 11)
SMALL_N, SMALL_L, SMALL_T = 30, (6, 12, 18, 24), 12


def enumerate_risk(policy, panel, lengths, K):
    """Independent of dial's recursion: every block count pattern, weighted by binomials."""
    edges = (0,) + tuple(lengths) + (panel,)
    sizes = [b - a for a, b in zip(edges, edges[1:])]
    total = 0
    for blocks in itertools.product(*(range(min(s, K) + 1) for s in sizes)):
        if sum(blocks) != K:
            continue
        weight = 1
        for s, k in zip(sizes, blocks):
            weight *= comb(s, k)
        n = policy.first
        while True:
            x = sum(blocks[: lengths.index(n) + 1])
            table = policy.actions[lengths.index(n)]
            act = int(table[x]) if x < len(table) else 0
            if act == -1:
                total += weight
                break
            if act == 0:
                break
            n = act
    return total / comb(panel, K)


def price_table(panel, look, per_image=1.0):
    return {m: (look + per_image * m if m else 0.0) for m in range(panel + 1)}


def policies_for(pool, panel, lengths, target, price, a):
    ad = dial.Adaptive(pool, panel, lengths, target)
    X = ad.geo.X
    n1, c1, _ = dial.best_single(pool, panel, lengths, target, price, a)
    n2, c2 = dial.image_only(pool, panel, lengths, target, a)
    return ad.geo, {
        "single": dial.Policy.single(n1, c1, lengths, X),
        "adaptive": ad.fit(price, a)[0],
        "imageonly": dial.Policy.single(n2, c2, lengths, X),
    }


@pytest.mark.parametrize("panel,lengths,target", [(N, L, 8), (SMALL_N, SMALL_L, SMALL_T)])
@pytest.mark.parametrize("a", [0.01, 0.1])
def test_exact_risk_at_every_count(panel, lengths, target, a):
    rng = np.random.default_rng(1)
    pool = rng.integers(1, target + 3, size=20)
    geo, pols = policies_for(pool, panel, lengths, target, price_table(panel, 0.5), a)
    rejected_somewhere = 0
    for policy in pols.values():
        curve = dial.risk_curve(policy, geo, target)
        brute = [enumerate_risk(policy, panel, lengths, K) for K in range(target, panel + 1)]
        assert np.allclose(curve, brute, atol=1e-12)
        assert curve.max() <= a + 1e-12
        assert np.isclose(dial.risk_at(policy, geo, target), brute[0], atol=1e-12)
        rejected_somewhere += any(enumerate_risk(policy, panel, lengths, K) > 0 for K in range(3))
    assert rejected_somewhere


def test_enumeration_matches_all_subsets():
    panel, lengths = 10, (3, 6)
    policy = dial.Policy(3, lengths, [[-1, 6, 0, 0], [-1, -1, 0, 0]])
    for K in range(panel + 1):
        hits = 0
        for marked in itertools.combinations(range(panel), K):
            x = sum(i < 3 for i in marked)
            y = sum(i < 6 for i in marked)
            hits += x == 0 or (x == 1 and y < 2)
        assert np.isclose(hits / comb(panel, K), enumerate_risk(policy, panel, lengths, K))
        geo = dial.Geometry(panel, lengths, panel + 1)
        P, rejected, _ = dial.path_table(policy, geo, [K])
        assert np.isclose(P[0, rejected].sum(), hits / comb(panel, K))


def test_logpmf_against_binomials():
    for panel in (9, 6000):
        for K in (0, 1, 5, panel // 3, panel):
            n = panel // 2
            x = np.arange(min(n, K, 30) + 1)
            got = np.exp(dial.logpmf(x, panel, K, n))
            want = [comb(K, i) * comb(panel - K, n - i) / comb(panel, n) for i in map(int, x)]
            assert np.allclose(got, want, rtol=1e-9, atol=1e-300)


def brute_lagrangian(pool, panel, lengths, target, price, lam):
    """Minimum of E[time] + lam * P_T(reject) over every deterministic policy."""
    states = [(i, x) for i, n in enumerate(lengths) for x in range(n + 1)]
    options = []
    for i, x in states:
        opts = [0] + list(lengths[i + 1 :])
        if x <= min(lengths[i] * (target + 1) // (panel + 1), target - 1):
            opts.append(-1)
        options.append(opts)
    Ks, num = np.unique(pool, return_counts=True)
    w = num / num.sum()
    edges = (0,) + tuple(lengths)
    sizes = [b - a for a, b in zip(edges, edges[1:])] + [panel - lengths[-1]]
    patterns = {}
    for K in set(Ks.tolist()) | {target}:
        rows = []
        for blocks in itertools.product(*(range(s + 1) for s in sizes)):
            if sum(blocks) == K:
                weight = 1
                for s, k in zip(sizes, blocks):
                    weight *= comb(s, k)
                rows.append((np.cumsum(blocks)[:-1].tolist(), weight / comb(panel, K)))
        patterns[K] = rows
    best = np.inf
    for choice in itertools.product(*options):
        table = dict(zip(states, choice))
        for first in lengths:
            value, risk = {}, {}
            for K, rows in patterns.items():
                cost = rej = 0.0
                for xs, prob in rows:
                    n, spent = first, price[first]
                    while True:
                        act = table[lengths.index(n), xs[lengths.index(n)]]
                        if act == -1:
                            rej += prob
                            break
                        if act == 0:
                            spent += price[panel - n]
                            break
                        spent += price[act - n]
                        n = act
                    cost += prob * spent
                value[K], risk[K] = cost, rej
            total = sum(wi * value[K] for K, wi in zip(Ks.tolist(), w)) + lam * risk[target]
            best = min(best, total)
    return best


@pytest.mark.parametrize("look", [0.0, 0.7, 3.0])
def test_dynamic_program_is_optimal(look):
    panel, lengths, target = 8, (3, 5), 4
    pool = [1, 2, 2, 3, 5, 6]
    price = price_table(panel, look)
    ad = dial.Adaptive(pool, panel, lengths, target)
    for lam in (0.0, 5.0, 30.0, 300.0):
        policy, value = ad.solve(price, lam)
        brute = brute_lagrangian(pool, panel, lengths, target, price, lam)
        assert np.isclose(value, brute, atol=1e-9), (lam, value, brute)


def test_fit_takes_smallest_feasible_lambda():
    pool = [2, 3, 4, 5, 9, 14, 15]
    price = price_table(SMALL_N, 0.3)
    ad = dial.Adaptive(pool, SMALL_N, SMALL_L, SMALL_T)
    policy, lam, risk = ad.fit(price, 0.05)
    assert risk <= 0.05 and lam > 0
    below = ad.solve(price, lam * (1 - 1e-6))[0]
    assert dial.risk_at(below, ad.geo, SMALL_T) > 0.05


def test_passing_checks_in_the_pool_do_not_break_the_limit():
    """Calibration pools hold passing counts; a high count must never be a rejection."""
    pool = [300, 320, 420, 500, 520, 700]
    lengths = dial.lengths_for()
    price = price_table(dial.PANEL, 500.0)
    ad = dial.Adaptive(pool, dial.PANEL, lengths, 486)
    policy = ad.fit(price)[0]
    assert dial.verify_risk(policy, ad.geo, 486) <= 0.01
    for i, n in enumerate(lengths):
        assert not np.any(policy.actions[i, n * 487 // 6001 + 1 :] == -1)


def test_chain_matches_exact_distribution():
    panel, lengths, K = 20, (5, 10, 15), 8
    rng = np.random.default_rng(3)
    R = 40000
    draws = [dial.chain(rng, K, lengths, panel) for _ in range(R)]
    assert all(d[panel] == K for d in draws)
    for n in lengths:
        freq = np.bincount([d[n] for d in draws], minlength=K + 1) / R
        exact = np.array(
            [
                comb(K, x) * comb(panel - K, n - x) / comb(panel, n) if x <= n else 0.0
                for x in range(K + 1)
            ]
        )
        assert np.all(np.abs(freq - exact) < 5 * np.sqrt(exact / R) + 1e-12)
    # joint distribution of two nested prefixes
    joint = np.zeros((K + 1, K + 1))
    for d in draws:
        joint[d[5], d[10]] += 1 / R
    for x in range(K + 1):
        for y in range(x, K + 1):
            p = comb(5, x) * comb(5, y - x) * comb(10, max(K - y, 0)) / comb(panel, K)
            p = p if y <= K else 0.0
            assert abs(joint[x, y] - p) < 5 * np.sqrt(p / R) + 1e-12


def test_additive_prices_and_expected_cost():
    price = {m: 100.0 + 3 * m for m in range(SMALL_N + 1)}
    assert dial.path_cost([6, 18, 30], price) == price[6] + price[12] + price[12]
    assert dial.chunks_of([30]) == [30]
    pool = [2, 5, 9, 12, 16]
    geo, pols = policies_for(pool, SMALL_N, SMALL_L, SMALL_T, price, 0.1)
    sizes = list(range(1, SMALL_N + 1))
    rng = np.random.default_rng(5)
    for policy in pols.values():
        K = 7
        P, _, chunks = dial.path_table(policy, geo, [K])
        expected = float((P @ dial.use_matrix(chunks, sizes) @ [price[m] for m in sizes])[0])
        costs = []
        for _ in range(20000):
            prefix = dial.chain(rng, K, SMALL_L, SMALL_N)
            ends, _ = dial.play(policy, prefix, SMALL_N, lambda a, b: None)
            costs.append(dial.path_cost(ends, price))
        assert abs(np.mean(costs) - expected) <= 5 * np.std(costs) / np.sqrt(len(costs)) + 1e-9


def test_path_accounting_by_hand():
    lengths = (4, 8, 11)
    actions = np.zeros((3, 9), dtype=int)
    actions[0, :3] = (-1, 8, 11)
    actions[1, 0:4] = -1
    policy = dial.Policy(4, lengths, actions)

    def walk(prefix):
        calls = []
        out = dial.play(policy, prefix, N, lambda a, b: calls.append((a, b)))
        return out, calls

    assert walk({4: 0}) == (([4], True), [(0, 4)])
    assert walk({4: 1, 8: 3}) == (([4, 8], True), [(0, 4), (4, 8)])
    assert walk({4: 1, 8: 6}) == (([4, 8, 14], False), [(0, 4), (4, 8), (8, 14)])
    assert walk({4: 2, 11: 2}) == (([4, 11, 14], False), [(0, 4), (4, 11), (11, 14)])
    assert walk({4: 3}) == (([4, 14], False), [(0, 4), (4, 14)])
    assert walk({4: 100})[0] == ([4, 14], False)
    assert dial.play(None, None, N, lambda a, b: None) == ([14], False)


def test_arms_share_prefix_counts():
    """Every arm of a check is walked on the one chain stored with the row."""

    class Stub:
        def sync(self, device):
            pass

        def scorer_for(self, net, device, width):
            return lambda a, b: 0

    pool = [200, 300, 400, 500]
    lengths = dial.lengths_for()
    pols = {
        "single": (dial.Policy.single(2048, 140, lengths, 501), 140),
        "imageonly": (dial.Policy.single(4096, 310, lengths, 501), 310),
    }
    rng = np.random.default_rng(11)
    for K in pool:
        prefix = dial.chain(rng, K, lengths, dial.PANEL)
        before = dict(prefix)
        for pol, cutoff in pols.values():
            row = dial.time_check(Stub(), None, "cpu", 100, pol, prefix)
            assert row["rejected"] == (prefix[pol.first] <= cutoff)
        assert prefix == before
        values = [prefix[n] for n in lengths] + [prefix[dial.PANEL]]
        assert values == sorted(values) and values[-1] == K


def test_replay_schedules():
    def start(seed, stop, solved, first=20):
        steps = list(range(first, stop + 1, 10))
        counts = [5] * (len(steps) - 1) + [20 if solved else 6]
        return dict(seed=seed, steps=steps, counts=counts, stop=stop, solved=solved)

    cal = [start(0, 60, True), start(1, 80, True)]
    ev = [start(2, 40, True), start(3, 90, True), start(4, 100, False)]
    out, early, prior = dial.replay_schedules("x", cal, ev, 20)
    assert (early, prior) == (40, 60)
    assert [c[0] for c in out[1]["arms"]["late_hindsight"]] == [40, 50, 60, 70, 80, 90]
    assert out[0]["assumed"] and out[0]["arms"]["late_prior"] == [(60, 20)]
    assert out[0]["stops"]["late_prior"] == 60 and out[0]["stops"]["full"] == 40
    assert not out[1]["assumed"] and out[1]["arms"]["late_prior"][0][0] == 60
    assert not out[2]["assumed"] and out[2]["stops"]["late_hindsight"] == 100


def test_refuses_without_predictions(tmp_path):
    cfg = dial.config("a")
    for command in (dial.cmd_run, dial.cmd_replay):
        with pytest.raises(RuntimeError, match="predictions.json"):
            command(cfg, "unused", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_refuses_to_overwrite(tmp_path):
    (tmp_path / "prices.json").write_text("{}")
    with pytest.raises(FileExistsError):
        dial.cmd_prices(dial.config("a"), None, tmp_path)


def test_sizes_networks_and_outputs():
    sizes = dial.chunk_sizes()
    assert len(sizes) == 23 and dial.PANEL in sizes and 368 in sizes
    assert dial.out_dir(dial.config("a")) != dial.out_dir(dial.config())
    assert "smoke" in dial.out_dir(dial.config("a")).parts
    assert len(dial.cells_of(dial.config())) == 28
    for name in dial.NETWORKS:
        assert dial.build(name, 100)(torch.zeros(2, 3, 32, 32)).shape == (2, 100)
    assert "<path>" in dial.scrub("cannot open /a/b/c.json")


def test_cell_prediction_on_synthetic_prices():
    """End to end arithmetic on invented counts and prices."""
    cfg = dial.config("a")
    rng = np.random.default_rng(0)
    entry = dict(
        chunk={str(m): (1000 + 4 * m + rng.normal(0, 10, 3)).tolist() for m in dial.chunk_sizes()},
        update=[1.0] * 3,
        setup=[1.0] * 3,
    )
    prices = dial.Prices(entry)
    starts = [dict(counts=[300 + 20 * i, 420, 500]) for i in range(5)]
    cell, policies = dial.predict_cell(cfg, prices, starts, 486, 0)
    for arm in ("single", "adaptive", "imageonly"):
        v = cell["arms"][arm]
        assert v["worst_risk"] <= 0.01 and v["interval"][0] <= v["interval"][1]
    assert cell["arms"]["adaptive"]["predicted_us"] > 0
    schedules = [
        dict(
            seed=0,
            stops={a: 40 for a in dial.REPLAY_ARMS},
            arms={a: [(30, 300), (40, 520)] for a in dial.REPLAY_ARMS},
        )
    ]
    replay = dial.predict_replay(cfg, prices, policies, schedules, 0)
    # two full checks, four ten-update blocks and one set-up
    assert np.isclose(replay["full"]["total_us"], 2 * prices.mean[6000] + 4 + 1)


@pytest.mark.skipif("DIAL_PROJECT" not in os.environ, reason="needs the archived studies")
def test_archived_streams_load():
    project = os.environ["DIAL_PROJECT"]
    starts = {"plain": (24, 36), "residual": (8, 36)}
    for stream in dial.STREAMS:
        model = dial.STREAMS[stream][0]
        for j, kind in enumerate(("calibration", "evaluation")):
            data, _ = dial.streams_for(dial.config(), project, stream, kind)
            assert len(data) == starts[model][j]
            for s in data:
                assert np.all(np.diff(s["steps"]) == 10) and s["steps"][-1] == s["stop"]
                assert s["solved"] == (s["counts"][-1] >= dial.STREAMS[stream][3])
                assert all(c < dial.STREAMS[stream][3] for c in s["counts"][:-1])


def test_policy_encoding_paths_and_file_sizes():
    lengths = dial.lengths_for()
    actions = np.zeros((11, 600), dtype=int)
    actions[0, :40], actions[0, 40:60], actions[3, :99] = -1, 2048, -1
    policy = dial.Policy(512, lengths, actions)
    back = dial.Policy.from_json(policy.to_json())
    assert back.digest() == policy.digest()
    assert all(back.action(n, x) == policy.action(n, x) for n in lengths for x in range(700))
    narrow = dial.Policy.single(1024, 40, lengths, 41)
    assert narrow.digest() == dial.Policy.single(1024, 40, lengths, 600).digest()
    for ends, rejected in (([1024, 2048], True), ([512, 6000], False), ([6000], False)):
        assert dial.path_parse(dial.path_text(ends, rejected)) == (ends, rejected)
    # longest possible rows stay under 250 kB per file
    longest = dial.path_text(list(lengths) + [6000], False)
    row = "residual-noisy100,1,159,6000,fsai," + "1234567," * 4 + (longest + ",") * 3
    row += ";".join(["6000"] * 11)
    assert 4 * 160 * (len(row) + 1) < 250_000
    replay = "residual-noisy100,732035,late_hindsight_adaptive,5,123456789,240,15,0,0,9,240,"
    replay += "|".join([longest] * 15)
    assert 36 * 6 * (len(replay) + 1) < 250_000


def test_predict_freezes_and_rebuilds_policies(tmp_path):
    """Invented prices and counts: hashes checked, policies.json rebuilt byte for byte."""
    cfg = dial.config("a")
    raw = {
        dial.key(n, w): dict(
            chunk={str(m): [1000 + 4.0 * m + r for r in range(3)] for m in dial.chunk_sizes()},
            update=[50.0, 51, 52],
            setup=[9.0, 9, 9],
        )
        for n, w in dial.configs(cfg)
    }
    dial.write_new(tmp_path / "prices.json", dict(config=cfg, raw=raw))
    dial.cmd_predict(cfg, None, tmp_path)
    predictions, _ = dial.load_frozen(cfg, tmp_path)
    assert "actions" not in (tmp_path / "predictions.json").read_text()
    table = tmp_path / "policies.json"
    original = table.read_bytes()
    assert len(dial.load_policies(tmp_path, predictions)) == 4
    table.unlink()
    with pytest.raises(RuntimeError, match="policies.json"):
        dial.load_policies(tmp_path, predictions)
    dial.cmd_predict(cfg, None, tmp_path)
    assert table.read_bytes() == original
    table.write_bytes(original + b" ")
    with pytest.raises(RuntimeError):
        dial.load_policies(tmp_path, predictions)
    with pytest.raises(ValueError):
        dial.cmd_predict(cfg, None, tmp_path)
