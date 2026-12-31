"""One-shot CPU study. See PROTOCOL.md and SEARCH.md before running.
Only two invocations collect data. The output directories must not exist.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn

from search import cutoffs, fit

HERE = Path(__file__).resolve().parent
N = 12288
STEPS = tuple(range(80, 481, 16))
ARMS = ("full", "one", "multi", "priority_one", "priority_multi")
TASKS = ("digits", "fashion")
HASHES = {
    "digits": ("440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
               "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"),
    "fashion": ("3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
                "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"),
}
clock = time.perf_counter_ns


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)


def save(path, obj):
    with path.open("x") as handle:
        handle.write(encode(obj) + "\n")


def emit(handle, obj):
    handle.write(encode(obj) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def signature():
    return dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                machine=platform.machine(), threads=torch.get_num_threads(),
                files={n: digest((HERE / n).read_bytes()) for n in
                       ("study.py", "search.py", "PROTOCOL.md", "SEARCH.md")})


def load_task(folder, task, evaluation):
    arrays = []
    for i, name in enumerate(("images-idx3", "labels-idx1")):
        blob = (folder / f"train-{name}-ubyte.gz").read_bytes()
        if digest(blob) != HASHES[task][i]:
            raise ValueError(f"Unexpected archive for {task} {name}")
        raw = gzip.decompress(blob)
        shape = (2051, 60000, 28, 28) if i == 0 else (2049, 60000)
        if struct.unpack(">"+"I"*len(shape), raw[:4*len(shape)]) != shape:
            raise ValueError("Unexpected IDX header")
        arrays.append(np.frombuffer(raw, np.uint8, offset=4*len(shape)).reshape(60000, -1))
    ids = np.random.default_rng(842117).permutation(60000)
    train, dev, test = np.split(ids, [60000-2*N, 60000-N])

    def select(idx):
        return torch.from_numpy(arrays[0][idx]).float().div_(255), torch.from_numpy(
            arrays[1][idx, 0].copy()).long()

    return select(train), select(test if evaluation else dev)


def make_net(task, seed):
    torch.manual_seed(seed)
    a, b = (128, 64) if task == "digits" else (256, 128)
    model = nn.Sequential(nn.Linear(784, a), nn.ReLU(), nn.Linear(a, b), nn.ReLU(), nn.Linear(b, 10))
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01, foreach=False)
    return model, opt


def batches(seed, size, nsteps):
    rng = np.random.default_rng(seed + 952000)
    count = nsteps*128
    idx = np.concatenate([rng.permutation(size) for _ in range((count+size-1)//size)])
    return torch.from_numpy(idx[:count].reshape(nsteps, 128))


def update(model, opt, train, idx):
    x, y = train
    opt.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(x.index_select(0, idx)), y.index_select(0, idx))
    if not torch.isfinite(loss):
        raise ArithmeticError("Nonfinite training loss")
    loss.backward()
    opt.step()


@torch.inference_mode()
def errors(model, panel, left, right):
    x, y = panel
    logits = model(x[left:right])
    if not torch.isfinite(logits).all():
        raise ArithmeticError("Nonfinite score")
    return logits.argmax(1).ne(y[left:right]).numpy()


def pack(err):
    return np.packbits(err, bitorder="big").tobytes().hex()


def unpack(text):
    return np.unpackbits(np.frombuffer(bytes.fromhex(text), np.uint8), bitorder="big").astype(bool)


def priority(task, train, panel):
    scores = np.zeros(N, dtype=np.int16)
    predictions = []
    training = scoring = 0
    for seed in range(81000, 81004):
        begin = clock()
        net, opt = make_net(task, seed)
        for ids in batches(seed, len(train[0]), 400):
            update(net, opt, train, ids)
        training += clock()-begin
        begin = clock()
        err = errors(net, panel, 0, N)
        scores += err
        scoring += clock()-begin
        predictions.append(pack(err))
    begin = clock()
    ids = ranked_ids(scores)
    scoring += clock()-begin
    return ids, dict(training_ns=training, rank_ns=scoring, errors=predictions)


def ranked_ids(scores):
    return np.lexsort((np.random.default_rng(115001).permutation(len(scores)), -scores))


def shuffled(seed, order, size):
    # Uniformly permute the full set, then remove the priority IDs stably.
    ids = np.random.default_rng(201841 + seed).permutation(len(order))
    if not size:
        return ids
    keep = np.ones(len(order), bool)
    keep[order[:size]] = False
    return np.concatenate((order[:size], ids[keep[ids]]))


def tables(target, spec):
    a = spec["census"]
    if not (0 <= a < spec["lengths"][0] and spec["lengths"][-1] < N
            and sorted(set(spec["lengths"])) == spec["lengths"]
            and min(spec["spends"]) > 0 and sum(spec["spends"]) <= 10):
        raise ValueError("Invalid policy")
    return [(n, cutoffs(N-a, n-a, N-target, spend))
            for n, spend in zip(spec["lengths"], spec["spends"], strict=True)]


def screen(model, panel, target, spec, bounds):
    if spec is None:
        return [errors(model, panel, 0, N)], False
    a, allowed = spec["census"], N-target
    pieces = []
    start = seen = 0
    for length, cutoff in bounds:
        part = errors(model, panel, start, length)
        pieces.append(part)
        if not start:
            c = int(part[:a].sum())
        start = length
        seen += int(part.sum())
        x = seen-c
        if c > allowed or x >= cutoff[allowed-c]:
            return pieces, True
        if spec["abandon"] and x*(N-a) <= min(allowed-c, N-a)*(length-a):
            break
    pieces.append(errors(model, panel, start, N))
    return pieces, False


def attempt(task, seed, train, panel, rank, start, target, spec, bounds, complete=False):
    # No dropout, batch normalization or random training-time operations.
    begin = clock()
    if spec is not None:
        ids = torch.from_numpy(shuffled(seed, rank, spec["census"]))
        panel = tuple(x.index_select(0, ids) for x in panel)
    model, opt = make_net(task, seed)
    idx = batches(seed, len(train[0]), STEPS[-1])
    setup = clock()-begin
    stop = None
    elapsed = None
    raw = []
    last = clock()
    for i, batch in enumerate(idx, 1):
        update(model, opt, train, batch)
        if i < start or i not in STEPS:
            continue
        at = clock()
        pieces, rejected = screen(model, panel, target, spec, bounds)
        success = not rejected and sum(int(b.sum()) for b in pieces) <= N-target
        end = clock()
        raw.append((i, at-last, end-at, rejected, pieces))
        if (success or i == STEPS[-1]) and elapsed is None:
            elapsed = end-begin
            stop = i if success else None
            if not complete:
                break
        last = clock()
    if elapsed is None:
        raise ValueError("Incomplete attempt")
    full_ns = end-begin
    checks = [dict(step=i, train_ns=t, check_ns=q, rejected=failed,
                   lengths=[len(b) for b in parts], errors=pack(np.concatenate(parts)))
              for i,t,q,failed,parts in raw]
    return dict(seed=seed, task=task, setup_ns=setup, wall_ns=elapsed, through_ns=full_ns,
                hit=stop, checks=checks), model


def tariff(net, panel):
    # A measured price includes a contiguous forward, finite check and bit count.
    rng = np.random.default_rng(118831)
    sizes = list(range(1024, N+1, 1024))
    prices = {n: [] for n in sizes}
    for r in range(15):
        for n in rng.permutation(sizes).tolist():
            t = clock()
            int(errors(net, panel, 0, n).sum())
            d = clock()-t
            if r >= 3:
                prices[n].append(d)
    return prices


def warm(task):
    net, opt = make_net(task, 411010)
    data = (torch.zeros((256,784)), torch.arange(256) % 10)
    for _ in range(4):
        update(net, opt, data, torch.arange(128))
    int(errors(net, data, 0, 256).sum())


def develop(task, data, out):
    train, panel = data
    rank, rank_info = priority(task, train, panel)
    save(out/f"{task}-rank.json", rank_info)
    runs = []
    with (out/f"{task}-dev.jsonl").open("x") as log:
        for seed in range(81100, 81112):
            row, net = attempt(task, seed, train, panel, rank, STEPS[0], N, None, None, complete=True)
            row.update(load=os.getloadavg(), utc=now())
            emit(log, row)
            runs.append(row)
            print(task, seed, flush=True)
    prices = tariff(net, panel)
    save(out/f"{task}-prices.json", prices)
    cost = {n: float(np.mean(ts)) for n,ts in prices.items()}
    traces = np.array([[unpack(q["errors"]) for q in row["checks"]] for row in runs])
    correct = N - traces.sum(axis=2)
    target = int(np.median(correct[:,STEPS.index(320)]))
    start = max(0, int(np.where(correct >= target)[1].min())-1)
    bits = []
    totals = []
    hits = 0
    for i, row in enumerate(runs):
        hit = np.flatnonzero(correct[i,start:]>=target)
        hits += bool(len(hit))
        end = start+int(hit[0]) if len(hit) else len(STEPS)-1
        bits.extend(traces[i,start:end+1])
        totals.append(row["setup_ns"]+sum(q["train_ns"] for q in row["checks"][:end+1]))
    model_start = clock()
    policy = fit(np.array(bits), rank, target, cost, 195501)
    model_ns = clock()-model_start
    predictions = {"full": cost[N]}
    predictions.update({k: spec["predicted_ns"] for k,spec in policy.items()})
    unit = {a:(float(sum(totals))+len(bits)*price)/hits for a,price in predictions.items()}
    return dict(target=target, start=STEPS[start], hits=hits, checks=len(bits), policy=policy,
                fit_ns=model_ns, forecast_ns_per_hit=unit,
                forecast_saving={a:100*(1-v/unit["full"]) for a,v in unit.items()})


def run_order(task):
    rng = np.random.default_rng(991481+TASKS.index(task))
    result = {}
    for block in range(4):
        perm = rng.permutation(ARMS)
        for i, shift in enumerate(rng.permutation(5)):
            result[82100+5*block+i] = np.roll(perm, shift).tolist()
    return result


def collect(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out = args.out
    if out.exists():
        raise FileExistsError("Existing phase. Preserve all previous results.")
    if args.phase == "measure":
        blob = args.freeze.read_bytes()
        if digest(blob) != args.anchor:
            raise ValueError("Frozen forecast hash mismatch")
        plan = json.loads(blob)
        if plan["signature"] != signature():
            raise RuntimeError("Inputs or environment changed")
        for file, sha in plan["inputs"].items():
            if digest((args.freeze.parent/file).read_bytes()) != sha:
                raise RuntimeError("Modified development file")
    out.mkdir(parents=True, exist_ok=False)
    save(out/"session.json", dict(phase=args.phase, anchor=args.anchor, utc=now(),
                                  signature=signature(), load=os.getloadavg()))
    results, panels, ranks, rules = {}, {}, {}, {}
    for task in TASKS:
        warm(task)
        data = load_task(getattr(args, task), task, args.phase == "measure")
        if args.phase == "develop":
            results[task] = develop(task, data, out)
        else:
            rank, info = priority(task, *data)
            save(out/f"{task}-rank.json", info)
            settings = plan["tasks"][task]
            for arm,spec in settings["policy"].items():
                rules[task,arm] = tables(settings["target"], spec)
            ranks[task] = rank
            panels[task] = data
    if args.phase == "develop":
        hashes = {f.name:digest(f.read_bytes()) for f in out.iterdir() if f.is_file()}
        save(out/"freeze.json", dict(tasks=results, signature=signature(), utc=now(), inputs=hashes))
        print("Freeze", digest((out/"freeze.json").read_bytes()))
        return
    with (out/"attempts.jsonl").open("x") as log:
        for seed in range(82100,82120):
            for task in (TASKS if seed%2 == 0 else TASKS[::-1]):
                settings = plan["tasks"][task]
                for arm in run_order(task)[seed]:
                    row,_ = attempt(task, seed, *panels[task], ranks[task], settings["start"],
                                    settings["target"], settings["policy"].get(arm),
                                    rules.get((task,arm)), complete=arm=="full")
                    row.update(arm=arm, load=os.getloadavg(), utc=now())
                    emit(log,row)
                    print(task, seed, arm, row["hit"], flush=True)
    save(out/"done.json", dict(utc=now(), log_sha256=digest((out/"attempts.jsonl").read_bytes())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "measure"))
    parser.add_argument("--digits", type=Path, required=True)
    parser.add_argument("--fashion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--anchor")
    args = parser.parse_args()
    if args.phase == "measure" and not (args.freeze and args.anchor):
        parser.error("Measurement requires --freeze and --anchor")
    collect(args)
