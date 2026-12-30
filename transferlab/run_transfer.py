"""Collect complete CIFAR-10 development trajectories and forced validation costs."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns as clock

import images
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (931000, 931001, 931002)
STEPS = tuple(range(300, 1201, 100))
SPARSE = STEPS[1::2]
N, TARGET, LOOK = 6000, 3300, 1536
BATCH = 128
MODES = ("direct", "eager_reject", "eager_complete", "deferred_reject", "deferred_complete")


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def split(y):
    if y.shape != (50000,) or not np.array_equal(np.bincount(y), [5000] * 10):
        raise ValueError("Unexpected CIFAR-10 labels")
    generator = rng(70261)
    ids = np.stack([generator.permutation(np.flatnonzero(y == j)) for j in range(10)])
    parts = np.split(ids, [1840, 3640, 4240, 4340, 4940], axis=1)
    return tuple(part.reshape(-1) for part in parts[1:4])


def prepare(folder, device):
    x, y = images.load("cifar10", folder)
    parts = split(y)

    def tensors(ids):
        data = torch.from_numpy(x[ids]).float().div_(127.5).sub_(1)
        return data.to(device), torch.from_numpy(y[ids]).to(device)

    hashes = {
        name: digest(ids.astype("<i8").tobytes())
        for name, ids in zip(("train", "panel", "secondary"), parts, strict=True)
    }
    return tuple(tensors(ids) for ids in parts), hashes


def network():
    layers = []
    channels = 3
    for width in (32, 64, 128):
        for _ in range(2):
            layers.extend((
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
            ))
            channels = width
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers, nn.AvgPool2d(4), nn.Flatten(), nn.Linear(128, 10))


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def modes(seed, step):
    # Williams design for five treatments. Each pair contains a row and its reverse.
    pair, reverse = divmod(STEPS.index(step), 2)
    offset = (pair + seed) % 5
    row = [MODES[(i + offset) % 5] for i in (0, 1, 4, 2, 3)]
    return row[::-1] if reverse else row


def permutation(seed, step):
    return rng(seed + step * 10000).permutation(N)


def gather(panel, order):
    ids = torch.from_numpy(order).to(panel[0].device)
    return tuple(t.index_select(0, ids) for t in panel)


def score(net, panel):
    """One transfer of all FP32 logits and labels per stage, checked on host."""
    x, y = panel
    logits = torch.cat([net(batch) for batch in x.split(512)])
    values = torch.cat((logits, y[:, None].float()), dim=1).cpu().numpy()
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite validation output")
    return values[:, :-1].argmax(axis=1) == values[:, -1]


def packed(bits):
    return np.packbits(bits, bitorder="big").tobytes().hex()


@torch.inference_mode()
def measure(net, panel, mode, seed, step, device):
    sync(device)
    start = clock()
    net.eval()
    if mode == "direct":
        bits = score(net, panel)
        count = int(bits.sum())
    else:
        order = permutation(seed, step)
        eager = mode.startswith("eager_")
        data = gather(panel, order if eager else order[:LOOK])
        bits = score(net, tuple(t[:LOOK] for t in data))
        count = int(bits.sum())
        if mode.endswith("_complete"):
            rest = tuple(t[LOOK:] for t in data) if eager else gather(panel, order[LOOK:])
            tail = score(net, rest)
            count += int(tail.sum())
            bits = np.concatenate((bits, tail))
    record = dict(mode=mode, count=count, bits=packed(bits))
    sync(device)
    record["ns"] = clock() - start
    return record


def verify_paths(paths, seed, step):
    if [p["mode"] for p in paths] != modes(seed, step):
        raise ValueError("Wrong path order")
    direct = next(p for p in paths if p["mode"] == "direct")
    reference = np.unpackbits(np.frombuffer(bytes.fromhex(direct["bits"]), np.uint8))
    if len(reference) != N:
        raise ValueError("Incomplete full panel")
    shuffled = reference[permutation(seed, step)]
    for p in paths:
        mode = p["mode"]
        expected = reference if mode == "direct" else shuffled
        if mode.endswith("_reject"):
            expected = expected[:LOOK]
        if p["bits"] != packed(expected) or p["count"] != int(expected.sum()):
            raise ArithmeticError(f"Correctness mismatch at {seed}/{step}/{mode}")
    return direct


def attempt(seed, data, device, *, warm=False):
    (x, y), panel, secondary = data
    steps = STEPS[:1] if warm else STEPS
    total = BATCH * (1 if warm else steps[-1])
    sync(device)
    start = clock()
    torch.manual_seed(seed)
    net = network().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    generator = rng(seed)
    orders = [generator.permutation(len(y)) for _ in range((total + len(y) - 1) // len(y))]
    batches = torch.from_numpy(np.concatenate(orders)[:total].reshape(-1, BATCH)).to(device)
    sync(device)
    setup_ns = clock() - start
    checks = []
    previous = 0
    for step in steps:
        tick = clock()
        net.train()
        losses = []
        for idx in batches[previous : 1 if warm else step]:
            opt.zero_grad(set_to_none=True)
            logits = net(x.index_select(0, idx))
            loss = nn.functional.cross_entropy(logits, y.index_select(0, idx))
            losses.append(loss.detach())
            loss.backward()
            opt.step()
        if not np.isfinite(torch.stack(losses).cpu().numpy()).all():
            raise ArithmeticError(f"Nonfinite training loss at {seed}/{step}")
        sync(device)
        update_ns = clock() - tick
        paths = [measure(net, panel, m, seed, step, device) for m in modes(seed, step)]
        direct = verify_paths(paths, seed, step)
        held = measure(net, secondary, "direct", seed, step, device)
        checks.append(dict(
            step=step, update_ns=update_ns, paths=paths,
            count=direct["count"], bits=direct["bits"],
            secondary=held["count"], secondary_bits=held["bits"], secondary_ns=held["ns"],
        ))
        previous = step
    for tensor in net.state_dict().values():
        if not np.isfinite(tensor.cpu().numpy()).all():
            raise ArithmeticError(f"Nonfinite model state at {seed}")
    sync(device)
    return dict(seed=seed, setup_ns=setup_ns, checks=checks, wall_ns=clock() - start)


def warmup(device):
    torch.manual_seed(730079)
    data = tuple((torch.randn(n, 3, 32, 32).to(device), (torch.arange(n) % 10).to(device))
                 for n in (BATCH, N, 1000))
    attempt(730080, data, device, warm=True)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def sources(freeze):
    if not re.fullmatch("[a-f0-9]{40}", freeze):
        raise ValueError("Expected an approved full Git commit ID")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    if git("rev-parse", "HEAD").decode().strip() != freeze:
        raise ValueError("Wrong checkout for approved revision")
    if Path(images.__file__).resolve() != ROOT / "crossings/images.py":
        raise ValueError("Unexpected image loader")
    names = git("ls-tree", "-r", "--name-only", freeze, "--", "transferlab").decode().splitlines()
    names = {p for p in names if p.endswith((".py", ".md"))}
    names.update({"crossings/images.py", "synthesis/frontier.py", "transferlab/analyze.py"})
    if not {"transferlab/run_transfer.py", "transferlab/PROTOCOL.md"} <= names:
        raise ValueError("Missing frozen runner or protocol")
    result = {}
    for name in sorted(names):
        path = ROOT / name
        if path.is_symlink() or path.read_bytes() != git("show", f"{freeze}:{name}"):
            raise ValueError("Source drift in " + name)
        result[name] = digest(path.read_bytes())
    return result


def write(stream, obj):
    print(json.dumps(obj, sort_keys=True, allow_nan=False), file=stream, flush=True)
    os.fsync(stream.fileno())


def hardware(device):
    info = {"machine": platform.machine(), "cpu": platform.processor(), "threads": os.cpu_count()}
    if platform.system() == "Darwin":
        for key in ("machdep.cpu.brand_string", "hw.memsize", "hw.model"):
            info[key] = subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    if device == "mps":
        info.update(name=torch.backends.mps.get_name(), cores=torch.backends.mps.get_core_count())
    elif device == "cuda":
        props = torch.cuda.get_device_properties(0)
        info.update(name=props.name, memory=props.total_memory, cuda=torch.version.cuda,
                    capability=torch.cuda.get_device_capability(), cudnn=torch.backends.cudnn.version())
    else:
        info["name"] = info.get("machdep.cpu.brand_string", info["cpu"] or info["machine"])
    return info


def collect(args):
    device = args.device
    if device == "mps" and (
        not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        raise RuntimeError("Native MPS required with fallback explicitly disabled")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(1)
    approved = sources(args.freeze)
    tags = hardware(device)
    args.out.mkdir(exist_ok=False)
    start = clock()
    utc = datetime.now(UTC).isoformat()
    warmup(device)
    warmed = clock()
    data, splits = prepare(args.cifar, device)
    sync(device)
    loaded = clock()
    log = args.out / "attempts.jsonl"
    with log.open("x") as stream:
        for seed in SEEDS:
            sources(args.freeze)
            print("begin", seed, flush=True)
            write(stream, attempt(seed, data, device))
            sources(args.freeze)
            print("end", seed, flush=True)
    versions = dict(torch=str(torch.__version__), numpy=np.__version__, python=platform.python_version(),
                    system=platform.platform(), threads=torch.get_num_threads())
    session = dict(count=len(SEEDS), sha256=digest(log.read_bytes()), freeze=args.freeze,
                   device=device, device_name=tags["name"], hardware=tags, versions=versions, utc=utc, splits=splits,
                   elapsed_ns=clock() - start, warm_ns=warmed - start, load_ns=loaded - warmed,
                   sources=approved)
    with (args.out / "session.json").open("x") as stream:
        write(stream, session)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cifar", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--freeze", required=True, help="Full Git ID of approved development design")
    collect(parser.parse_args())
