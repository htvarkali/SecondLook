"""Offline class-balanced, frozen ResNet descriptors for the validation study.

Image layouts: https://www.cs.toronto.edu/~kriz/cifar.html and
https://cs231n.stanford.edu/tiny-imagenet-200.zip. Official ImageNet weights:
https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html
The 112-pixel crop-free transform is specific to this study.
"""
import argparse
from contextlib import ExitStack
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch
from torch import nn


SIDE = 112
ARCHIVES = {
    'cifar100': '58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec',
    'tiny': '6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821',
}
# Files fetched separately from https://download.pytorch.org/models/
WEIGHTS = {
    18: ('resnet18-f37072fd.pth', 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'),
    50: ('resnet50-11ad3fa6.pth', '11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca'),
}
SEEDS = {'develop': 71077, 'evaluate': 71078}


def verify(stream, expected):
    if file_digest(stream, 'sha256').hexdigest() != expected:
        raise ValueError('File differs from the pinned SHA-256 digest')
    stream.seek(0)


def conv(inputs, outputs, kernel, stride=1):
    return nn.Conv2d(inputs, outputs, kernel, stride, kernel//2, bias=False)


class Residual(nn.Module):
    """A two-convolution block or a three-convolution bottleneck."""
    def __init__(self, inputs, width, stride, bottleneck):
        super().__init__()
        self.conv1 = conv(inputs, width, 1 if bottleneck else 3, 1 if bottleneck else stride)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = conv(width, width, 3, stride if bottleneck else 1)
        self.bn2 = nn.BatchNorm2d(width)
        outputs = width * (4 if bottleneck else 1)
        self.conv3 = None
        if bottleneck:
            self.conv3 = conv(width, outputs, 1)
            self.bn3 = nn.BatchNorm2d(outputs)
        self.downsample = nn.Identity()
        if inputs != outputs or stride != 1:
            self.downsample = nn.Sequential(conv(inputs, outputs, 1, stride), nn.BatchNorm2d(outputs))

    def forward(self, x):
        h = self.bn1(self.conv1(x)).relu()
        h = self.bn2(self.conv2(h))
        if self.conv3 is not None:
            h = self.bn3(self.conv3(h.relu()))
        return (h + self.downsample(x)).relu()


class Encoder(nn.Module):
    def __init__(self, depth):
        super().__init__()
        stages = {18: (2, 2, 2, 2), 50: (3, 4, 6, 3)}[depth]
        self.conv1 = conv(3, 64, 7, 2)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(3, 2, 1)
        channels = 64
        for i, blocks in enumerate(stages):
            layers = []
            width = 64 * (2**i)
            for j in range(blocks):
                stride = 2 if i > 0 and j == 0 else 1
                layers.append(Residual(channels, width, stride, depth == 50))
                channels = width * (4 if depth == 50 else 1)
            self.add_module(f'layer{i+1}', nn.Sequential(*layers))

    def forward(self, x):
        x = self.pool(self.bn1(self.conv1(x)).relu())
        x = self.layer2(self.layer1(x))
        x = self.layer4(self.layer3(x))
        return x.mean(dim=(2, 3))


def frozen(weights_dir, depth, device):
    name, expected = WEIGHTS[depth]
    with (weights_dir/name).open('rb') as stream:
        verify(stream, expected)
        state = torch.load(stream, map_location='cpu', weights_only=True)
    for key in ('fc.weight', 'fc.bias'):
        del state[key]
    model = Encoder(depth)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device=device, memory_format=torch.channels_last)


def stratified(groups, phase):
    rng = np.random.Generator(np.random.PCG64(SEEDS[phase]))
    if any(len(g) < 40 for g in groups):
        raise ValueError('Too few examples')
    selected = [rng.permutation(len(g))[:40] for g in groups]
    slices = {'train': slice(30), 'dev': slice(30, 40)} if phase == 'develop' else {'test': slice(40)}
    return {key: [(label, group[j]) for label, (group, order) in enumerate(zip(groups, selected))
                  for j in order[take]] for key, take in slices.items()}


def resized(image):
    return np.asarray(image.convert('RGB').resize((SIDE, SIDE), Image.Resampling.BILINEAR))


def cifar(stream, phase):
    name = 'train' if phase == 'develop' else 'test'
    with tarfile.open(fileobj=stream, mode='r|gz') as source:
        for member in source:
            if member.name == f'cifar-100-binary/{name}.bin':
                payload = source.extractfile(member).read()
                break
        else:
            raise ValueError('Missing CIFAR member')
    size = 50000 if phase == 'develop' else 10000
    records = np.frombuffer(payload, dtype=np.uint8).reshape(size, 3074)
    groups = [np.flatnonzero(records[:, 1] == label).tolist() for label in range(100)]
    if not all(len(g) == size//100 for g in groups):
        raise ValueError('Incorrect CIFAR class counts')

    def fetch(index):
        pixels = records[index, 2:].reshape(3, 32, 32).transpose(1, 2, 0)
        return resized(Image.fromarray(pixels))

    return stratified(groups, phase), fetch


def tiny(source, phase):
    base = 'tiny-imagenet-200'
    ids = sorted(source.read(f'{base}/wnids.txt').decode('ascii').splitlines())
    if len(set(ids)) != 200 or len(ids) != 200:
        raise ValueError('Incorrect Tiny ImageNet class list')
    if phase == 'develop':
        groups = [[f'{base}/train/{s}/images/{s}_{i}.JPEG' for i in range(500)] for s in ids]
    else:
        groups_by_id = {s: [] for s in ids}
        rows = source.read(f'{base}/val/val_annotations.txt').decode('ascii').splitlines()
        for row in rows:
            file, label = row.split()[:2]
            groups_by_id[label].append(f'{base}/val/images/{file}')
        groups = [sorted(groups_by_id[s]) for s in ids]
        if not all(len(g) == 50 for g in groups) or len(set().union(*groups)) != 10000:
            raise ValueError('Incorrect Tiny ImageNet validation inventory')

    def fetch(name):
        with Image.open(BytesIO(source.read(name)), formats=['JPEG']) as im:
            if im.size != (64, 64):
                raise ValueError('Incorrect Tiny ImageNet dimensions')
            return resized(im)

    return stratified(groups, phase), fetch


@torch.inference_mode()
def encode(model, fetch, records, batch, device):
    if batch < 1 or not records:
        raise ValueError('Need positive batch size and nonempty panel')
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)
    sd = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)
    chunks = []
    for lo in range(0, len(records), batch):
        pixels = np.stack([fetch(r) for _, r in records[lo:lo+batch]])
        x = (torch.from_numpy(pixels).float()/255.0 - mean)/sd
        chunks.append(model(x.permute(0, 3, 1, 2).to(device)).cpu().numpy())
    features = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite descriptors')
    labels = np.asarray([label for label, _ in records], dtype=np.int32)
    return features, labels


def extract(phase, dataset, depth, archive, weights_dir, output, device='mps', batch=128):
    if output.exists() or output.suffix != '.npz':
        raise ValueError('Choose a fresh output path ending in .npz')
    start = perf_counter_ns()
    model = frozen(weights_dir, depth, device)
    loaded = perf_counter_ns()
    meta = dict(phase=phase, dataset=dataset, depth=depth, device=device, batch=batch,
                torch=str(torch.__version__), numpy=np.__version__, pillow=pillow_version,
                weights_sha256=WEIGHTS[depth][1], archive_sha256=ARCHIVES[dataset],
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                side=SIDE, seed=SEEDS[phase], load_ns=loaded-start, groups={})
    arrays = {}
    with ExitStack() as resources:
        stream = resources.enter_context(archive.open('rb'))
        verify(stream, ARCHIVES[dataset])
        if dataset == 'tiny':
            source = resources.enter_context(ZipFile(stream))
            selections, fetch = tiny(source, phase)
        else:
            selections, fetch = cifar(stream, phase)
        prepared = perf_counter_ns()
        meta['inventory_ns'] = prepared-loaded
        for name, rows in selections.items():
            before = perf_counter_ns()
            x, y = encode(model, fetch, rows, batch, device)
            elapsed = perf_counter_ns()-before
            arrays[name+'_x'], arrays[name+'_y'] = x, y
            meta['groups'][name] = dict(
                examples=len(y), dim=x.shape[1], encode_ns=elapsed,
                selection_sha256=sha256(json.dumps(rows).encode('ascii')).hexdigest(),
                x_sha256=sha256(x.tobytes()).hexdigest(), y_sha256=sha256(y.tobytes()).hexdigest())
    meta['total_ns'] = perf_counter_ns()-start
    with output.open('xb') as destination:
        np.savez(destination, **arrays, meta=json.dumps(meta, sort_keys=True))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=SEEDS)
    parser.add_argument('dataset', choices=ARCHIVES)
    parser.add_argument('depth', type=int, choices=WEIGHTS)
    parser.add_argument('archive', type=Path)
    parser.add_argument('weights_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=['mps', 'cpu'], default='mps')
    parser.add_argument('--batch', type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(extract(**vars(args)), sort_keys=True))


if __name__ == '__main__':
    main()
