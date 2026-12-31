"""Synthetic checks. No downloads, real images or fitted models."""
from hashlib import sha256
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import features as f


class Inventory:
    def __init__(self):
        self.ids = [f'n{j:08d}' for j in range(200)]
        self.reads = []

    def read(self, name):
        self.reads.append(name)
        if name.endswith('/wnids.txt'):
            return '\n'.join(reversed(self.ids)).encode('ascii')
        if name.endswith('/val_annotations.txt'):
            return '\n'.join(f'val_{i}.JPEG\t{self.ids[i%200]}\t0\t0\t63\t63'
                             for i in range(10000)).encode('ascii')
        raise AssertionError('Inventory may not decode images')


class FeatureTests(unittest.TestCase):
    def test_inventory_isolation(self):
        archive = Inventory()
        dev, _ = f.tiny(archive, 'develop')
        self.assertEqual(archive.reads, ['tiny-imagenet-200/wnids.txt'])
        self.assertEqual(dev, f.tiny(archive, 'develop')[0])
        self.assertFalse(set(dev['train']) & set(dev['dev']))
        test, _ = f.tiny(archive, 'evaluate')
        self.assertEqual(list(test), ['test'])
        self.assertEqual(list(dev), ['train', 'dev'])
        for label, count, source in [('train', 30, dev), ('dev', 10, dev), ('test', 40, test)]:
            rows = source[label]
            self.assertEqual(len(set(rows)), 200*count)
            np.testing.assert_array_equal([y for y, _ in rows], np.repeat(np.arange(200), count))
            folder = '/val/' if label == 'test' else '/train/'
            self.assertTrue(all(folder in row for _, row in rows))

    def test_wrong_digest_blocks_deserialization(self):
        stream = BytesIO(b'synthetic data')
        with self.assertRaises(ValueError):
            f.verify(stream, '0'*64)
        stream.seek(0)
        f.verify(stream, sha256(stream.getvalue()).hexdigest())
        self.assertEqual(stream.tell(), 0)
        with patch.object(f.torch, 'load') as mock, patch.object(f.Path, 'open', return_value=stream):
            with self.assertRaises(ValueError):
                f.frozen(f.Path('.'), 18, 'cpu')
            mock.assert_not_called()

    def test_preprocessing(self):
        pixel = Image.new('L', (64, 64), 128)
        generator = lambda _: f.resized(pixel)
        self.assertEqual(generator(None).shape, (112, 112, 3))
        with torch.inference_mode():
            model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
            x, y = f.encode(model, generator, [(0, 1), (0, 0), (1, 2)], 2, 'cpu')
        ref = (128/255-np.array([.485, .456, .406]))/np.array([.229, .224, .225])
        np.testing.assert_allclose(x, np.tile(ref, (3, 1)), atol=1e-6)
        np.testing.assert_array_equal(y, [0, 0, 1])
        self.assertEqual((x.dtype, y.dtype), (np.float32, np.int32))

    def test_residual_backbones(self):
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(90210)
            for depth, width, params in ((18, 512, 11176512), (50, 2048, 23508032)):
                model = f.Encoder(depth).eval()
                self.assertEqual(sum(p.numel() for p in model.parameters()), params)
                features = model(torch.rand((2, 3, f.SIDE, f.SIDE)))
                self.assertEqual(tuple(features.shape), (2, width))
                self.assertTrue(torch.isfinite(features).all())
                self.assertTrue((features >= 0).all())


if __name__ == '__main__':
    unittest.main()
