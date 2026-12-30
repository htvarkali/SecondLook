# Image data

## Tiny ImageNet 200

Use the [Stanford CS231n Tiny ImageNet archive](https://cs231n.stanford.edu/tiny-imagenet-200.zip), derived from [Deng et al., ImageNet, CVPR 2009](https://ieeexplore.ieee.org/document/5206848). Keep it outside the repository. From the loader directory, set `DATA` to an existing local data directory and run the following commands with NumPy and Pillow installed.

```sh
curl --fail --location --proto '=https' --output "$DATA/tiny-imagenet-200.zip" https://cs231n.stanford.edu/tiny-imagenet-200.zip
python -c 'import sys, tiny_images as d; x,y = d.load(sys.argv[1]); print(x.shape, y.shape)' "$DATA"
python -m unittest -q test_tiny_images
```

The loader requires an unmodified 248,100,043-byte ZIP and checks SHA-256 before parsing. This matches the checksum recorded in an [archived TensorFlow Datasets contribution](https://github.com/tensorflow/datasets/pull/928/files/d051dad9e84ed51397a0cc718df29e299a40031c). The downloaded archive also matched [Shanghai Jiao Tong University’s MD5 record](https://scidata.sjtu.edu.cn/records/swpcp-01e87). A missing, truncated or altered archive fails closed. For a mismatch, redownload from Stanford and verify provenance before changing any expected checksum.

Only `wnids.txt` and selected training JPEGs are decoded. The official validation and test entries remain unopened. Sort the 200 WordNet IDs lexicographically for labels 0–199. Verify all 500 training filenames per class, then take the first 120 per class in lexicographic order, beginning with suffixes `_0`, `_1`, `_10`, `_100`. Convert each 64 × 64 JPEG to RGB and resize to 32 × 32 with Pillow bilinear interpolation. No crops, augmentation or normalization occur in the loader. This deterministic subset differs from the full-resolution benchmark.

Local verification with Pillow 13.0.0 and libjpeg-turbo 3.2.0 found 23,585 RGB and 415 grayscale inputs. Pixel digests may vary with decoder versions. Array digests use C order and little-endian labels.

| Object | Shape and type | SHA-256 |
|---|---|---|
| Original ZIP | 248,100,043 bytes | `6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821` |
| RGB pixels | (24000, 3, 32, 32) uint8 | `0a67b99d5c851535aea4cc08061df262ef7b2b869cafdfd061ac2d6399aff456` |
| Labels | (24000,) int64 | `07359705845915ce6fe7a3a3b3c496e5ffcc7b2411cd48f7b7831b11251b77c9` |

## Noisy CIFAR-100

The [official Toronto binary release](https://www.cs.toronto.edu/~kriz/cifar.html) is the same one used by the earlier [image study](../crossings/README.md). Supply the directory containing `cifar-100-binary.tar.gz` separately. The shared loader checks the full archive digest and reads only the training member. The noise and split are defined in [the new protocol](PROTOCOL.md).
