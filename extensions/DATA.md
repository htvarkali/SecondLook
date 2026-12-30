# Image data for the extension

Run from the repository root with Python 3.12 and the [project dependencies](../requirements.txt). Digits ships with scikit-learn. The first command below uses `curl` over HTTPS to fetch the two Fashion-MNIST training files from [Zalando's pinned repository](https://github.com/zalandoresearch/fashion-mnist/tree/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion). No official Fashion-MNIST test files are used.

```sh
python extensions/datasets_local.py fetch
PYTHONPATH=extensions python -m unittest discover -s extensions -p 'test_datasets.py' -v
```

The cache lives in `.study/data/`, which Git ignores. The fetch command verifies SHA-256 before installing either file. It reuses verified files. If an existing file fails verification, remove only that corrupted cache entry and rerun the fetch command. The [loader](datasets_local.py) always works offline and checks both compressed files before parsing their contents. The Fashion integration test skips only when both files are absent.

## Fixed splits

Use `from datasets_local import load_data` with `PYTHONPATH=extensions`. Calling `load_data("digits")` or `load_data("fashion")` returns `(xtrain, ytrain, xval, yval)`. The optional `root` argument names a local directory containing the two Fashion files. Input arrays use NCHW order, one channel and float32 values in [0, 1]. Targets are one-dimensional int64 arrays with classes 0 through 9.

| Name | Training | Progress validation | Image size | Fixed divisor |
|---|---:|---:|---:|---:|
| digits | 1,437 | 360 | 8 × 8 | 16 |
| fashion | 10,000 | 2,000 | 28 × 28 | 255 |

Both splits use [scikit-learn's train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html) on the original row indices, stratified by class with `random_state=20261230`. Digits reserves 20% for validation, rounded up to 360. Fashion samples 1,000 training and 200 validation examples per class without replacement from the 60,000 training rows. The other 48,000 rows remain unused.

Pixel division uses the known scale for each dataset. No preprocessing statistics are estimated and there is no augmentation. Validation measures training progress and may affect stopping. It cannot serve as an independent test of final accuracy. The [tests](test_datasets.py) pin the contents and order of each transformed split, check class counts and reject identical images across the train and validation partitions.

## Sources and verification

**Digits.** E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), UCI Machine Learning Repository, 1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [scikit-learn copy](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) consists of the original UCI test partition. This project splits that copy internally and makes no claim about the original UCI benchmark. The transformations are the split, channel axis and scaling described above.

**Fashion-MNIST.** Han Xiao, Kashif Rasul and Roland Vollgraf, [Fashion-MNIST](https://arxiv.org/abs/1708.07747), 2017. Zalando SE publishes the repository under the [MIT license](https://github.com/zalandoresearch/fashion-mnist/blob/b2617bb6d3ffa2e429640350f613e3291e10b141/LICENSE). The compressed-file hashes agree with the [TensorFlow Datasets checksum manifest](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/fashion_mnist.txt).

| Training file | SHA-256 |
|---|---|
| `train-images-idx3-ubyte.gz` | `3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84` |
| `train-labels-idx1-ubyte.gz` | `a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845` |

The study uses only the first 320 validation indices in each fixed split for monitoring. The remaining 40 Digits and 1,680 Fashion examples form a small secondary panel for evaluation only. The loader accepts validation_limit=320 for development. Unit tests check input integrity for the whole split without scoring a model.
