# USPS and gas sensor panels

Data sources are the [LIBSVM USPS distribution](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps) and A. Vergara (2012), [Gas Sensor Array Drift Dataset](https://doi.org/10.24432/C5RP6W), UCI Machine Learning Repository. The [UCI entry](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) lists CC BY 4.0 in its license field and refers to research use only in the dataset description. This study uses it for research. The repository contains no copies of these datasets.

Keep the following files in a separate data directory. [The loader](data9.py) downloads a missing file only when required, verifies the SHA-256 digest before parsing, and leaves a mismatched local file untouched.

| File | SHA-256 of the compressed file |
| --- | --- |
| [usps.bz2](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2) | `3771e9dd6ba685185f89867b6e249233dd74652389f263963b3b741e994b034f` |
| [usps.t.bz2](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2) | `a9c0164e797d60142a50604917f0baa604f326e9a689698763793fa5d12ffc4e` |
| [gas.zip](https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip) | `91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4` |

| Dataset | Training | Development | Evaluation | Classes | Raw width | Padded width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| USPS | 5,284 | 2,007 | 2,007 | 10 | 256 | 264 |
| Gas | 9,546 | 764 | 3,600 | 6 | 128 | 136 |

**USPS.** Permute the 7,291 training indices with NumPy PCG64 seeded at 91000. Reserve the first 2,007 indices for development. Restore file order separately in each partition. In both phases train on the remaining 5,284 rows. Only the test phase opens the official test file. Use pixel values as supplied before quantization.

**Gas.** Concatenate batches 1 through 7 in numerical order for training. Use batches 8 and 9 together for development and batch 10 for evaluation. Preserve file order within each batch. The development phase hashes the complete ZIP but never opens the batch 10 member. Standardize each column using the training mean and population standard deviation, then divide by two. Substitute one for any zero standard deviation. No panel observations enter these statistics.

**Both datasets.** Read feature values and compute transforms in float64. Apply `rint(clip(x, -1, 1) * 7)` with ties to even. Append a constant 4 and pad to a multiple of eight columns with zeros. For either panel, start from file order and permute features and labels together with a fresh PCG64 seeded at 91001. Training order remains unchanged. The call `data9.load(path, name, phase)` takes the data directory, `usps` or `gas`, and `dev` or `test`. It returns training features, training labels, panel features and panel labels, with contiguous float32 features and zero-based int32 labels.

Run `python3 -B -m unittest -v test_data9` from this directory. All fixtures are synthetic, including the test-phase checks.
