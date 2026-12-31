# Data for the network experiment

Both datasets come from the UCI Machine Learning Repository. UCI lists both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

* J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto and X. Parra (2013), [Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). [DOI 10.24432/C54S4K](https://doi.org/10.24432/C54S4K) · [har.zip](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip)
* R. Cole and M. Fanty (1991), [ISOLET](https://archive.ics.uci.edu/dataset/54/isolet). [DOI 10.24432/C51G69](https://doi.org/10.24432/C51G69) · [isolet.zip](https://archive.ics.uci.edu/static/public/54/isolet.zip)

Keep the original ZIPs in a data directory outside the checkout. [panel8.py](panel8.py) downloads missing files from UCI and verifies each SHA-256 against the same pins as [recorded.py](../sequential/recorded.py). It rejects a mismatched file and leaves existing files intact. Python and NumPy suffice, including for the Unix `.Z` files. Run `python -m unittest test_panel8` offline from this directory.

| Dataset | Retained training | Development | Official test | Input width |
| --- | ---: | ---: | ---: | ---: |
| HAR | 5,884 | 1,468 | 2,947 | 568 |
| ISOLET | 4,991 | 1,247 | 1,559 | 624 |

For each dataset, start PCG64 at 81000. Visit classes in ascending label order, permute the training indices of each class once, and reserve its first `floor(n / 5)` rows for development. Both phases keep the remaining rows in file order. The development split is by row, so a person can appear on both sides. Only the test phase reads the official test members (HAR test or ISOLET 5), using every row. For either evaluation set, start from file order and shuffle rows and labels together with a fresh PCG64 seeded at 81001. Earlier [archive experiments](../sequential/RECORDED.md) used portions of these public test sets.

Read UCI's prepared features as float32. Apply `rint(clip(x, -1, 1) * 7)` with ties to even, append a constant 4, then pad with zeros to a multiple of eight columns. Features remain contiguous float32 arrays and labels become zero-based int32. No statistics are fitted on either evaluation set.
