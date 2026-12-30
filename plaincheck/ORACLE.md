# Can changing the first look alone reach 5%?

Exploratory upper bounds in percent of the packed full clock. All orders are free in the model. Each column uses the recorded complete checks from 36 plain starts and separately measured synthetic mean path prices. The oracle can choose at each checkpoint between doing a full check and using the row’s prefix. The final row permits a different prefix at each check. No oracle has been timed in training.

| Allowed prefix | Noisy CIFAR-100 | Tiny ImageNet |
|---|---:|---:|
| 512 | 0.055% | 0.112% |
| 1024 | 0.440% | 1.047% |
| 1536 | 0.906% | 2.280% |
| 2048 | 1.456% | 3.443% |
| 2560 | 1.821% | 4.101% |
| 3072 | 1.958% | 4.429% |
| 3584 | 1.970% | 4.612% |
| 4096 | 1.806% | 4.584% |
| 4608 | 1.531% | 3.890% |
| 5120 | 1.214% | 3.015% |
| 5632 | 0.531% | 1.422% |
| All 11 lengths | 2.491% | 5.917% |
| Omit one price block | 2.418 to 2.515% | 5.841 to 5.958% |

The last row recomputes the 11-length ceiling after deleting each synthetic timing block, holding the observed training paths fixed. These overlapping estimates describe price sensitivity. See the [derivation and restrictions](ENVELOPE.md).
