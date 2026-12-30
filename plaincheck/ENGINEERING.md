# Engineering probes before the new plain CNN cohort

These are synthetic MPS checks on the same device and software as the earlier studies. We used them to select implementations. They do not estimate real time to a hit.

## Does flattening AdamW preserve the path?

[parity.py](parity.py) compares all FP32 parameter words after each of 20 updates to random images with cyclic labels, once per head width. [Results](parity.json) show byte-identical weights for packed AdamW and native foreach at both widths. Native fused mode diverges at the first update. The maximum absolute parameter discrepancy across these synthetic steps was 0.02752 at width 100 and 0.00676 at width 200. A discrepancy alone says nothing about accuracy. It excludes that implementation from this exact-trajectory study.

[throughput.py](throughput.py) times 100 updates including initialization, excluding validation, the final audit and input generation. It warms each arm, then shuffles all six orders twice per width. Each triplet shares the seed. The [72 timings](throughput.json) include 12 starts per width per implementation. Every matched triplet had the same terminal weight digest.

| Head width | Stock ms | Native foreach ms | Flat ms | Flat saving vs stock |
|---|---:|---:|---:|---:|
| 100 | 201.910 | 198.833 | 194.495 | 3.672% |
| 200 | 197.936 | 199.896 | 192.950 | 2.519% |

These means suggest limited room for savings from packing alone. Synthetic batches are contiguous slices, whereas real training gathers the indexed batch. This test cannot establish an advantage in the live workload.

## Can we score one requested chunk at once?

[batches.py](batches.py) measures 6,000 predictions including classification and host read after one warm-up per configuration. It rotates a shuffled list of eight configurations twice per width. The [256 records](batches.json) contain 16 timings per configuration and width. All logits and correctness digests agreed within each width. Each width used one untrained model and a fixed synthetic panel.

| Width | Layout | 512 | 1,536 | 3,072 | 6,000 |
|---|---|---:|---:|---:|---:|
| 100 | Default | 33.05 | 30.73 | 30.15 | 29.40 |
| 100 | Channels last | 32.71 | 30.71 | 29.62 | 28.67 |
| 200 | Default | 33.19 | 31.07 | 30.45 | 29.38 |
| 200 | Channels last | 33.01 | 30.26 | 29.64 | 28.66 |

The column headings give the maximum images per forward. Entries are mean milliseconds per **whole panel**. The proposed test keeps the original layout because the channels-last measurements omit conversion and its interaction with permutation. It uses a single forward per requested length to reduce dispatches. This may increase peak memory. Neither independent synthetic measurement implies additive gains on real images.

To reproduce, use the [environment](PROTOCOL.md) and run each script separately with Python from the repository root. Timings vary on a shared machine. Recheck equality and summarize the new measurements separately.
