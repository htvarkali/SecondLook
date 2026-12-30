# Wave 0 evidence and measurement caveats

[Protocol](../../PROTOCOL.md) · [Full generated report](REPORT.md) · [Exploratory opportunity bound](OPPORTUNITY.md) · [Review record](https://github.com/htvarkali/curvature-research/issues/18)

**The main hypothesis did not pass.** No setting met all four adjusted interval requirements and the 15% saving against TimeCheap. The four-gradient curvature policy used more update-equivalent work per hit than TimeCheap in seven of eight settings. The one observed decrease had an adjusted interval spanning zero. The accompanying opportunity analysis asks a separate question about the best possible choice on these same records. It cannot establish a population limit.

## Read the device results with care

The [original timing log](gpu.csv) and [generated report](REPORT.md) contain every scheduled deployment. The computer recorded sleep and wake transitions during that window. Individual measurements reached 1.24 seconds. We cannot attribute the individual spikes to sleep. Do not rely on these measurements for a general speed claim.

We [specified one timing reproduction](https://github.com/htvarkali/curvature-research/issues/21#issuecomment-8210383446) after detecting the interruption. We used the same Mac on AC power and inhibited idle sleep only while running the verification process. The revision, input files, timing code, initialization, method order, checkpoints and analysis stayed fixed. A fresh cache forced actual device execution. We kept both complete samples separate. They share seeds and represent two measurement runs on the same device. There are still only three order blocks per setting.

The power log showed no sleep or wake transitions over the replay window. All 1,176 deployment records agreed in every field except elapsed seconds. No method pair had mismatched validation prefixes. The independent saved-record audit passed for each run.

[Replay attempts](gpu_replay.csv) · [Replay summaries](gpu_replay_summary.csv) · [Replay contrasts](gpu_replay_contrasts.csv)

Each entry is 100 times the ratio of TimeRich seconds per successful attempt to TimeCheap seconds per successful attempt, minus 100. This includes time spent on misses. Negative favors TimeRich. A change in sign indicates that the apparent direction did not survive the replay.

| Setting | Original change (%) | Replay change (%) | Sign changed |
| --- | ---: | ---: | --- |
| digits_conv_adamw | -14.43 | 6.32 | Yes |
| digits_conv_sgd | -6.70 | -4.83 | No |
| digits_resmlp_adamw | 2.15 | 7.05 | No |
| digits_resmlp_sgd | 5.06 | 9.31 | No |
| fashion_conv_adamw | -27.75 | 5.14 | Yes |
| fashion_conv_sgd | -21.89 | 12.22 | Yes |
| fashion_resmlp_adamw | 7.23 | 36.90 | No |
| fashion_resmlp_sgd | 8.03 | 14.24 | No |

The direction changed in **3 of 8** settings. No robust speed claim follows from these two device runs. CPU update accounting remains a separate estimand.

## Reproduction

Use the [reproduction guide](../../README.md). The original REPORT.md is machine-generated from the original tables. To repeat the timing measurement with an empty cache, create a separate output directory containing copies of development.jsonl, lock.json, evaluation.jsonl, decisions.csv, contrasts.csv, summary.csv and fallback.csv. In the verified environment, with a Mac GPU, run the following from the project root. Choose unused paths for both directories.

~~~sh
PYTORCH_ENABLE_MPS_FALLBACK=0 caffeinate -i python extensions/study.py timing --wave 0 --out .study/recheck --cache .study/recheck-cache
python extensions/verify_tables.py .study/recheck
~~~

For a numerical audit without another device run, copy the replay CSVs to that separate output directory using the names gpu.csv, gpu_summary.csv and gpu_contrasts.csv and run the last command. Recorded seconds vary with device and load. The [primary CPU contrasts](contrasts.csv), [fallback checks](fallback.csv) and [recorded actions](decisions.csv) are unchanged by the timing reproduction.
