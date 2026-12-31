# File-order results

[Prospective plan](RECORDED.md) · [Recorded paths](archive.jsonl) · [Regenerate](record_report.py) with `python record_report.py --write`. Results conditional on fixed panels, record order, hardware and anchor sampling. Gains 10 and 20 are target increases in percentage points, rounded down in images.

576 attempts. All 324,106 count checks including initial states matched the cached reference according to the log. All decisions matched. The file order need not be a deployment chronology.

## Time saved by Segment

Positive savings favor Segment. Intervals are paired 99.75% percentiles. Passing requires at least 20/24 successes, 3% savings and a positive lower bound.

| Task | Control | Saved % | Lower % | Upper % | Pass |
|---|---|---:|---:|---:|---|
| har-10 | Block | -8.61 | -11.89 | -5.96 | False |
| har-10 | Narrow | -6.48 | -10.55 | -2.95 | False |
| har-10 | Winner | -6.71 | -8.82 | -4.93 | False |
| har-10 | Envelope | -6.37 | -9.18 | -4.08 | False |
| har-10 | Rank | -0.79 | -2.93 | 1.11 | False |
| har-20 | Block | 2.26 | -2.06 | 5.30 | False |
| har-20 | Narrow | 12.45 | 2.03 | 18.47 | False |
| har-20 | Winner | 0.22 | -3.48 | 3.43 | False |
| har-20 | Envelope | 1.62 | -1.62 | 4.42 | False |
| har-20 | Rank | 5.82 | 2.62 | 8.94 | False |
| isolet-10 | Block | -4.72 | -12.89 | 1.10 | False |
| isolet-10 | Narrow | 0.95 | -8.15 | 17.13 | False |
| isolet-10 | Winner | -0.69 | -6.51 | 5.78 | False |
| isolet-10 | Envelope | -1.10 | -7.95 | 3.47 | False |
| isolet-10 | Rank | 20.94 | -12.68 | 59.87 | False |
| isolet-20 | Block | -0.67 | -3.61 | 1.81 | False |
| isolet-20 | Narrow | 3.15 | -1.57 | 9.00 | False |
| isolet-20 | Winner | 1.46 | -2.26 | 4.78 | False |
| isolet-20 | Envelope | 0.06 | -3.04 | 3.74 | False |
| isolet-20 | Rank | 0.76 | -3.33 | 5.08 | False |

## All attempts

Both times include failures. Columns include initial and speculative work. Columns and jumps are means per attempt. A dash indicates no successful attempts.

| Task | Method | Successes | ms/success | ms/attempt | Columns | Jumps |
|---|---|---:|---:|---:|---:|---:|
| har-10 | Block | 24 | 9.078 | 9.078 | 310.0 | 0.0 |
| har-10 | Narrow | 24 | 9.260 | 9.260 | 255.3 | 0.0 |
| har-10 | Winner | 24 | 9.239 | 9.239 | 310.0 | 0.0 |
| har-10 | Envelope | 24 | 9.269 | 9.269 | 310.0 | 0.0 |
| har-10 | Rank | 24 | 9.782 | 9.782 | 438.0 | 0.0 |
| har-10 | Segment | 24 | 9.859 | 9.859 | 438.0 | 0.0 |
| har-20 | Block | 19 | 19.469 | 15.413 | 2032.4 | 0.0 |
| har-20 | Narrow | 19 | 21.736 | 17.208 | 1996.4 | 0.0 |
| har-20 | Winner | 19 | 19.070 | 15.097 | 1854.9 | 2.2 |
| har-20 | Envelope | 19 | 19.342 | 15.312 | 1839.4 | 2.5 |
| har-20 | Rank | 19 | 20.206 | 15.997 | 2160.4 | 0.0 |
| har-20 | Segment | 19 | 19.029 | 15.065 | 1920.9 | 8.8 |
| isolet-10 | Block | 24 | 7.692 | 7.692 | 154.0 | 0.0 |
| isolet-10 | Narrow | 24 | 8.132 | 8.132 | 74.0 | 0.0 |
| isolet-10 | Winner | 24 | 8.000 | 8.000 | 154.0 | 0.0 |
| isolet-10 | Envelope | 24 | 7.967 | 7.967 | 154.0 | 0.0 |
| isolet-10 | Rank | 24 | 10.189 | 10.189 | 154.0 | 0.0 |
| isolet-10 | Segment | 24 | 8.055 | 8.055 | 154.0 | 0.0 |
| isolet-20 | Block | 24 | 8.033 | 8.033 | 175.3 | 0.0 |
| isolet-20 | Narrow | 24 | 8.350 | 8.350 | 140.7 | 0.0 |
| isolet-20 | Winner | 24 | 8.207 | 8.207 | 175.3 | 0.0 |
| isolet-20 | Envelope | 24 | 8.093 | 8.093 | 175.3 | 0.0 |
| isolet-20 | Rank | 24 | 8.150 | 8.150 | 175.3 | 0.0 |
| isolet-20 | Segment | 24 | 8.087 | 8.087 | 175.3 | 0.0 |
