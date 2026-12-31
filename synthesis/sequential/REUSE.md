# How much feature reuse would be needed?

This descriptive calculation follows the [endpoint experiment](SEGMENTS.md). All 24 attempts succeeded per method in each setting. Select the fastest observed exact control separately in each row. Charge both recorded extraction jobs once, even though that includes development images and duplicated startup. Let F be this charge, B the mean control time and S the mean Segment time. For a target fractional saving p, the smallest integer m satisfies m times ((1 − p)B − S) ≥ pF. A dash means no finite solution. Assume identical per-job costs in expectation and one shared feature store. These point estimates omit tuning and storage. They are projections, not timed deployments, and do not carry the study’s uncertainty guarantee.

Recompute with `python reuse.py --write`. The clock for each job includes training and validation.

| Setting | Control | Control ms | Segment ms | Head saving % | Extraction s | Jobs for 3% |
|---|---|---:|---:|---:|---:|---:|
| cifar100-18-burst | Rank | 13.173 | 9.728 | 26.15 | 17.483 | 172 |
| cifar100-18-variable | Rank | 14.059 | 10.914 | 22.37 | 17.483 | 193 |
| cifar100-18-mixed | Block | 12.372 | 12.799 | -3.46 | 17.483 | — |
| cifar100-50-burst | Rank | 47.741 | 35.101 | 26.48 | 47.971 | 129 |
| cifar100-50-variable | Envelope | 43.930 | 35.345 | 19.54 | 47.971 | 199 |
| cifar100-50-mixed | Block | 40.216 | 40.724 | -1.26 | 47.971 | — |
| tiny-18-burst | Rank | 38.749 | 26.545 | 31.50 | 37.858 | 103 |
| tiny-18-variable | Rank | 43.626 | 31.915 | 26.84 | 37.858 | 110 |
| tiny-18-mixed | Block | 46.751 | 48.281 | -3.27 | 37.858 | — |
| tiny-50-burst | Envelope | 113.895 | 85.682 | 24.77 | 92.570 | 113 |
| tiny-50-variable | Rank | 118.281 | 89.940 | 23.96 | 92.570 | 113 |
| tiny-50-mixed | Block | 105.126 | 104.019 | 1.05 | 92.570 | — |
