# How much can yesterday’s correct images help?

A post-freeze diagnostic on the earlier 24 plain CNN full-check starts per task. For each adjacent pair take every previously correct image as known, reevaluate it in the current recorded vector and average over all new padding and sampling choices. Compare with one uniform 3,584-image screen. The first check has no history and is excluded.

| Panel | Current full result | Checks | Prior correct | Still correct | Uniform reject | History reject | Guaranteed for every order |
|---|---|---:|---:|---:|---:|---:|---:|
| noisy100 | fail | 31 | 443.8 | 231.9 | 28.971% | 35.400% | 0 |
| noisy100 | pass | 19 | 457.8 | 255.5 | 0.150% | 0.127% | 0 |
| tiny200 | fail | 89 | 90.9 | 43.8 | 51.935% | 59.424% | 10 |
| tiny200 | pass | 24 | 104.3 | 53.9 | 0.229% | 0.145% | 0 |

Higher rejection is useful on failures and harmful on passes. The counts are means per transition. These are conditional single-step probabilities for previously complete checks. Live histories may be incomplete. Checks within a run are dependent, and the sample favors longer runs. No counterfactual training outcomes or speedups are inferred.

Reproduce with the [plain experiment environment](PROTOCOL.md) and the released [historical inputs](https://github.com/htvarkali/curvature-research/tree/13ea492/readcost/results). Run `python -B plaincheck/archived.py` with both source trees on PYTHONPATH. See the [power derivation](THEORY.md).
