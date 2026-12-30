# Can a schedule predicted from previous hits actually help?

**Exploratory, after the earlier outcomes were public.** We fit schedules using full reference arms in the [adaptive study](../readcost/results/REPORT.md) and inspect their consequences on the [packed plain](../plaincheck/results/REPORT.md) and [residual full](../replicate/results/REPORT.md) records. No new runs or GPU clock claims. The protocols, targets and late grids stay fixed. There are 24 earlier starts per plain task, eight per residual task, and 36 later starts per cell. No seed appears on both sides. Only reference first hits and censoring at the horizon enter this calculation.

The [rule](GRID.md) is designed for at most 1% probability of omitting a first hit **among starts that would have one**, averaged over exchangeable calibration and test starts. A single realized split can exceed 1%. Exchangeability between earlier and later sessions is unproven, particularly across implementations. Prices are one unit per full check. Blind skips each time with marginal probability 1%. Singleton occasionally omits unseen times using randomized frequency ties. Ordered rules allocate the augmented histogram budget to earlier steps first, using a uniform working prior over hit times and failure. Ordered-unseen protects every observed time. Ordered-all does not.

| Task | Network | Rule | Failed checks avoided | First hits missed | Net, shared | Net, independent |
|---|---|---|---:|---:|---:|---:|
| noisy100 | plain | blind | 1.000% | 1.000% | 0.000% | -3.082% |
| noisy100 | plain | singleton | 0.000% | 0.694% | -0.440% | -1.218% |
| noisy100 | plain | ordered-unseen | 0.000% | 0.694% | -0.440% | -1.218% |
| noisy100 | plain | ordered-all | 1.844% | 1.042% | -3.397% | -3.397% |
| noisy100 | residual | blind | 1.000% | 1.000% | 0.000% | -0.483% |
| noisy100 | residual | singleton | 1.738% | 0.875% | 0.519% | 0.304% |
| noisy100 | residual | ordered-unseen | 4.974% | 1.531% | 1.959% | 1.811% |
| noisy100 | residual | ordered-all | 5.203% | 1.969% | 1.575% | 1.368% |
| tiny200 | plain | blind | 1.000% | 1.000% | 0.000% | -1.547% |
| tiny200 | plain | singleton | 1.385% | 0.868% | -0.430% | -0.904% |
| tiny200 | plain | ordered-unseen | 4.830% | 1.389% | -0.452% | -0.452% |
| tiny200 | plain | ordered-all | 6.250% | 2.315% | -2.048% | -2.108% |
| tiny200 | residual | blind | 1.000% | 1.000% | 0.000% | -0.111% |
| tiny200 | residual | singleton | 1.751% | 1.784% | -0.140% | -0.274% |
| tiny200 | residual | ordered-unseen | 3.642% | 1.235% | 2.001% | 1.934% |
| tiny200 | residual | ordered-all | 3.313% | 1.235% | 1.651% | 1.611% |

The first two percentages divide expected avoided failures and expected lost hits by their respective reference totals. The two net columns compare **expected full checks per verified hit** with the control, including entire unsuccessful starts. Positive percentages favor skipping. A single shared uniform coin can cancel future checks together when the first hit was skipped. Independent coins preserve the same marginals. Blind with a shared coin occasionally skips every check and loses entire starts.

If the first hit is missed we charge every later scheduled check through the horizon and assume no later hit. This is worst-case recovery given the observed hit time. It is deliberately unfavorable for detection. No features, initial training, continuation updates, calibration or policy overhead enter these unit prices. Even a positive number in the net columns cannot establish a reduction in actual training time. The risk here is across new starts and has a different interpretation from a fresh random image prefix at a fixed checkpoint.
