# Predicting a useful window on new panels

After the [two-host study](TABLES.md) and its [stronger controls](STRESS.md), we ask whether operation counts can choose the window length, tile size and ranking step without timing candidates to make that choice. The test is prospective on [USPS and the UCI gas sensors](DATA9.md), with new widths and class counts. We selected these tasks after seeing the earlier studies. Hash checks, parsing training and development files, and synthetic tests precede publication. No fit on either new dataset until reviewed publication of this protocol. Publish the reviewed forecasts and policies before evaluation. No adjustment after seeing outcomes.

## Price rule

Use the [same learner, clock and stream definitions](PROTOCOL.md), [on-demand implementation](floor8.py), horizon 192, panel target rule and earlier grid. Set the common percentage to the larger of one and the integer part of 96 times the median of five shuffled development peaks as fractions of the panel. Round required counts up. In each of the three conditions, produce five full development traces with dense logits. [Replay](cost9.py) the exact tile visits, rebuilds, purchased products, ranking and stopping for each of 28 configurations. Check against native counts of visits to rows, rebuilds, pairs purchased and propagated, hit and passing count. Keep development curves for target selection and the proxy bills and timings. Temporary logit arrays remain in memory only.

Let $d,h,c$ denote the input, hidden and output widths. Let $D,P,G,M$ count rows rebuilt, pairs purchased, pairs propagated and rows inspected, respectively. Let $S$ be rows sorted, $L$ tile visits, $R$ row visits that buy a block of cross-products, and $t$ updates through stopping or exhaustion. Score a policy at a price $x$ by summing over development starts

$$
Ddh+Pd+Gh+Mhc+16Mh+8th(2d+3c)+8S(d+h)+4096L+xdR.
$$

The first four terms count scalar multiplications in the validation matrix products. The training term counts the main training products. All other weights are heuristics. We approximate the cost of activation and comparisons by 16 units per hidden entry, ranking and movement by eight per entry, tile overhead by 4096 per visit and rereading an input for a cross-product by the cost of 16 to 64 additional columns. That range spans two to eight minibatches. It is a sensitivity range chosen by the authors, with no claim that measured costs must lie within it. The controller sees no timing data.

**Decision.** Among eight Window configurations choose the one minimizing the worst ratio to the cheapest Window at the same price over $16\le x\le64$. [The implementation](choice9.py) needs only the endpoints. For any competitor, the ratio of two positive affine bills is monotone or constant. The ratio to the cheapest competitor is the maximum of these pairwise ratios. The worst price can therefore be taken at an endpoint, even if the identity of the cheapest competitor changes. Break ties in grid order. The forecast is a qualifying win if the selected configuration costs at least 5% less than the cheapest control bill at both endpoints over all seven families and configurations. Missing the hit requirement also counts as a failed positive prediction.

## Timing and assessment

Use the M1 with single-thread settings. Visit USPS then gas. Use 91100 through 91104 in development and 91200 through 91223 in evaluation, with a separate eight-update warm-up at 91999 in each phase. Use shuffled streams checked at strides one and four, plus the cyclic file-order stream checked every step. Split policies by condition. Select each of Full, Cut, Eager, Dual, Immediate and the two demand controls by fastest summed development clock. The demand controls may now each choose either 128 or 512 rows. Use the same timing-based criterion for the separate Tuned arm on the same eight Window configurations. Price uses the endpoint calculation. Delay uses the fastest development configuration across all families, skipping to half the median first hit rounded down, with misses priced as 192 steps and a minimum start of one. Delay can miss an eligible crossing.

[Collection](transfer9.py) permutes conditions within evaluation seed and policies within paired group. Run even duplicate choices separately. Include all outliers, preparation inside the training call, ranking, copies and failed attempts. Exclude input preparation, development and audits from per-attempt clocks. Report the cost of preparing and replaying dense development traces separately from native grid timings. These are different implementations and timing boundaries. Give the complete development wall clock including the target fits but excluding data loading, compilation and warm-up. Verify every evaluation return, including Delay, by a separate full-horizon dense replay. Abort on a mismatch. Document any collection incident and repairs without changing the planned test.

For each of six conditions, compare total Price time over 24 paired seeds with the minimum of the seven exact control totals. Report one minus their ratio. Draw 100,000 paired samples of 24 indices with replacement using NumPy PCG64 seed 91300, the same draws across conditions. Reselect the minimum in every draw. Require at least 5% observed savings, a positive lower quantile at 0.05/6, exact answers and 12 or more hits. This is an approximate one-sided check conditional on the one shared machine and these panels. Tabulate forecast agreement with this binary outcome. Compare descriptively with two simple forecasts fixed from the earlier results, always no win and every stride-one case wins. Report Price relative to Tuned, the fastest across all eight exact comparators including Tuned, and Delay separately. These are secondary comparisons. Do not infer population prediction accuracy from six dependent cases. Neither the validation target nor the stopped model's accuracy is measured on an untouched test set.

Run from this directory after the corresponding release using separate new output paths. The test command requires the published forecast9.json here.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m unittest test_data9 test_cost9 test_choice9
python3 -B transfer9.py pilot /tmp/secondlook-data /tmp/forecast9.json
python3 -B transfer9.py test /tmp/secondlook-data /tmp/transfer9.json
~~~
