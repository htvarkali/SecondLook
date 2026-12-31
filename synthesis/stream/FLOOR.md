# Does minimizing arithmetic minimize time?

The first [network study](PROTOCOL.md) is closed. A retrospective inspection of its cache counts exposed a stronger control. Immediate discards a stale tile after one missed check, even if applying the missing updates would require fewer multiplications. This fresh-seed follow-up tests the frozen Window policy against two controls that never discard a profitable incremental update. Reuse of the original panels, earlier results and choice of question are explicit. Inference is conditional on those data, choices and one shared Apple M1.

## Design and lock

Only synthetic checks precede publication. No new pilot, model fit, target selection or policy search is needed to configure the study. First publish the reviewed design and source. Then run the lock command, which expands the previous [pilot](pilot.json) plus the two fixed controls and records hashes without reading datasets. Review and publish the exact lock separately before collecting. No use of the 24 new starts per cell until both publication checks are complete.

Use [the same preprocessing](DATA.md), fixed targets, UCI panels, two orders, training horizon, pairing within seed, native clock and CPU settings as before. Use 82300 through 82323, HAR then ISOLET, with the three original cells and the same schedule generators applied to these seeds and the new nine-arm list. One untimed warm-up per panel uses 82999. The seven original policies use their existing per-cell choices, including Delay. Eight arms require the exact first hit and count or exhaustion, while Delay can miss a crossing. A direct dense Full trial supplies the answer through its first hit. Abort on any exact discrepancy. The separate Delay arm is descriptive, with no dense post-hit audit in this follow-up. Retain every failed attempt, outlier and cell.

## Control

Apply the [fixed-demand result](LOCALITY.md) with first-visit price dh and gap cost min(dh, 8g(d+h)), in multiplications for width h and input dimension d, where g is in updates. Use 128-row tiles and no ranking for Demand. DemandRank uses the identical kernel and buys a full margin ranking at step 16 if reached. The [driver](floor8.py) constructs a scratch variant of the frozen engine. Only in this variant is window code 128 reserved to compute exactly the required cross-products at a visit, with no prefetch. Dense fallback is optimal when the lag price reaches the direct price. No cheaper lag can exceed the reserved limit since its number of training examples is less than h=128. All arms use that same binary and common timing boundaries. [Synthetic tests](test_floor8.py) compare the resulting arithmetic with a direct per-row minimum and individual scores with a separate implementation.

## Primary comparison

For each of the six cells compare summed Window time to the minimum of the seven exact control sums including both Demand policies. Use one minus the ratio. Reselect that minimum within each of 100,000 paired bootstrap draws of 24 indices from PCG64 seed 82400 using the same draws across cells. Report the 0.05/6 lower quantile as an approximate simultaneous one-sided check within this follow-up. Require at least 5% observed savings, a positive endpoint, all exact decisions matched and 12 or more hits out of 24. Publish individual arm times, delays and harms. Compare Window with the same-ranking Demand policy in validation multiplication count and time as a secondary diagnostic. Include dense rebuilds, products purchased, propagated updates and output-layer products. The work count excludes training and memory costs. Timings include both layers of training and all in-loop setup, ranking and memory costs.

For reproduction from this directory, use the original study environment and fresh output paths. The collection reads the published floor-lock.json in this directory.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest test_floor8 test_locality8
python -B floor8.py lock /tmp/secondlook-lock.json
python -B floor8.py collect /tmp/secondlook-new.json --data /tmp/secondlook-data
~~~
