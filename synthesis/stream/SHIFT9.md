# Restoring a missed ranking to the delayed control

In the [transfer experiment](OUTCOMES9.md), Price beat Delay on all three USPS clocks. But the initial half-median delay skipped the only scheduled ranking at step 16. [Independent retrospective replay](REPLAY9.md) suggests that moving this ranking to the first eligible checkpoint can erase much of the apparent benefit. We register a new comparison on the same data and different initializations. The question was selected using the earlier results. Report the new study separately. It cannot change a forecast, target or outcome in the original study.

## Exact intervention

Keep [all development choices](forecast9.json), [data](DATA9.md), [engine](floor8.py), learner, horizon, [timer boundaries](PROTOCOL.md), targets and six [conditions](TRANSFER9.md). Use no further development. Publish the protocol and implementation, then separately publish the deterministic expansion of the choices in shift-lock9.json before the new starts. Require two internal reviews at each step.

* Price and Tuned keep the original eligibility and their frozen configurations.
* Delay starts at the published half-median, using the fastest configuration on development. A ranking missed during the skipped period remains skipped.
* Shift changes Delay in exactly one way. If a sort was scheduled before the first eligible check, buy the ranking at that check instead. Charge the full check, permutation and lost cache products. If no ranking was planned, do not introduce one.
* LatePrice applies the same delayed start and ranking rule to the Price configuration.

All three delayed policies answer the same later question and must match each other. They can miss a true first crossing. Even identical policies run in separate randomly ordered slots. Any timing difference for identical choices is noise.

## Outcomes

Run [shift9.py](shift9.py) once on the M1, with single-thread settings. Use USPS then gas with warm-up seed 92999, then 92200 through 92223, the frozen condition and policy permutation procedure in the code, and separate full dense replay including later hits. Preserve all paired timings and failures and stop on any disagreement. Document collection incidents. No selection by load.

The primary contrast is Shift against Delay. Report one minus the ratio of total training times, with the shared 24-start indices resampled 100,000 times using NumPy PCG64 seed 92300. Use the 0.05/6 lower quantile as an approximate one-sided simultaneous check conditional on the panels and machine. Count a qualifying improvement only at 5% or greater gain, positive endpoint, at least 12 delayed hits and exact agreement at the eligible steps. Report every cell including the unchanged configuration. Give all arm totals, sort charges, observed hits, changed answers and the descriptive Price saving against the fastest of the three delayed alternatives, without calling this an exact-task comparison.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B shift9.py lock /tmp/shift-lock9.json
python3 -B shift9.py collect /tmp/shift9.json --data /tmp/secondlook-data
~~~
