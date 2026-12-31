# Declared before the synthetic end-to-end timing

Written after `prices.json` and before `timed.csv` exists. Same session, same author,
so this is a within-session declaration and not an external preregistration.

Model: trial time = training steps × step price + sum of check prices, plus one
panel reorder for screened policies. All prices come from `prices.json`.

Predictions are in `predicted.csv`. The model fails if any of these happens:

1. Any condition misses the measured percentage saving by more than 2 points.
2. A condition with predicted saving beyond 1% in either direction has the wrong sign.
3. The predicted order of `screen3` and `late3` is wrong at either interval.

Expected failure boundary: with no rejections (`screen0`) screening loses time.
