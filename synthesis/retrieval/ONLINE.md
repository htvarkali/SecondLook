# Prespecified cold-user replay

The preceding joint-training benchmark left little time to save once doubling was in place. This follow-up asks whether sparse state changes can avoid whole ranking calls during user personalization. It reuses the [MovieLens 1M corpus and quantized Hit@10 definition](PROTOCOL.md) but changes the split, learning task, scoring implementation and seeds. It is a new prospective comparison within one corpus. See the earlier protocol for permission terms and full credit to Harper and Konstan. Never commit individual ratings, events, identifiers or trained factors.

## What changes

Use positive ratings of at least four stars. The timestamp cutoff 972676004 was chosen at the median positive time using counts only. Fit the same 32-dimensional BPR model at rate 0.06 for six shuffled historical passes using positives up to the cutoff. Freeze movie vectors. The universe is all movie IDs in the archive, including IDs with no historical training. Negative sampling can use these IDs. This is a retrospective benchmark with a known item universe.

Select users with no historical positive and at least 21 later positives. Take the first 20 as adaptation events and reserve the 21st as a fixed offline query. Break ties by increasing movie ID. Shuffle eligible users by PCG64 seed 678410. Take the first third rounded down for development and the remainder for evaluation. Within a cohort, replay positives by timestamp, user and movie. Start each user vector at zero. Each event excludes the newly consumed item and updates only that user with four successive BPR steps (rate 0.06, penalty gradient 0.001), using four uniform negatives sampled with replacement outside the consumed prefix. Future choices may be negatives. No future feedback enters SGD. The panel includes users before their first update, so their ranks follow the fixed tie rule. Selection on future activity, timestamp ties and fixed future labels prevent interpretation as an online field trial. Earlier MovieLens studies used overlapping people and movies. Their models and labels are not transferred.

Monitor every 8, 64 or 512 events, including the shorter final interval. Use eight development fits 68101–8 and full dirty-user counts to set one target at the larger of one hit and floor(80% of the final median count). Require six development crossings per cadence. Late starts use the latest first check preserving every successful pilot first crossing, the earliest pilot crossing among successes. Transfer the target fraction upward and the number of omitted intervals downward in proportion to panel size. Publish the design before fitting and the pilot before evaluation. Use new seeds 69101–28. No replacement, outlier removal or retuning.

## Certificates

At each check let h be verified hits and u be users whose states changed since their last verification. The current count lies in [h,h+u]. If h reaches the target T the check passes. If h+u is below T the check fails. Otherwise refresh until resolved. Only the event's user can change, including their eligibility mask. Hence after rejection, the next T−1−h−u events cannot contain a passing checkpoint, regardless of their identities or outcomes. This bound is sharp given just these counts and arbitrary one-user changes. All unknowns could already be hits and each event could change one remaining miss to a hit. This argument does not assume monotone learning. Every skipped update still runs. Reusing previously observed outrankers requires rescoring ten eligible witnesses under the **current** vector. If verification fails, use a fresh scan.

All methods pay for the popularity order, packing, model setup, quantization, score comparisons, masking, updates, invalidations and decisions. Each fresh row scan uses integer SIMD in training popularity order with the same per-user shortcut at ten outrankers. Count actual competitor dot products, including repeated or masked work. All loops run inside the same native driver.

* Census recomputes every row. Rescan also stops once the checkpoint is decided.
* Dirty caches verified rows and eagerly refreshes every changed user at every check. EagerWitness also tries the previous ten outrankers first.
* Lazy refreshes only until certified, starting with the earliest pending user. Stack uses the last pending user first. Witness and Recent add witness rechecks to these two rules respectively.
* Jump adds safe interval skipping to Dirty. Wait adds it to Lazy. Reserve uses Wait but when uncertain at a check it continues until reaching 32 events of failure slack, passing or exhausting pending users.
* LateJump, LateWait and LateReserve apply those methods from the transferred late start. These can miss an earlier crossing. Compare them separately.

## Decisions

Use two randomized Williams squares for the 14 method orders per cadence and randomize the order of cadences in each seed. Compare the first-hit index including failure of each arm against native Census from the same start, running an extra untimed Census for the delayed arms. A shared native bug can evade this check. Test synthetic rankings with an independent oracle as well. Require exact agreement and at least 21 Census successes at a cadence. Report all results. Retain aggregate receipts and timing for every attempt.

Use wall time per success, including failures. Start before computing popularity. Stop after the native driver returns. Exclude teardown, loading, compilation and audit. Report adding back preparation of the common event stream, then historical model training and generation of historical triples. Also report the pilot cost. Absolute measurements quantify this one machine and run.

The primary method is Wait. Compare it to Dirty, Stack, Jump and EagerWitness at each cadence. Compare LateWait to LateJump as a fifth contrast per cadence. These 15 comparisons use 50,000 paired whole-seed bootstrap draws (PCG64 seed 68217), 99.7% two-sided percentile intervals (nominal Bonferroni family error at most 4.5%), unbounded endpoints for undefined ratios. Demand at least 3% point savings, a positive lower endpoint, no lost paired successes and the eligibility conditions. Call a first-hit win at a cadence only if all four pass. Report **every** first-hit competitor, including Lazy as a direct ablation, and the fastest observed arm. Reserve and witness refinements are exploratory. A win over the four controls alone is insufficient to claim the fastest algorithm. A general first-hit claim requires beating every other first-hit arm across all three cadences. Do not equate algorithmic savings with savings on a new host, at convergence or for a changing movie model.

## Reproduction

Use the Apple silicon environment from the [first protocol](PROTOCOL.md) and fresh paths. Use the locked anchor.json for the original targets.

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest test_online_rank test_stream test_personalize
python personalize.py develop /path/to/ml-1m.zip /tmp/anchor.json
python personalize.py evaluate /path/to/ml-1m.zip /tmp/replay.jsonl --pilot /tmp/anchor.json
~~~
