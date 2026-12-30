# Can screening beat a calibrated late start on its own schedule?

## Before training

The previous [live trial](../trial/FINDINGS.md) found no evidence that a dense three-look screen beat late validation. Here the challenger starts just as late. It uses one contiguous prefix chosen on development paths. It must pay for reordering the panel. Its possible gain is avoiding the remaining predictions on below-target checks after monitoring starts. A simpler alternative doubles the gap between checks. We predict a reduction of at least 5% with the screen in both settings. A rival explanation is that few checkpoints remain or that they are too close to the threshold for cheap rejection.

Commit this protocol and review it independently before development. Require separate Claude and Codex approvals of the exact fitted decisions, launcher, analysis and audit before the 128 evaluation attempts. Publish the evidence only after both reviews. Preserve all failures and incomplete attempts. No rerun of completed starts or tuning on the new evaluation. No paid resources.

## Harder inputs and cheaper validation

Use training archives only. Keep official validation and test data closed. Use a 12,000-image training set, 6,000-image validation panel and 2,000-image secondary panel for each task. All three are disjoint, balanced within class and shared across seeds within a task. Relative to training, validation size falls from 2.5 to 0.5. These are short optimization benchmarks. Neither real-world difficulty nor final classification quality is assumed.

- **noisy100.** CIFAR-100 with synthetic input corruption. Rebuild the class permutations of [the earlier trial](../trial/PROTOCOL.md), PCG64 seed 70261. Exclude the first 184 per class, all 18,400 previously designated images. Take the next 120, 60 and 20 per class in order for the three splits. In train, validation, secondary order, add independent Gaussian noise of standard deviation 32 in pixel units using NumPy PCG64(73019), standard normals in float32 on NCHW arrays, then clip to 0–255. Noise is fixed across runs. This is our own corruption, separate from CIFAR-100-C.
- **tiny200.** Tiny ImageNet with 200 classes. Start with the first 120 training filenames per class in lexicographic order, RGB, resized to 32×32 with bilinear interpolation. Use successive class permutations from PCG64(70362) and take 60, 30 and 10 examples respectively, leaving 20 unused per class. The task changes the class set and input domain. The model does not see the full-resolution images.

Normalize as in the earlier study. Keep the plain three-convolution [network](../crossings/training.py), initialized after torch.manual_seed(seed), AdamW at 0.003 with weight decay 0.01, FP32, Apple MPS, fallback disabled. Train batches of 64 from successive PCG64(seed) permutations of training indices. Cap at 240 updates. Evaluate at positive multiples of ten. All decisions are passive except stopping.

## Development and freeze

For task number d = 0 or 1 in the order above, collect six fully observed trajectories with seeds 271000 + 1000d + i for i from 0 through 5. Save the 24 full validation counts and wall time on every trajectory. Lock each task separately using these rules.

1. For each path, find the highest count in the first 16 checks. Choose the **lower median** of those six maxima, bounded below by twice uniform chance in counts (120 or 60). This is an attainable early training threshold, not a useful accuracy benchmark. If no path hits the chosen threshold through check 24, stop and report the failed calibration.
2. Use the earliest first hit among all six paths as the late start. Keep all checks from there through first hit or horizon on each development path.
3. Consider prefix lengths 512, 1024, …, 4096 in steps of 512. For each, compute the greatest integer cutoff with lower-tail probability at most 0.01 for sampling without replacement at the target count. Use exact integer [boundaries](../trial/screen.py). Score by summing over **below-target** retained checks the expected number of skipped images. Each contributes (6000 − prefix) times the hypergeometric CDF at the cutoff given its observed full count. Maximize the score with ties to the shorter prefix. Use SciPy CDF values rounded to 12 decimal places before summing in integer trillionths. Give no credit for skipping a successful check. This proxy omits time overhead and potential recovery cost. Measure both in the test.

Record the fitted target, grid, cutoff, prefix scores and calibration cost before opening the evaluation seeds. No external learning or calibration paths.

## Paired evaluation

Use 16 starts per task, seeds 281000 + 1000d + i, i from 0 through 15. Each of four independent attempts at each seed starts from the same initialization with identical training indices. Alternate task order with i. In every four-start block and task, seed PCG64 with 75300 + 10d + floor(i/4), permute arm labels then permute shifts 0 through 3. Apply the corresponding shift modulo four to (0,1,3,2) before mapping to labels (tail, twin, screen, stride). Each arm occupies each position four times per task. Use one device sequentially.

- **tail** checks the entire panel from the calibrated start every ten updates. **twin** repeats tail to assess clock drift.
- **screen** uses the identical schedule. Once per attempt draw a uniform PCG64(seed + 500000) permutation of all 6,000 validation indices. Materialize this ordering on the device. Reuse it across checkpoints. Check only the fitted prefix, rejecting at or below its fitted cutoff. Otherwise evaluate the remaining examples without repeating any. A positive decision requires a verified full-panel count at least equal to the target.
- **stride** checks the full panel from the same late start every twenty updates, adding 240 if necessary. It can miss or delay hits. Its performance is a required secondary comparison.

Given fixed order-invariant predictions and a uniform order independent of the potential path, the first qualifying check **on the late grid** is lost with probability at most 1%. Only that single check can be the first. All preceding failures advance regardless of the screening order. The same permutation can be reused. This imposes no bound on dense hits before the late start, future accuracy, adaptive training, or simultaneous losses over all starts.

## Cost and integrity

Run synthetic warm-up for both class counts before each phase. Charge initialization, batches, optimizer, screen order generation and materialization, all updates, validation, on-path decisions and device waits to each attempt. Synchronize timers on a resident dataset. Use contiguous batches up to 512. Keep the static fitted cutoff as a precomputed constant. Record shared loading, warm-up and fitting separately. Save exact receipts, timing components, visited indices through the order seed, packed correctness vectors and the terminal weight digest. At the end of **each** timed attempt independently re-evaluate in canonical order and score the secondary panel, outside the deployment timer.

Audit all observed overlapping predictions, canonical terminal predictions, schedules, stops, order balance, seeds and timing sums. Compare terminal weights and secondary counts on equal stops. Log legitimate prefix misses separately. Any prediction, control or equal-state inconsistency blocks the joint claim. Verify pinned source digests before loading and around each attempt. Stop at the next boundary on drift. Stop on invalid inputs or nonfinite values. Commit no raw images. Retain partial logs on interruption and require review.

## Decision

Per task, charge all failed attempts through step 240. Compare total wall time per verified success against the arithmetic mean of tail and twin on each seed. Report 100 × (1 − screen cost / reference cost). Also show the effect of allocating each task’s summed six calibration path times once to each 16-start total. Report fitting time separately as an extra cost for the screen.

Make 20,000 paired resamples using NumPy PCG64(80123 + d), common seed indices in ascending roster order. Use ranks 250 and 19,750, one-based, for nominal 97.5% descriptive intervals adjusted for two tasks. Undefined draws count as negative infinity. A task passes only with at least eight tail hits, 5% observed savings, positive lower bound, agreement of both controls and screen on every success flag, stop and secondary count, and absolute deviation of the total tail/twin time ratio from one at most 10%. Both tasks plus the integrity audit must pass. No substitute primary analysis. The intervals cannot account for shared images, limited calibration, clock instability or differences between devices. A pass would describe this monitoring workload only.
