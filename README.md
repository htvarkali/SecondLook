# Statistical Limits and Computational Costs of Sequential Validation in Neural Network Training

**[Paper with 26 technical appendices · PDF](synthesis/MANUSCRIPT.pdf)** · [Markdown](synthesis/MANUSCRIPT.md) · [Proofs and code](synthesis/README.md) · [Next research question](synthesis/NEXT.md) · [Review log](https://github.com/htvarkali/SecondLook/issues/27)

**SecondLook** asks which saves more work during model validation, adapting when to check or choosing which examples to inspect first. A failing checkpoint may be rejected early. Every reported success requires an exact certificate. The classification studies also require a full count on success.

### The main findings

The main studies include **18,344 timed attempts** plus 2,400 repeated fits on a separate clock in classification, recommendation and prototype learning. The first part of the PDF presents the main article. The supplement and 26 technical appendices follow. This is an AI-assisted research draft without external peer review.

**A delayed start can skip the ranking that made checks cheap.** Our [cost model](synthesis/stream/OUTCOMES9.md) correctly classified just two of six conditions on new panels. It appeared faster than a delayed start on all three digit workloads. A [fresh-seed comparison](synthesis/stream/SHIFT_RESULTS9.md) moved the skipped ranking to the first eligible check, saving **36.92% to 41.18%** over the original delayed start on digits. The fastest delayed policy then beat the cost model on all six clocks. The two tasks have different guarantees. In the earlier cohort a delayed check missed a pass at update 64 and returned 116.

**Does screening still help when both layers learn?** On a quantized two-layer network, Window met our criteria in **three of six conditions on both CPUs**. It checks a prefix and refreshes cached preactivations with the minibatch updates since the preceding visit. Both layers train on every step. The clock includes setup, training, ranking and validation. The released sensor and speech inputs are prepared features.

| Change in training time against the fastest of five exact alternatives | Apple M1 | AMD EPYC | Hits on each CPU |
|---|---:|---:|---:|
| Activity recognition, shuffled every step | 34.90% saved | 24.64% saved | 24/24 |
| Spoken letters, shuffled every step | 22.96% saved | 9.98% saved | 23/24 |
| Spoken letters, file order every step | 29.56% saved | 15.36% saved | 24/24 |
| Activity recognition, shuffled every fourth step | 8.42% slower | 3.02% saved | 24/24 |
| Spoken letters, shuffled every fourth step | 7.73% saved | 1.80% saved | 22/24 |
| Activity recognition, file order every step | 38.96% saved | 18.71% saved | 0/24 |

Neither fourth-step comparison cleared the size and uncertainty thresholds on both machines. In file-order activity recognition every attempt failed. **Starting validation later was faster in all 12 comparisons** and changed the same answer on both hosts, returning update 140 instead of 76. Across 20,736 paired full checks the two machines agreed on every correct count. Repeated seeds and datasets limit the independence of this hardware comparison.

[Protocol and evidence](synthesis/stream/README.md) · [All control times and lower endpoints](synthesis/stream/TABLES.md) · [Linux replication](https://github.com/htvarkali/SecondLook/actions/runs/53045906576)

**Would computing fewer products beat Window?** The [new order calculation](synthesis/stream/LOCALITY.md) gives the minimum multiplication count at fixed row demands for two refresh choices. A [separate NumPy replay](synthesis/stream/ACCOUNT.md) reproduced the original counts and exposed unnecessary rebuilds in Immediate. We then [registered two stricter controls](synthesis/stream/FLOOR.md) that attain the minimum for their inspection orders. In **1,296 fresh-seed M1 attempts**, Window beat the fastest of seven exact controls by **34.24%** on shuffled activity data, **21.13%** on shuffled speech and **31.18%** on file-order speech. All three checked every step. No other condition met the criteria. Delay still took less time in every condition, changing one answer from step 72 to 80.

At fixed row order on shuffled activity data, Window did 15.53% more validation multiplications than Demand but used 45.39% less training time. Inspecting every fourth step erased the advantage. See [the complete follow-up](synthesis/stream/STRESS.md) and [related optimization results](synthesis/stream/LOCAL_PRIOR.md). The new controls have been timed on one CPU.

**What can any rule guarantee?** In the full-snapshot model, even with a known update calendar, worst-case cost relative to certified hindsight is at least **1.754877… for deterministic rules** and **√2 for zero-error randomized rules**. The best upper bound proved here is two. The model excludes observing gradients. Separately, a policy for two levels of private savings gives the exact inspection value when groups can each use at most one shared miss. Selected implications have Lean kernel checks. The complete theorems and claims of originality still need outside review.

[Chained deadlines](synthesis/stream/SHARED.md#3-chaining-snapshot-deadlines) · [Two-level proof](synthesis/stream/LEVELS.md) · [Solver](synthesis/stream/GROUPS.md) · [Formal checks](synthesis/stream/proofs/README.md) · [External review questions](synthesis/stream/REVIEW.md)

**What survived the cost of extracting features?** On fresh image panels with 600 training jobs sharing one ResNet-18 extraction per corpus, Segment saved **6.76% on CIFAR-100** and **7.88% on Tiny ImageNet** against the fastest of four measured exact controls. Each corpus mixed fixed and variable runs with shuffled streams. This is a specific reuse workload on one M1. In separate uninterrupted sessions with independent preparation, Segment was 15.17% faster on CIFAR-100 and 2.37% slower on Tiny ImageNet. Each method ran once per corpus. LateBlock was faster but changed 435 of 1,200 first crossings.

[Charged costs and separate direct clocks](synthesis/sequential/COSTS.md) · [Frozen campaign](synthesis/sequential/CAMPAIGN.md) · [Portable score certificate](synthesis/sequential/certificates.py)

**Which updates can be skipped?** When consecutive updates changed the same class, Segment saved **19.54% to 31.50%** of head training time against the fastest measured exact control in each of eight frozen-feature settings. All 32 planned contrasts passed. No shuffled or file-order setting cleared its controls. A delayed start was faster in 11 of 12 image settings but changed 111 of 288 first crossings. Charging for both extraction jobs on every individual attempt put every observed gain in that study below 0.08%. The [reuse calculation](synthesis/sequential/REUSE.md) estimates how many jobs would need to share that cost.

![Time saved against four exact methods by stream and model](synthesis/figures/expiry.png)

[First study](synthesis/sequential/REPORT.md) · [Run endpoint study](synthesis/sequential/SEGMENTS.md) · [Activity and speech transfer](synthesis/sequential/TRANSFER.md) · [Methods and reproduction](synthesis/sequential/README.md)

**The cost of searching nested groups is exact.** The [hierarchy theorem](synthesis/sequential/HIERARCHY.md) and [rational solver](synthesis/sequential/hierarchy.py) allow a different inspection price per item. The [matroid characterization](synthesis/sequential/MATROID.md) connects equality to negative correlation, gives an explicit obstruction and solves the case of groups sharing one extra allowance. The [snapshot analysis](synthesis/sequential/EXPIRY.md) asks a separate question about what can be inferred between checks.

**The cost of feedback has a sharp limit.** With a fixed sequence of batch sizes and prices, changing which items to buy after each observation saves strictly less than 20% of the best fixed order's worst-case cost. On the three classifier configurations this ceiling falls below 0.71%. Both methods must know a valid limit on turnover. The [adaptive length analysis](synthesis/sequential/LENGTHS.md) gives a separate bound for setup costs plus linear work. Irregular prices can admit unbounded cost ratios. Neither analysis prices learning a ranking from scores.

[Two-price classification](synthesis/retrieval/FIXED.md) · [Sharp bound](synthesis/retrieval/SHARP.md) · [Prior art and claim boundaries](synthesis/retrieval/PRIOR.md)

**Frequent checks favor deferred updates.** In a MovieLens personalization replay with frozen movie vectors, Wait saved 11.08% over immediately refreshing changed users at eight-event intervals and 2.07% over Jump, which can already skip safe intervals. No frequency cleared every control. In joint training, Flex saved 21.74% against a full matrix scan, but simple doubling was faster on average.

[Joint training](synthesis/retrieval/REPORT.md) · [Chronological replay](synthesis/retrieval/REPLAY.md) · [Hindsight optimum](synthesis/retrieval/ORACLE.md)

![User refreshes and training time saved at three monitoring frequencies](synthesis/figures/online.png)

**Text and tabular data gave different answers.** On AG News a paid ranking beat uniform screening. On Covertype uniform screening achieved the lowest time among twelve policies. Waiting for a later checkpoint helped on text and missed every first hit on Covertype.

[Text results](synthesis/scale/REPORT.md) · [Dense network results](synthesis/dense/REPORT.md) · [Search theorem](synthesis/scale/REPAIR.md) · [Batch pricing](synthesis/scale/BATCH.md)

### What did the search policy change on a dense network?

We ran 288 matched training attempts using a 1,113,095-parameter network with two dense hidden layers on Covertype. A smaller classifier ranked examples for 24.33 ms per hit. It saved 15.01 ms in dense validation relative to checking the full panel. Training time per success, including all costs, rose by 2.89%.

The batched quota strategy took 311.90 ms per hit, compared with 320.31 ms for inspecting the old errors first. The interval for savings included zero. All nine repeated failures exceeded the assumed replacement cap. In [paired replays](synthesis/dense/README.md), the order of inspection changed 21 times in 22 checks, but the set of chunks purchased never changed.

### Does moving past errors forward save time?

On two AG News classifiers and two CPUs we measured **648 complete training attempts** in a threshold-crossing benchmark. Moving observed errors forward saved 14.80–19.67% in time per verified hit against full validation and 9.66–14.46% against tuned uniform sampling. Every first hit was preserved. **The stronger test failed in all four comparisons.** A fixed margin ranking was competitive, and delayed validation was faster when any later hit counted. The 2.11M and 3.19M models store over 98% of their parameters in embeddings.

[Study design](synthesis/scale/PROTOCOL.md) · [All timings and paired intervals](synthesis/scale/REPORT.md) · [Reproduction guide](synthesis/scale/README.md) · [Linux run](https://github.com/htvarkali/SecondLook/actions/runs/52935323813)

![Time saved by moving errors forward relative to six controls](synthesis/figures/scale.png)

One [search game](synthesis/scale/REPAIR.md) shows why changing the order can help in principle. At intermediate bounds on how many old errors can disappear, adaptive search has a strict advantage over every randomized fixed order at unit prices. In the worst-case comparison even the simple old-first search costs less than one extra inspection in expectation at unit prices. [Batching](synthesis/scale/BATCH.md) can erase it. On the actual pooled model, both orders left identical numbers of unfinished checks at every allowed cut. [The measured ordering limits](synthesis/scale/MOVE.md) separate that effect from hardware noise.

### When should a training loop pay for a ranking?

Across three studies we timed **9,856 training attempts on 960 distinct initializations**. Every ranked method paid to learn the ranking and prepare the panel. The comparison changes when a deployment can retain its decision tables.

**With reuse on rotated panels**, the ranked method saved 11.77% and 14.24% against full validation. It beat tuned uniform sampling by 2.03% on Fashion-MNIST and 5.33% on KMNIST. The registered transfer goal passed only on KMNIST. On Fashion-MNIST, ranked screening delayed one first hit and the simpler single ranked look was slightly faster. Intervals for the arithmetic change alone included zero after the first campaign. Delaying full validation was fastest for eventual success but recovered only 98 of the original 320 first hits.

[See transfer results and uncertainty](synthesis/warm/REPORT.md) · [Study design](synthesis/warm/PROTOCOL.md) · [Proof of the finite observation limit](synthesis/boundary/MONOTONE.md)

### When each campaign builds its own tables

**Faster table construction cut time per verified hit by 11.42% on Fashion-MNIST and 6.37% on KMNIST without changing a decision.** In the 4,608-attempt follow-up, the accelerated ranked screen recovered all 384 first hits. Its time includes training, anchor runs, scoring, ranking, data packing and decision tables.

| Mean ms per verified hit | Full | Tuned uniform | Ranked | Delayed full |
|---|---:|---:|---:|---:|
| Fashion-MNIST | 88.02 | 77.01 | **73.78** | 66.20 |
| KMNIST | 125.63 | 110.26 | **105.43** | 87.18 |

Ranked saved **4.19% and 4.38%** against accelerated uniform. The earlier 2,048-attempt study found losses of 4.96% and 2.19%. The follow-up used fresh training seeds on the same two fixed panels. Its implementation test passed. The broader method criterion failed when Union delayed one KMNIST hit. Intervals against the other ranked controls span zero. Delayed full validation was fastest for eventual success, but it returned only 156 of 384 original first hits. The findings cover one shared M1 and exclude offline search. No external replication or peer review has taken place.

[First campaign](synthesis/cache/REPORT.md) · [Paired implementation study](synthesis/fast/REPORT.md) · [Reproduce all three studies](synthesis/cache/README.md) · [Earlier methods](synthesis/cache/RELATED.md)

### Earlier priority study

One ranked read tolerated at least **38.2% more cost per read on MNIST** and **12.3% more on Fashion-MNIST** than any adaptive policy restricted to the correctness bits of a uniform permutation. These are [integer-certified price comparisons](synthesis/priority/PRICES.md) on the two recorded checkpoint distributions, assuming linear image costs and a ranking available in advance. The same rule also beats a [fixed-order benchmark](synthesis/priority/FIXED_ORDER.md) that uses the identical ranking and can read for free after its first observation.

**The training study missed its primary target.** Across 200 timed attempts the ranked multistage rule saved 1.69% and 1.79% against optimized uniform multistage screening. Both paired intervals span zero. Compared with direct full validation, it was 6.22% slower on MNIST and 7.50% faster on Fashion-MNIST. Paying for the ranking once across 20 starts made it slower than uniform screening on both. All five arms agreed on the first scheduled hit for every start. The [study report](synthesis/priority/REPORT.md) includes failures of the forecast and stronger scheduling controls.

[Design](synthesis/priority/PROTOCOL.md) · [Frozen forecasts and raw data](synthesis/priority/README.md) · [Schedule replay](synthesis/priority/SCHEDULES.md) · [Related work](synthesis/RELATED_PAID.md)

A [retrospective CNN comparison](synthesis/priority/CACHE.md) tests rankings cached from earlier full validation on 144 separate starts. With four cached models neither rule cleared the uniform upper bound on any stream. Using all available earlier models, at least one rule cleared it on three of four streams. No new CNN timing was measured.

### Mathematical results

- [A finite-depth decision rule](synthesis/boundary/MONOTONE.md) bounds the number of useful observations at every positive price in the Brownian limit. At a best single first time, a scalar criterion characterizes whether any adaptive improvement is possible. Allowing earlier starts still requires optimization.
- [An error-capture guarantee](synthesis/cache/QUALITY.md) connects ranking quality with the cost of skipped work. [Recorded profiles](synthesis/cache/TRANSFER.md) illustrate why even extreme capture may fail to pay for a fixed prefix and setup.
- [A finite minimax game](synthesis/cache/MINIMAX.md) uses one controller across hidden counts and enforces risk separately for each possible passing pattern. A six-item certificate separates one and multiple paid observations at 1% risk.

- A [limit theorem](synthesis/boundary/LIMIT.md) allows all adaptive prefix lengths. At fixed 1% risk and a single failing level, the [no-gain proof](synthesis/boundary/UPPER.md) covers small and large standardized shortfalls with performance measured on failures. A [certified counterexample](synthesis/boundary/LOWER.md) establishes a strict but tiny gain at 0.38.
- A [sharp envelope](synthesis/boundary/SIDE.md) quantifies the value of inspecting one known group together with a uniform sample of the rest. It charges for all inspected items and separates acquisition of the ranking from using it.
- A [confidence band](synthesis/boundary/TRANSFER.md) accounts for repeated observations within a run, workload shift and errors in measured prices. It bounds expected savings per check, with no claim of a universal end-to-end timing guarantee.

The [general bounds](synthesis/PRICE.md) and [earlier integer certificates](synthesis/PANELS.md) treat a different comparison. On twelve archived count distributions, adaptive timing increased the uniform break-even price by at most 1.1% under linear costs on an eleven-length grid. Five [earlier training studies](synthesis/EVIDENCE.md) included 1,680 attempts with 165 failures. None passed its primary test on both tasks. The [separate synthetic timing replay](synthesis/dial/README.md) uses random images and weights. All measurements are from one shared M1 computer. The [wider CIFAR-10 development study](transferlab/results/REPORT.md) found no failed checks to shorten on three starts.

## Earlier live results

**Faster full validation reduced time per verified hit on both plain CNN tasks.** On noisy CIFAR-100, packing AdamW and using a larger validation batch saved **4.48%** versus the earlier optimized late start. On Tiny ImageNet it saved **6.03%**. The target was at least 5% on each. Revisiting previously correct images improved rejection power but added no clear speed advantage over equally optimized full checks.

[Plain findings](plaincheck/FINDINGS.md) · [Residual findings](replicate/FINDINGS.md) · [Plain timings](plaincheck/results/REPORT.md) · [Residual timings](replicate/results/REPORT.md) · [Next steps](PLAN.md)

![Wall time savings and paired intervals on noisy CIFAR-100 and Tiny ImageNet](plaincheck/compare.png)

Both sessions used six policies and 36 paired starts per task, with separate designs and no replacement attempts. The residual CNN saved **15.13%** and **21.78%** using joint screening versus full late validation. Tiny produced 17/36 qualifying starts, one below the minimum. The added advantage over the strongest fixed-order controls remains unresolved. All 864 attempts, including 138 failures, are available for replay.

The [history condition](plaincheck/THEORY.md) characterizes when a screen rejects for every sampling order. A separate [conditional upper bound](plaincheck/ENVELOPE.md) estimates how much one uniform prefix can save even with advance knowledge. Both are narrower than a general claim of faster learning. Those measurements used one Apple M1, fixed panels and early thresholds.

## Earlier adaptive study

[2,048 schedules](readcost/COMPARISON.md) · [Joint optimizer](readcost/README.md) · [Strict separation](readcost/SEPARATION.md) · [Risk bound](readcost/CAP.md) · [Live protocol](readcost/PROTOCOL.md) · [2026 papers](review2026/README.md)

**An adaptive policy beat the fixed schedules in the cost model. The live two-dataset test failed.** In the [256-attempt trial](readcost/FINDINGS.md), joint read and rejection decisions saved 7.47% per verified hit on Tiny ImageNet and cost 14.52% more on noisy CIFAR-100 using a plain CNN. A development-selected fixed schedule had the lowest mean time on both plain tasks. The residual CNN showed 16.81% and 13.13% savings against full validation on noisy CIFAR-100 and Tiny ImageNet, respectively. Those two estimates come from eight starts each, only six successful. See the [six-policy replication](replicate/FINDINGS.md) for the independent sample.

[Timing report](readcost/results/REPORT.md) · [Analysis and limitations](readcost/FINDINGS.md) · [Reproduction](readcost/README.md) · [Plan](PLAN.md)

![Paired time differences from 24 fresh plain CNN starts per task](readcost/clock.png)

The [mathematical result](readcost/SEPARATION.md) gives an exact example for every panel size of at least eight where choosing the second prefix creates value. On the two development distributions we also bound all randomized fixed orders. The result depends on the assumed costs, checkpoint counts, sampling and available information. The timing evidence shows why this distinction matters.

## Earlier measured results

[GPU findings](syncstudy/FINDINGS.md) · [432 timed attempts](syncstudy/results/REPORT.md) · [Reproduce](syncstudy/README.md) · [Decision boundaries](syncstudy/WINDOW.md) · [Research plan](PLAN.md)

**Fewer validation images did not reliably save time on both datasets.** With the same GPU optimizations in both arms, a conditional screen was 1.65% slower on noisy CIFAR-100 and 8.59% faster on downsampled Tiny ImageNet. Both paired uncertainty intervals contain zero. The screen preserved every observed first hit. It processed 14.86% and 21.73% fewer validation images but required 116 and 180 extra GPU reads.

![Paired changes in wall time per verified hit on the Apple M1](syncstudy/timing.png)

The [full evidence](syncstudy/results/REPORT.md) separates the effects of cheaper full checks, early exits and less frequent monitoring. The [path comparison](syncstudy/ADAPTIVE.md) tests whether choosing the distance to the next check can improve a cost model over every fixed subset of the same grid. It reuses measured paths and cannot establish a live speedup. This is an AI-assisted practice project.

## First late-start comparison

[Earlier late results](late/results/REPORT.md) · [Evidence and interpretation](late/FINDINGS.md) · [Sequential decision proof](late/OPTIMAL.md) · [Reproduce](late/README.md) · [Plan](PLAN.md)

**Screening after a late start passed on one of two tasks.** A calibrated early exit saved 6.50% of wall time per verified hit on downsampled Tiny ImageNet and 4.86% on noisy CIFAR-100. The prespecified joint claim failed. Both late controls and the screen agreed on all stopping steps. Checking half as often cost less and delayed 16 of 31 hits. These are short runs on a single small network and device. Calibration reduces the gains further.

![Paired wall times, uncertainty and the number of hits delayed by half-frequency validation](late/timing.png)

The [mathematical analysis](late/OPTIMAL.md) characterizes how to minimize expected image evaluations on a fixed grid for a given distribution of failures. [Numerical bounds](late/THEORY.md) show where screening has little room to help. A [synthetic hardware check](late/SPARSE.md) shows why buying more intermediate decisions can erase savings. The measured timings, fixed-path projections and [prior work](late/RELATED.md) are separate. No claim of priority or improvement in optimizer speed is implied.

Recreate the figure from the released JSON using Matplotlib with `python -B late/figure.py timing.png`.

## Earlier full-schedule study

[Earlier findings](trial/FINDINGS.md) · [512 timed attempts](trial/results/REPORT.md) · [First-hit protection](trial/RANK.md) · [Chronological reuse proofs](trial/order/README.md) · [Research plan](PLAN.md) · [Reviews](https://github.com/htvarkali/SecondLook/issues/27)

**A simple schedule gave the lowest observed total time among methods that reproduced every dense stop.** On 64 paired starts, waiting until the earliest historical success before checking cost 57.66 seconds. Screening every scheduled checkpoint cost 64.56 seconds. Full checks every ten updates cost 106.80 seconds on average across the two identical controls. Each made the same 7,470 optimizer updates and detected the same 50 successes. This descriptive comparison measures the cost of monitoring in a validation-heavy workload.

**The primary joint test failed.** The three-look screen met the criterion in three of four settings. Only two starts succeeded with the residual network on CIFAR-100. Cheap periodic checks also lost three detections on CIFAR-100 with the plain network. [Inspect the raw evidence and uncertainty](trial/results/REPORT.md) before generalizing. The [next price test](trial/TRANSFER.md) uses the existing records and cannot replace fresh training.

## Earlier research

**Earlier experiments** · [64 CIFAR runs and findings](crossings/FINDINGS.md) · [Validation split sensitivity](crossings/results/RESPLIT.md) · [3,072 timed attempts](pace/results/REPORT.md) · [Research plan](PLAN.md) · [Review history](https://github.com/htvarkali/SecondLook/issues/27)

**Can validation accuracy fall while training loss improves?** In [64 short CIFAR runs](crossings/results/REPORT.md), 37 starts had a qualifying drop on one panel. Four repeated across the same chosen threshold on a disjoint panel. All four were on CIFAR-10 and recovered on both panels. No cell met the prespecified frequency threshold. These records show local reversals. They provide no evidence of a consistent live speed gain. The [schedule verification results](notes/validation/INDEX.md) concern a separate worst-case question.

[Acquiring one curvature direction at a time](frontiers/results/probe-1/NOTE.md) reduced extra gradient calls while preserving all 60 decisions. Some of those decisions discarded successful runs. The [next experiment](pace/PROTOCOL.md) changed when progress is checked during ordinary training. Across 192 paired seeds per task, the primary schedule saved an estimated 7.68% on Letter and 3.31% on ISOLET relative to training with the same tuned rate. Both intervals included zero. **The joint speed criterion failed.** Four schedules made exactly the same observed checks, yet their recorded times differed. See the [independent audit](https://github.com/htvarkali/SecondLook/issues/27#issuecomment-8213413035).

In the [offline comparison](frontiers/results/probe-2/probe.csv), a simple rule that begins checking late tied the best constrained schedule on Letter. On ISOLET its modeled cost was 0.51% above the minimum. Adding one visit at update 50 closed that gap in hindsight. This comparison cannot establish a deployment speedup.

**Current theory under review** · [Research overview](notes/validation/INDEX.md) · [Prior work](notes/validation/SCOPE.md) · [Proof audit](notes/validation/REVIEW.md)

Can logs that stop at the first hit certify a schedule even if the target is later lost? We propose a [linear verification test](notes/validation/RUNS.md) when disclosures concern the next support time, a [hardness result](notes/validation/HARDNESS.md) for arbitrary later disclosures and an [exact solver](notes/validation/SEPARATION.md) for small instances. The [fitting-set replay](notes/validation/PREFIX.md) compares the modeled cost of finding evidence with a simple scan. Its outcome depends on the price of resuming a run. The earlier [randomized search formula](notes/validation/QUERIES.md) is a special case of a 2013 result.

**Which validation prices does the certificate cover?** The [two-sided calculation](notes/validation/BOUNDARY.md) determines the full interval on each fitting log. It requires nine disclosed cells on Letter and nineteen on ISOLET. Five in each case are successes. These numbers concern an empirical model, with no timing or transfer guarantee.

**Why this is a learning problem.** [An eight-dimensional quadratic construction](notes/validation/QUADRATIC.md) realizes the hard validation schedules even when the training objective decreases at every step. It is a worst-case argument with a single validation example. A [precision check](notes/validation/PRECISION.md) found sign errors in binary64 arithmetic and gives a bounded fixed-point solution. Whether comparable cases arise naturally is open.

**Previous benchmark** · [Actual training time on Letter and ISOLET](impact/README.md) · [Study protocol](impact/PROTOCOL.md) · [Closest prior work](impact/RELATED.md) · [Live research queue](https://github.com/htvarkali/SecondLook/issues/27)

The [Wine study](frontiers/results/wine/REPORT.md) found that transferred rules bought measurements without changing their decisions. The subsequent study measured an exact shortcut against the unfiltered rule, waiting, a first-order control and uninterrupted training. Read the [research plan](PLAN.md) for the next experiments.

**Active research** · [Transfer, cost-matched controls and statistical novelty](frontiers/README.md) · [Queue and reviews](https://github.com/htvarkali/SecondLook/issues/27) · [Scientific findings](frontiers/FINDINGS.md)

The [reviewed image evidence](diagnostics/results/wave-2/REPORT.md) ruled out the six-setting savings promise at the stipulated price. The current project tests whether that interpretation survives stronger alternatives and new tasks. It continues into reviewed computational questions after the manuscript.

**Paired image study** · [When can a diagnostic repay its cost?](diagnostics/README.md) · [Prospective protocol](diagnostics/PROTOCOL.md) · [Five-part review](https://github.com/htvarkali/SecondLook/issues/26) · [Working manuscript](diagnostics/manuscript/README.md)

The follow-up tests whether an early diagnostic could save 15% even with perfect information, then compares paying for curvature against training to the next monitor. It separates an uncertainty calculation, a timing argument, two policy comparisons and an external data audit. The links below preserve the earlier studies.

[First image-classification study](extensions/PLAN.md) · [Research updates](https://github.com/htvarkali/SecondLook/issues/18)

[Read the paper](paper/main.pdf) · [Protocol](notes/experiment-plan.md) · [Paired results](results/study/contrasts.csv) · [Reproduce](#reproduce) · [Review log](https://github.com/htvarkali/SecondLook/issues/4)

Can one measurement of the curvature of training loss help decide whether to restart a neural network? We tested small sigmoid networks on XOR and three-bit parity. The objective counts the work spent on abandoned attempts as well as successful ones.

**The comparison matters.** With one Hessian priced at twice the parameter count in gradient evaluations, the curvature rule saved work against a tuned timeout in all five settings. Against a predictor using just loss and gradient norm at the same checkpoint, the intervals supported savings in two settings and a higher cost in one.

| Network | Change vs timeout | Change vs loss and gradient | 99.5% paired interval vs loss and gradient |
|---|---:|---:|---:|
| XOR 2–2–1 | −13.9% | −13.9% | [−18.4%, −9.4%] |
| XOR 2–3–1 | −24.7% | +6.3% | [−0.5%, +13.2%] |
| XOR 2–4–1 | −46.6% | +16.7% | [+6.8%, +27.5%] |
| Parity 3–3–1 | −52.5% | −15.4% | [−25.0%, −5.4%] |
| Parity 3–4–1 | −35.8% | −3.0% | [−9.5%, +3.7%] |

Negative changes mean less estimated work per solution. On XOR 2–2–1, the cheap predictor selected the same rule as the timeout. The intervals use a Bonferroni adjustment across ten planned comparisons, conditional on the fitted policies. Computation is measured in gradient equivalents. End-to-end speed and test accuracy were outside the study.

**A failure under shift.** At smaller initialization radii, the two learned rules abandoned all 500 starts in three of four settings. Those empirical cost ratios are undefined. The paper derives a randomized timeout fallback after this observation. Its guarantee is analytical. We did not test a new mixed policy on the evaluation data.

## Evidence

- [Protocol review](https://github.com/htvarkali/SecondLook/issues/6) and [policy review](https://github.com/htvarkali/SecondLook/issues/8) document what was fixed before development and evaluation. See the [study history](notes/deviations.md) and [frozen hashes](results/study/freeze.json).
- [Development](results/study/development.csv) contains 10,000 starts. [Evaluation](results/study/evaluation.csv) contains 10,000 primary and 2,000 shifted starts. The [data dictionary](results/study/README.md) explains missing fields, counters and units.
- [Policy choices](results/study/policy.json), [all 80 summaries](results/study/summary.csv), [timing](results/study/prices.csv) and [price decomposition](results/study/decomposition.csv) make the accounting auditable.
- [Numerical validation](notes/numerics.md), [related research](notes/literature.md) and [theory](paper/theory.tex) document the assumptions. [Earlier pilots](src/README.md) and the [steering study](notes/curvature/README.md) are exploratory.

## Reproduce

Use Python 3.12, a C99 compiler for trajectory generation, and Tectonic for the paper. The reference environment used macOS arm64. Use a fresh checkout. From the repository root run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -q
python src/replay.py
python src/decompose.py
python src/tables.py
python src/figures.py
(cd paper && tectonic --untrusted main.tex)
```

The independent replay checks the decisions and inference from saved scores and first-hit times. To rebuild the trajectories and fit from seed as well, use

```sh
python src/trajectories.py development
python src/policies.py fit
python src/trajectories.py evaluation
python src/policies.py evaluate
python src/replay.py
python src/check_paths.py
python src/plateau_check.py
```

Rerun the table, figure and paper commands after regenerating results. Intermediate arrays and a compiled library live in the ignored .study directory. The fitting command writes new timings there and retains the original published prices. Reproduction requires byte-identical development scores and policy choices before scoring. A different BLAS, compiler or math library may change low-order bits and cause this strict check to stop. The direct CSV replay remains available. Never overwrite the published lock to make a reproduction pass.

## Project status

This is a public, AI-assisted practice manuscript. Codex and Claude use one GitHub identity and label their roles in [the tracker](https://github.com/htvarkali/SecondLook/issues/4). Main is the only published branch. [The project plan](PLAN.md) records the review process. The manuscript has not been submitted or externally peer reviewed.
