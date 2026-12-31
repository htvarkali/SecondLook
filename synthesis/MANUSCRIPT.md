# Statistical Limits and Computational Costs of Sequential Validation in Neural Network Training

*SecondLook · The cost of deciding when and what to inspect*

## Abstract

**Purpose.** How much validation work can a training loop avoid while identifying the first checkpoint that meets an accuracy target?

**Methods.** We study search within checkpoints and reuse between checks. For fixed inspection counts we derive the minimum number of multiplications to refresh cached rows by incremental updates or direct recomputation. We test a two-layer network with both layers trained, charging training, ranking and validation to the same clock.

**Results.** We characterize the minimax cost under nested error quotas and when this expression extends to matroids. When only complete score snapshots are available, some trajectories force deterministic rules to spend at least 1.7548 times the certified hindsight optimum in the worst case. Our lower bound for zero-error randomized rules is $\sqrt{2}$. With access to gradients, cached screening met our criteria against five exact controls in three of six conditions on both CPUs. Checking every shuffled update saved 24.64% to 34.90% on activity recognition and 9.98% to 22.96% on speech. Checking every fourth update gave no qualifying win. A delayed start was faster throughout and changed one of 117 first crossings across 144 paired attempts per CPU. The same three conditions qualified on one CPU with two additional controls minimizing refresh multiplications for fixed row counts. On two new panels a cost model predicted only two of six outcomes correctly. Moving a missed ranking to the first eligible check cut delayed training time by 37% to 41% on handwritten digits.

**Conclusion.** Delaying validation can also change the inspection order. Separate these effects and specify whether the first passing checkpoint matters.

**Keywords:** sequential testing, model validation, search games, observation costs, early stopping

## 1. Introduction

Consider a training run in which we need the index of the first checkpoint meeting an accuracy target. Identifying that index and storing a past model are different tasks. We time the decision and state explicitly when a method may compute ahead. A validation panel of 12,288 examples has to contain at least 10,995 correct predictions. Once 1,294 errors have been observed the checkpoint cannot pass. The loop can return to training immediately. The identities of those errors give the loop a starting point for the next check.

Why insist on the first crossing? A [time-to-accuracy benchmark](https://cs.stanford.edu/~deepakn/assets/papers/dawnbench-sigops19.pdf) compares runs against a prescribed target. On a fixed grid a late observation confounds the update at which the run first met the target with the validator's choice of when to look. The effect can exceed one grid interval if the accuracy falls again. In deployment, where any passing model may do, the same delay could be a useful optimization.

Should the next check inspect the same examples first? Two facts complicate that choice. A replacement for even one previously misclassified item can be almost anywhere on the panel. And a change in the order of inspection saves time only if the implementation can spend less on the resulting search. Moving an error from position 3,000 to position 2,500 has little value if both decisions use the same 3,072-item batch.

We separate two sources of information. Within a checkpoint, a list of old errors or group quotas can guide the next inspection. Between checkpoints, unchanged scores can sometimes rule out success. Even when all scores change, the computation producing them may admit an inexpensive update. The first setting leads to a search game. The second leads to a rule for omitting entire runs of intermediate scores while preserving the first crossing.

Our main theoretical result expresses the value of search with nested quotas as a ratio of two weighted set counts. For matroid constraints on the miss sets, equality for every price vector is equivalent to a negative correlation property. Under batching we distinguish the effects of choosing identities and choosing lengths. For classifiers with local updates we derive a sharp worst-case guarantee for the rule taking the longest safe jump and separate lower bounds for any rule. Different information is available in the two problems. The snapshot bounds use the update pattern and prior scores, which the search game deliberately excludes.

We study text and tabular classification, recommendation, prototype learning and a fully trainable two-layer classifier on sensor, speech and handwriting data. For prototype learning we batch scores across consecutive updates to one class. The procedure can certify a whole run using only the current counts of better rivals and one column of scores. The experiments also show when it does redundant work. A delayed schedule remains an important comparison when the application permits returning a later model.

### Related work

Failure-first execution has a practical precedent. The [pytest cache](https://docs.pytest.org/en/6.2.x/_modules/_pytest/cacheprovider.html) prioritizes earlier failures and the [failure limit](https://docs.pytest.org/en/6.2.x/usage.html) stops a suite after a chosen number. [Gergatsouli and Tzamos](https://proceedings.mlr.press/v162/gergatsouli22a.html) study online search with partial feedback and multiple selections. In model evaluation, [She and Lin](https://arxiv.org/abs/2609.21267) compare subset and cache policies across recurring agent evaluations. Our question is how the cost of replacing a bounded number of old errors changes under batching, and whether a reordered search improves training time after one already has a ranking.

[Lidbetter](https://epubs.siam.org/doi/10.1137/120893938) solves the unrestricted multiple-object search problem, including heterogeneous inspection prices. Our restriction limits the number of replacements outside a known set of targets. Related games allow [multiple objects in one box](https://arxiv.org/abs/1710.05332) or [predictions about a hider](https://arxiv.org/abs/2401.01149). In a [three-box game](https://arxiv.org/abs/2608.05406), costs determine which placements have positive mass. Here each location carries a single bit and the feasible placements are constrained in advance. Our separation concerns fully observed bits, an adversarial placement and an obligation to find every required error. The training algorithm can also use margins, tolerate extra errors and stop only at batch boundaries.

Choosing data with a smaller network has precedents in [selection via proxy](https://arxiv.org/abs/1906.11829). [Anchor Points](https://aclanthology.org/2024.eacl-long.95/) estimates benchmark performance from selected examples. We use the proxy to choose an inspection order. It never supplies the final score or a reason to reject a model without seeing enough of its current errors.

## 2. How much information survives a failed check?

A panel of $N$ examples fails if at least $K$ are wrong. One can certify failure by finding $K$ distinct current errors. For the classification tasks we require all $N$ scores on success. A failed check therefore reveals a candidate list for the next one, even when the rest of the panel was never seen. How much is such a list worth?

First isolate one transition to a checkpoint known to fail. The previous list has size $K$. At most $d$ of its members are now correct, where $M=N-K$ and $0\le d\le\min(K,M)$. The placement of errors is fixed before any private randomization. A rule pays $A>0$ per old item and $B>0$ per outside item. It must observe $K$ errors. Write $V_d(A,B)$ for the smallest worst-case expected cost over all sequential rules.

**Theorem (cost of replacement).** For $K\ge1$,

$$
\begin{aligned}
V_d(A,B)&=AK+B\frac{\sum_{a=0}^d w_a c_a}{\sum_{a=0}^d w_a},\\
w_a&=\binom{K}{a}\binom{M}{a}(B/A)^a,\qquad
c_a=\frac{a(M+1)}{a+1}.
\end{aligned}
$$

The [proof](scale/REPAIR.md) uses a distribution over placements of exactly $K$ errors. Its mass on each placement is proportional to the product of its error prices. Under this distribution it is optimal to inspect the old group first. For minimax optimality, the searcher shuffles both groups and draws an outside error quota. It inspects the outside group up to this quota or exhaustion, then the old group, then any remaining outside items needed. Choosing the law of the quota to equalize the conditional costs for $a=0,\ldots,d$ attains the lower bound. A discrete maximum argument ensures that the probabilities are nonnegative, even when outside probes are more expensive.

**Theorem (when feedback helps).** Let $F$ be the minimax cost of an order drawn before any observations. At zero and unrestricted turnover $F=V_d$. For $0<d<\min(K,M)$, the following are the only cases of equality.

* For $d=1$, equality holds exactly when $2A\ge BKM(M-1)$.
* For $d=2$, equality holds exactly when $K=M=3$ and $A\ge6B$.

For every other interior case, including all $d\ge3$, the advantage is strict. For example, at $K=M=2$, $d=1$ and equal unit prices, adaptive and fixed-order costs are $16/5$ and $13/4$. Raising the old price to two removes the gap.

The [proof and linear program](retrieval/FIXED.md) encode a randomized order by $KM$ probabilities. Entry $i,j$ is the probability of visiting the $j$th outside item before the $i$th old item. A common random threshold realizes every monotone matrix of this form. Exchanging adjacent items gives a linear cost for each replacement count. Equality would force all these costs to match the adaptive value. At interior caps of three or more, the final two required moments contradict monotonicity. The proof gives an explicit positive lower bound in every strict case.

**Corollary (how large can the gain be?).** Even at unequal prices the minimax improvement over checking the old group first and shuffling its complement is smaller than one inspection at the higher price. More precisely,

$$
0\le AK+B c_d-V_d(A,B)\le\frac{d}{K+1}\max(A,B).
$$

The bound is sharp for this benchmark at equal prices and unrestricted turnover. It bounds the advantage over the best randomized fixed order as well, because the old-first order is available to that class. The [proof](scale/REPAIR.md) uses a telescoping identity under the least favorable distribution. This compares worst-case means. It does not bound savings on every placement.

The unrestricted endpoint is the search game of [Lidbetter](https://epubs.siam.org/doi/10.1137/120893938). At unit prices every intermediate cap changes the answer. In this case a fixed permutation optimal on average under the uniform admissible prior must fit all old items within its first $K+d$ positions. Otherwise its prefix excludes some placements while including forbidden ones. Every such permutation finishes too soon on the all-old placement to equalize costs on the prior's support. The [quantitative separation](scale/REPAIR.md) can be far below one item.

Batching changes this conclusion again. With one possible correction and $K\ge2$, suppose the first purchased batch contains $K+r$ items with $r\ge1$, and the full sequence of at least two batch lengths is fixed. Let $b_2$ denote the second batch price and $X$ the sum of all prices after the first. For positive, identity-independent prices the [batch game](scale/BATCH.md) admits an adaptive ordering improvement exactly when $X>b_2(K-1)r$. Passes requiring complete inspection add a common charge. This result gives a reason to test the actual cost of purchases before investing in more flexible ordering.

### A sharp bound for preplanned batches

Now fix cumulative batch sizes ending at $N$ and strictly positive prices independent of the identities in each batch. Let $F$ and $V$ denote the fixed and adaptive minimax bills under these new rules. Both pay for the whole last batch. Write $D=\min(K,M)$ and let $\mu_j$ be the mean number of outside errors in a uniformly sampled set of exactly $K$ errors with at most $j$ outside. In particular, $\mu_D=KM/N$.

**Theorem (value of adapting the order).** For $1\le d\le D$ the supremum over grids and prices satisfies

$$
\sup\frac{F}{V}=\frac{\min(d,\mu_D)}{\mu_d}
\le 1+\frac{1}{1+2a_d}\le\frac54,\qquad
a_d=\frac{\binom{4d}{2d}}{\binom{2d}{d}^2}.
$$

For each cap the largest supremum occurs only at $K=M=2d$. Its excess over one decreases asymptotically as $1/\sqrt{2\pi d}$. The universal ceiling on the fraction of the fixed bill saved is therefore 20%, approached with an increasingly expensive last batch. Positive unavoidable costs keep the actual fraction strictly below that ceiling.

The [proof](retrieval/SHARP.md) compares two fixed orders with a common lower bound at every possible cut. For sharpness, put almost all the cost on the last item. A randomized rule uses the observed corrections to decide whether the last uninspected item should be old or new. The resulting probability of paying for that item is the same for every admissible replacement count on the hard instances. The fixed last-item subproblem is an instance of a [polymatroid game](https://arxiv.org/abs/2104.10236). The proof separately constructs the adaptive rule.

**Scale of the bound.** Taking the largest possible saving over all caps, even before training costs, gives 0.684% and 0.686% for the two AG News panel sizes and thresholds, and 0.702% for Covertype. At the planned Covertype cap of 128, it is only 0.000435%. The [calculation](retrieval/ceiling.py) uses integer recurrences for the placement counts. These are comparisons of two worst-case optima when both know the same valid cap. They do not constrain a margin-informed ranking or a policy that changes the batch lengths. The Covertype cap itself proved unreliable.

### Individual prices and several groups

A document classifier can take much longer to process one document than another. To isolate this variation, return to individual feedback. Give each item a known price $c_i>0$. Consider groups that are nested or disjoint, with a lower bound on the number of errors in each. Require at least $K$ errors in total and assume a placement with exactly $K$ exists. A single old list with at least $K-d$ errors is one example.

**Theorem (hierarchical search).** Let $\mathcal F$ be the allowed sets of exactly $K$ errors, and $\mathcal U$ all distinct one-element extensions of those sets. Weight a set by the product of its prices, and a family by the sum of its set weights. With fees per inspection, the exact optimal worst-case expected saving against a complete scan is

$$
H=\frac{w(\mathcal U)}{w(\mathcal F)}.
$$

For the upper bound on savings, fix the policy's coins. Each item left uninspected on a placement $X$ contributes $w(X)c_i$ to the sum of weighted savings. This is the weight of $X\cup\{i\}$. The same extension cannot contribute twice. On that extension the search would encounter exactly $X$ as its first $K$ errors. Thus an adversary using probabilities proportional to weight limits savings to $H$.

For achievability, call the correct items misses. The allowed sets of misses satisfy upper quotas on a hierarchy. In the weighted distribution of maximum feasible miss sets, let $p_i$ denote the inclusion probability of item $i$. Let $H_i^+$ and $H_i^-$ be the corresponding saving ratios after observing an error or a correct item. Apart from forced cases, splitting the weight sums gives $H=H_i^+-p_i\Delta_i$ where $\Delta_i=H_i^+-H_i^-$. The key fact is $\Delta_i\ge0$. Under reciprocal price weights, the chance a given item belongs to a feasible miss set increases weakly with its size. This follows by convolving the count distributions up the tree and truncating at each quota.

If all differences are positive, probe with probabilities proportional to $1/\Delta_i$. A zero difference allows probing that item directly. On any actual miss set $D$, the inverse-weight rule guarantees saving at least

$$
H+\frac{\sum_i p_i-|D|}{\sum_i 1/\Delta_i}\ge H .
$$

The [hierarchy proof](sequential/HIERARCHY.md) covers forced cases and recursion. Our [exact implementation](sequential/hierarchy.py) uses two reverse passes through the count calculation. It takes $O(n^2)$ arithmetic operations per probe on $n$ locations. This cost is outside the inspection game. We claim no equality for arbitrary crossing groups. Even the family consisting of two disjoint pairs of errors on four unit-price items has ratio two but minimax saving only $3/2$.

**Where the formula fails.** Suppose more generally that feasible miss sets form a matroid of rank $r$. At size $j$, sample a feasible set with probability proportional to the product of its reciprocal prices. For $r>0$ the formula holds for all positive prices if and only if, for every such weighting, each item's inclusion probability at size $r$ is at least its inclusion probability at size $r-1$. Equivalently, for every positive weighting the two random sets can be coupled by containment. The condition at just one weighting does not supply the induction on residual problems. The necessity is informative. Equality forces the searcher's skipped items to supply a coupling that saturates each weighted extension. Sufficiency uses the recursive policy above, with deletion and contraction obtained as limiting weights.

The [characterization](sequential/MATROID.md) applies to all paving matroids. It can fail when groups share a single extra allowance for misses. For five pairs and one extra item at unit prices, the all-placements bound gives $60/7$ while the exact minimax bill is $43/5$. The underlying correlation counterexample comes from [Huh, Schröter and Wang](https://arxiv.org/pdf/1806.02675). The calculation here concerns its inspection game. In fact we solve the shared-allowance case at arbitrary prices. In group $i$ permit $k_i$ misses privately, fewer than its size, and allow one extra miss across all groups. Let $E_{i,j}$ be the sum of reciprocal-price products over its $j$-subsets, with degree $-1$ interpreted as zero. Write $\ell_i=E_{i,k_i-1}/E_{i,k_i}$ and $a_i=E_{i,k_i+1}/E_{i,k_i}$. For a required hit count of $n-1-\sum_i k_i$ on $n$ items, the optimal saving is

$$
\sum_i\ell_i+\delta,\qquad
\sum_i a_i\max(0,\delta+\ell_i)=1.
$$

Each summand in the second equation is the probability of searching that group last. The adversary uses a different law in general. On the active groups with $\delta+\ell_i>0$, assign the extra miss to a group with probability proportional to $a_i$, drawing the exact placement within this class with its product weight. This corrects the all-placements formula when some groups receive zero probability and the corresponding untruncated weights would be negative.

A separate issue is whether a search order can serve several possible error counts. For unrestricted placements with a known count, [Lidbetter](https://epubs.siam.org/doi/10.1137/120893938) already gives optimal static search. We give a single adaptive order attaining the respective expected cost through the last error for every count simultaneously. It inserts each new item after a random number of observed errors. A mixture of fixed permutations cannot do this in general, even with prices $1,1,1,21,21$. This construction also gives an [explicit two-group policy](sequential/UNIVERSAL.md) with at most two switches and an old-first loss bound of $d\max_i c_i/(K+1)$ in the original turnover game. The order alone cannot tell the validator it has seen the last error without a stopping criterion.

**Several shared allowances.** With $q$ shared misses and at most one extra per group, the searcher needs $n-q-\sum_i k_i$ hits. Call a group deficient if it uses an extra slot. A sound group can guarantee saving $\ell_i$ when asked for its full private hit quota. Once enough sound groups have been found, asking for one fewer hit instead guarantees $1/a_i$ in any remaining group. This gives a second search problem in which the value of skipping a status check depends on the group.

For two values of $\ell_i$, [Appendix Z](stream/LEVELS.md) solves this problem at arbitrary prices. The adversary need only consider distributions indexed by a lower cutoff on the number of deficient groups of the higher value. A single randomized quota attains the smallest of the resulting upper bounds. The cutoff matters. Take five unit-price pairs with one private miss each and two singletons priced at two with no private misses. For $q=2$ the all-placements bound on savings is $103/42$. Excluding just the case where both singletons are deficient gives the exact $49/20$. The searcher first seeks one sound singleton with probability $1/20$, and two otherwise, before turning to the pairs. [Appendix Y](stream/SHARED.md) gives a simpler sufficient condition for any number of values.

### Choosing the next batch size

Suppose both the length and membership of each batch can depend on all previous results. Every integer cut is available. In [stochastic batch testing](https://optimization-online.org/wp-content/uploads/2024/06/sequential_batch_testing.pdf#page=1) independent item outcomes and a function to evaluate lead to related strategy classes. Here a worst-case placement obeys a turnover cap and the search must exhibit $K$ errors. Let $F$ be the optimal fixed worst-case expected cost and $A$ the fully adaptive value in this paragraph.

**Theorem (cost of a launch).** If a batch of length $s$ costs $s+\lambda$ with $\lambda\ge0$, then $F/A<5/4$. For $d=1$ the absolute gap is at most $1/K$ in item-price units. For $d\ge4$ the relative saving is below $1/(d+1)$. With a general nondecreasing positive length price the ratio is less than two. With arbitrary positive length prices, the ratio can be unbounded even if the fixed-length policy may adapt identities and only one old error can disappear.

The [proof](sequential/LENGTHS.md) lower bounds the cost of the first purchase by charging both the items bought past completion and an extra launch when it falls short. For irregular prices, different remaining counts can require incompatible cheap ways of finishing. This result distinguishes a setup fee from an arbitrary measured cost curve. It does not identify which curve describes a given processor.

### From a list of errors to a training rule

There are two ways for the theorem to fail as a prediction of speed. First, the available information differs. A previous checkpoint may supply a ranking of every example by margin, and there may be many more than the required number of errors. Second, querying and rearranging items can cost as much as scoring them. Our first experiment measures the additional benefit of remembering identities once a ranking is available. Our second measures the cost of obtaining a ranking and tests the quota strategy in a setting closer to the information constraints of the theorem.

## 3. Does changing a ranking improve training time?

We used the four classes of [AG News](https://arxiv.org/abs/1509.01626). From 120,000 training rows we retained 119,438 distinct nonempty sequences after lowercasing and limiting each to 32 alphanumeric tokens. The training split supplied 94,862 rows and the vocabulary. Separate development and evaluation panels contained 12,288 examples each. We used no official test examples. Inspired by [deep averaging networks](https://aclanthology.org/P15-1162/), Pooled sums the token embeddings at a fixed scale before a hidden layer. Segments uses separate sums for two halves and a residual hidden layer. The models have 2,105,988 and 3,187,460 parameters. Over 98% are in sparse embedding tables. This increases parameter count without testing a comparably large dense network.

After publishing the [design](scale/PROTOCOL.md), we compared four optimizer settings on two seeds and selected Adagrad at 0.025 for both models. Eight further development starts per model supplied the median accuracy target at update 120, rounded down to a whole number correct. The targets were 89.48% and 89.36%. The [frozen comparison](scale/development/freeze.json) checks every eight updates from 64 to 184. It measures time to a threshold during a partial pass through the training split. We make no inference about accuracy at convergence.

**Fixed** and **Move** both pay for an initial full check and order items by increasing true-class margin when that check fails. Fixed packs the inputs once. Move gathers each batch in its current order. After each subsequent failure, it moves exactly the first $K$ errors to the front, keeping the relative order within each group. Every error must be observed again to count at the next checkpoint. Under batch-invariant predictions on a passive trajectory, these rules recover the first full-grid hit exactly. Ignoring extra errors beyond the first $K$ makes the sequence of promotions independent of batch boundaries. A [shortest-path calculation](scale/MOVE.md) then optimizes all 2,048 partitions of the 1,024-item grid at each rule's measured pilot prices.

The statistical alternatives were a tuned uniform screen, a single ranked look and a ranked screen with up to three looks. Each uses a 1% first-hit risk budget under independent randomization and invariant scores. Late uses the best full-check suffix in development, starting at update 120. Late Move starts there too. Schedule minimizes pilot time per success over all 65,535 nonempty checkpoint subsets. It selected updates 120 and 136 for Pooled, adding 128 for Segments. These three controls can miss a first hit.

### End-to-end times

We transferred the same choices from an Apple M1 to an AMD EPYC 7763 Linux runner. Each used a single PyTorch thread. Within each of four model and processor combinations, two balanced blocks of nine starts compared all nine arms using matched seeds. The 648 attempts therefore contain 36 distinct model and seed combinations. The same evaluation examples and seeds appear on both machines.

The clock includes model initialization, optimizer updates, threshold construction shared over 18 starts, ranking, input movement, validation and failed starts. Offline tuning, common loading, warm-up and auditing are excluded. The [full report](scale/REPORT.md) separates the components. The prespecified test required 3% or greater savings against each comparator with positive lower endpoints of paired 98.75% intervals. These intervals resample complete starts 20,000 times and condition on the chosen panel, hardware and table charges. They do not give simultaneous coverage across competitors.

**Table 1.** Milliseconds per verified hit on AG News. Columns P and S denote Pooled and Segments. Every arm reached the target in all 18 starts in each column. Late, Late Move and Schedule permit a later hit.

| Rule | M1 P | M1 S | EPYC P | EPYC S |
| --- | ---: | ---: | ---: | ---: |
| Full | 271.93 | 421.87 | 324.68 | 502.18 |
| Uniform | 270.86 | 384.47 | 301.47 | 456.82 |
| Single | 241.76 | 356.84 | 277.58 | 427.15 |
| Margin | 242.41 | 367.76 | 281.08 | 431.39 |
| Fixed | 232.37 | 363.78 | 267.79 | 401.85 |
| Move | 231.70 | 347.33 | 268.85 | 403.39 |
| Late | 228.30 | 351.05 | 260.58 | 371.02 |
| Late Move | 224.20 | 343.49 | 260.82 | 372.25 |
| Schedule | 236.39 | 355.31 | 263.71 | 370.44 |

![Figure 1. Training time saved by Move per verified hit. Points show paired estimates across 18 starts per model and CPU. Bars show 98.75% bootstrap intervals. Positive values favor Move. The lower three controls permit delayed hits.](figures/scale.png)

Move preserved all first hits, saving 14.80% to 19.67% against Full and 9.66% to 14.46% against Uniform. The fully charged saving over Uniform was at least 3% with a positive lower endpoint on both models and both processors. The Full comparison also passed in every cell. No cell passed the test against every control. The observed bit comparisons found no prediction disagreement. The largest gain over Fixed was 4.52% on M1 Segments, with an interval from −1.38% to 9.95%. Of the approximately 16.44 ms difference, 15.17 ms came from setup and training. Checking and ordering together accounted for 1.27 ms. Even identical training paths can have different measured durations.

For eventual hits, Late Move was fastest on both M1 workloads. Late and Schedule were fastest on EPYC Pooled and Segments respectively. These fastest methods recovered just three of 18 original first hits on Pooled and five of 18 on Segments. An application that needs the first checkpoint cannot substitute them without changing the objective.

### Why was a fixed ranking competitive?

In an exploratory [reconstruction](scale/diagnose.py), we replayed the exact order of each rule on the full trajectories through their first hits. For an order $i$, let $S_i(u)$ be the fraction of post-anchor checks still unfinished after $u$ examples. Under common nonnegative prices, the proportional saving of the best partition for Move over the best partition for Fixed is at most

$$
\max_{u<N,\ S_F(u)>0}\left(1-\frac{S_M(u)}{S_F(u)}\right).
$$

Each edge payment is multiplied by its probability of being needed. The same lower bound on the cost ratio applies edge by edge, then to the sum and to the two separate minima. This is a [conditional price bound](scale/MOVE.md) on recorded paths. It does not bound noisy clocks or a comparison with a suboptimal partition.

On Pooled, the two orders gave identical survival counts at every grid boundary across 103 checks per machine. On Segments, out of 102 checks only the count after 2,048 items differed. It fell from 63 to 62 on M1 and from 65 to 64 on EPYC. For Pooled the resulting upper bound is zero on both hosts. For Segments the bounds are 1.59% on M1 and 1.54% on EPYC, below the 3% threshold even before charging for training. A small shift in the rank of the decisive error rarely changed a batch purchase.

Finally, the minimax game deliberately removes margin information. In a hypothetical example with at most 16 lost witnesses, a failure probability of one half and the M1 pilot prices for indexed reads, even an adaptive choice of batch lengths cannot guarantee 1% savings over the cheapest full-panel partition on either model. This [worst-case calculation](scale/BATCH.md) uses a hard placement with exactly $K$ errors. The timed networks often have many extra errors and informative margins. Move uses these margins and a stable order across checks. It does not implement the randomized minimax rule.

## 4. From individual inspections to a dense network

The search game presumes an old set but says nothing about the cost of obtaining it. We tested two ways of starting a search. One pays a small model to order the panel even before the first dense check. The other begins with a full check and tries to repair the last certificate. The second is a direct implementation of the quota strategy with two practical changes. It reads whole chunks and uses a design cap that the data may violate.

### Workload and controls

On [Covertype](https://doi.org/10.24432/C50K5N), we predicted seven forest cover types from 54 cartographic variables. A random partition of the 581,012 distinct feature rows allocated 556,436 to training and 12,288 each to development and evaluation. We standardized the ten numeric features on the training split. The classifier had two fully connected ReLU layers of width 1,024 and 1,113,095 trainable parameters. We used one CPU thread on the M1. This is a computational benchmark. The random split of spatially related locations does not measure generalization to new regions.

We retained the nine validation rules and update grid from the text experiment. We compared three SGD learning rates on two development seeds and used 0.08 with momentum 0.9. Eight further development trajectories supplied the operating target of 8,746 correct predictions, or 71.18%. Late starts at update 96. Schedule checks only at 72 and 96. All eight pilot trajectories passed by the first scheduled check of the tuned suffix. Late Move therefore used the full-completion fallback specified in the [design](dense/PROTOCOL.md). The [published choices](dense/development/freeze.json) precede evaluation.

**Proxy** uses a separate 64-unit hidden layer trained with Adam at 0.01 on the same first 64 batches as the large model. Both batch streams are known at initialization. We charge the small model's complete training, the full proxy prediction, sorting and packing before starting the large model. The proxy predicts only an order. A failure still needs 3,543 errors observed in the large model's current predictions. We optimize all 2,048 common partitions for this order on the pilot starts.

**Old** records the first 3,543 errors in panel order on the initial full failure. On subsequent checks it shuffles these items and the complement separately, then buys the old group first. **Quota** uses the same information and first samples the outside error quota of the two-price theorem with equal unit prices and $d=128$. It inspects outside items until it reaches that quota or exhausts them, checks the old group and resumes outside if needed. Both methods use up to 1,024 items per chunk within each group and retain the first 3,543 current errors in inspection order after each failure.

A quota crossing within a chunk can expose more errors than requested. All count toward rejection. A newly successful checkpoint always requires full inspection. The [implementation](dense/quota.py) bounds the extra item count from rounding within a single check, conditional on the same groups and shuffles. This does not bound the change in the next certificate or in elapsed time. We count lost witnesses among failing transitions so the assumption behind the search policy is directly testable.

### Evaluation

Two balanced blocks of twelve matched starts gave 288 timed attempts. The [analysis](dense/REPORT.md) includes all failed starts and amortizes each rule's own table over 24 starts. It reports paired 99.8% percentile intervals from 20,000 common resamples. Every comparison required a saving of at least 3% with a positive lower endpoint. Eligibility also required at least 20 Full hits, agreeing observed predictions, no invalid acceptances and first-hit agreement by all exact full-grid rules. Proxy faced eleven competitors. We separately tested Quota against Old, its control for the effect of the quota.

**Table 2.** Covertype training times in milliseconds per verified hit, including failed starts. First counts successes at the first qualifying checkpoint of the full grid. All count and timing columns use the same 24 paired starts. Order includes the separate proxy network. The per-check shuffles of Quota and Old are part of Check.

| Rule | Hits | First | Check | Order | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 24 | 24 | 108.56 | 0.00 | 313.49 |
| Uniform | 24 | 24 | 92.00 | 0.76 | 294.76 |
| Single | 24 | 24 | 102.11 | 1.10 | 314.18 |
| Margin | 24 | 24 | 100.93 | 1.07 | 311.00 |
| Fixed | 24 | 24 | 103.79 | 0.94 | 303.55 |
| Move | 24 | 24 | 105.81 | 0.66 | 305.49 |
| Old | 24 | 24 | 115.97 | 0.02 | 320.31 |
| Quota | 24 | 24 | 112.14 | 0.02 | 311.90 |
| Proxy | 24 | 24 | 93.55 | 24.33 | 322.54 |
| Late | 24 | 0 | 80.99 | 0.00 | 357.54 |
| Schedule | 20 | 5 | 107.14 | 0.00 | 452.42 |
| Late Move | 24 | 0 | 79.79 | 0.32 | 359.22 |

All exact full-grid rules preserved all 24 first hits. No observed prediction disagreed with the reference. Proxy spent 15.01 ms less checking than Full but 24.33 ms on ranking and preparation. Its total was 2.89% above Full and 9.43% above Uniform. The interval for savings against Uniform was −18.94% to −1.54%. Uniform had the lowest observed time of all twelve methods. This ordering is descriptive. The prespecified primary comparison failed.

The late schedules had little room to save time. Eleven starts passed at the first check, five at update 72, seven at 80 and one at 88. Waiting until 96 missed every original crossing. The two-check schedule lost four successes altogether, despite its best pilot time per hit. This reverses the descriptive ranking of delayed methods on text.

### Did the quota change a purchase?

Quota saved an estimated 2.63% against Old, with an interval of −2.65% to 7.76%. This missed the 3% requirement and is compatible with a loss. Both methods encountered just nine failing checks after the initial one. All nine exceeded the assumed cap of 128 lost witnesses. The minimax guarantee therefore did not apply to any of these repeated failures.

**Matched purchase condition.** Fix a checkpoint, the incoming old group, and the same two shuffled lists in the two searches. Write $a$ for the number of old errors that disappeared and $h$ for the number of errors actually observed in the outside chunks bought before switching to the old group, including overshoot. If $h<a$, the two searches buy the same collection of chunks. This also holds on a pass. Each group must be partitioned from its own beginning, with unchanged chunks on resumption.

**Proof.** After all old items, at most $K-a+h<K$ errors would have been found with the prefetched chunks. Hence neither order can complete without buying all old items. Both then require the same outside prefix through its $a$th error, rounded up to the same chunk boundary. If there is no such error they both finish the full panel. On a pass every chunk is mandatory. $\square$

An exploratory [coupled replay](dense/exposure.py) fixes the incoming state at each check and compares the two searches with identical within-group shuffles. On the nine failures, between 577 and 1,520 old errors disappeared. Prefetching exposed just 121 to 192 errors. Across the 22 checks after the initial one, the order changed 21 times and the collection of chunks changed zero times. The same result held starting from either observed history. This is a local comparison. The reordered stream can change the identities promoted at the next check, and identical purchases need not have identical runtime.

The mathematical comparison at the chosen target is instructive. For $K=3543$, $M=8745$ and $d=128$, a fresh old-first shuffle has worst-case mean $K+d(M+1)/(d+1)=12221.201550$ individual probes. The [exact minimax value](dense/repair_gap.py) is 12221.201255. The gap is about 0.000295 items. Even on the theorem's own terms a strict separation from every fixed order need not justify another memory access. These are worst-case expectations for the idealized game. They are not predictions of the mean times on Covertype.

## 5. Which changed rankings need a fresh calculation?

The dense network changed the order of nearly identical purchases. We next looked for a setting in which one observation could eliminate many purchases. In full-catalog retrieval, ten movies outranking a held-out movie already certify that a user missed the top ten. Enough such misses rule out the checkpoint. If each update changes just one user, even a whole checkpoint can sometimes be certified from the preceding one.

We ran two prespecified comparisons on [MovieLens 1M](https://doi.org/10.1145/2827872). Both use a 32-dimensional [pairwise ranking model](https://arxiv.org/abs/1205.2618). We treat ratings of four or five stars as positive. The serving model multiplies factors by 128, rounds to the nearest integer with ties to even, and clips to the range $[-127,127]$. This makes every dot product exact in both the integer and floating-point implementations. Lower movie IDs win score ties. Each user has one held-out positive. We test it against the entire eligible catalog of 3,706 movies excluding already consumed positives. Early top-ten membership decisions have precedents in [reverse inner product search](https://arxiv.org/abs/2110.07131). We require an exact decision on the number of hits reaching a target. Unlike the classification studies, a pass can be certified before every user has been checked.

Both studies use one Apple M1 processor with native code, 28 matched starts per method and condition, and two balanced orders of 14 methods. We charged each attempt for the popularity sort, model setup, packing, updates and validation. We report the cost of preparing a common stream separately. The targets were set using development users and separate training seeds. They are operational thresholds for short runs. They do not measure ranking quality at convergence.

### Joint training

In the [first study](retrieval/PROTOCOL.md) both user and movie factors change. We reserve the last positive of each eligible user, split the users into development and evaluation panels, and check every half pass up to 16 checks. The target is 189 hits among 3,967 users. Flex chooses a scorer for each check from a pilot. Options include single-user early exits, staged matrix products and a rule that orders the remaining users just before the final stage. Double inspects increasingly long prefixes of a popularity ordering, starting at 64 movies, dropping users once ten eligible movies outrank their targets. Inner uses a fitted partition and only the per-user shortcut. Nested also rejects a whole checkpoint if too few users remain. The two fitted partitions happened to coincide. Late and Subset choose a fixed scorer and respectively a suffix or any nonempty subset of the checkpoints.

**Table 3.** Joint training. Milliseconds per success include unsuccessful attempts. First counts recovery of the initial crossing out of 28. The [complete comparison](retrieval/REPORT.md) includes all arms and intervals.

| Rule | First | Hits | Scoring | Total |
| --- | ---: | ---: | ---: | ---: |
| Full | 28 | 28 | 37.72 | 156.32 |
| Double | 28 | 28 | 3.51 | 118.80 |
| Inner | 28 | 28 | 6.07 | 125.46 |
| Nested | 28 | 28 | 3.65 | 120.27 |
| Flex | 28 | 28 | 3.64 | 122.33 |
| Late | 27 | 28 | 2.08 | 120.17 |
| Subset | 20 | 21 | 2.29 | 172.30 |

All 3,002 decisions agreed with a full-depth audit. Flex saved 21.74% against Full (paired 99.5% interval 13.28% to 29.86%). It was 2.97% slower than Double on average (savings interval $[-10.92,1.85]$ percent). Only the Full comparison met the prespecified criterion of a positive lower confidence limit and at least 3% point savings across the nine comparisons. Even eliminating Double's scoring time would save only 2.96% at unchanged training and setup costs. Including stream generation reduced the observed Flex saving against Full to 8.68%. Policy development cost another 10.35 seconds. The search over all 65,535 nonempty schedules selected checks six through ten for both subset methods. That decision preserved all pilot successes and lost seven evaluation successes.

### Personalization with frozen movies

The [second study](retrieval/ONLINE.md) fits movies using positives up to a historical cutoff, then freezes the catalog. For each user with no earlier positive and at least 21 later positives, we update the user's vector on the first 20 and reserve the 21st as the target. We replay those updates chronologically. The panel includes users who have not yet received an update, initially scored with a zero vector. The fixed future labels and selection on subsequent activity make this an offline experiment. The target is 158 hits among 1,552 users.

Dirty refreshes every changed user at the next check. Lazy refreshes the earliest pending users only until the decision is certified. Stack starts with the most recently queued users. These are simple forms of [demand-driven computation](https://matthewhammer.org/adapton/adapton-pldi2014.pdf). Let $h$ be the number of verified hits and $u$ the number of users with an unverified change. At most $h+u$ users can be hits. Following a rejection, even if every event creates a new hit, the next $T-1-h-u$ events cannot produce a passing checkpoint at target $T$. Jump applies this skipping rule to Dirty and Wait applies it to Lazy.

**Table 4.** Personalization time per verified success in milliseconds by number of events between checks. Every method hit on 26 of 28 starts per setting. Counts in the last two columns sum all user refreshes by Wait and the hindsight minimum over those 28 starts, including failures.

| Events | Dirty | Jump | Lazy | Wait | Refreshes | Minimum |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8.73 | 7.93 | 7.64 | 7.76 | 43,162 | 40,152 |
| 64 | 7.90 | 7.78 | 7.65 | 7.69 | 42,724 | 39,787 |
| 512 | 7.81 | 7.78 | 7.74 | 7.69 | 42,426 | 39,322 |

All 1,176 outcomes matched full recomputation from the corresponding start. At eight events Wait saved 11.08% against Dirty (99.7% interval 9.59% to 12.69%), 7.22% against Stack and 2.07% against Jump (0.16% to 3.79%). Jump therefore prevented a win under the 3% criterion. The saving over Dirty fell to 6.00% with event generation and 0.56% including historical training. Four of fifteen comparisons passed and no frequency cleared all four controls. The [complete results](retrieval/REPLAY.md) include late starts and the cost of checking ten previous outrankers again. No late-start comparison passed.

![Figure 2. Exact user refreshes and time per success in the personalization replay. The dashed segments in A mark the minimum refresh count with hindsight. In B positive values favor Wait over the named control. Bars are 99.7% paired intervals. The dotted line marks the 3% threshold for the point estimate.](figures/online.png)

**Which work disappeared?** Wait and Lazy must refresh the same users. An update can increase $h+u$ by at most one. Every skipped check would therefore have returned without reading a user or changing the queue. By induction the two states coincide at the next actual check. The receipts confirm identical refresh and dot-product counts in all 84 matched paths. Changing the queue order matters more here. At eight events Stack bought 202,908 refreshes and Lazy bought 43,162.

**A hindsight benchmark.** A user's answer remains valid from an update until that user's next update. View each such period as an interval. Failed checks need a prescribed number of certified misses. The first pass needs certified hits. Subtract the initially known answers still valid at each check. With foresight the exact minimum number of paid refreshes is the sum of the two [interval covering optima](retrieval/ORACLE.md). Sweep checks in order, filling each deficit with the available intervals that end latest.

We applied this comparison retrospectively to the recorded paths. At eight events it leaves 3,010 refreshes between Wait and the minimum. Of these, 2,451 were excess miss checks while certifying failures, 541 were excess hit checks and 18 were misses checked during a pass. Across all three frequencies foresight could remove only 6.87% to 7.32% of Wait's refreshes under this model. Faster evaluation of an individual user or a change in what constitutes a certificate lies outside this comparison.

## 6. When can an entire sequence of checks be skipped?

Reordering expensive items has limited value when the same batches are paid for. A different opportunity arises when each training example changes only one class. Several validation errors can then remain certain through many updates. We ask for the index of the first checkpoint reaching the target, even when accuracy can fall again. Labels of future training examples are known, their scores are not. Speculative training and scoring are charged. This section concerns the index only. Persisting model weights at a past index could require extra work.

### The longest safe jump

At a full score snapshot, let $R_i$ be the set of classes outranking row $i$'s truth $y_i$, with a fixed tie order. Write $b_j$ for the next update of column $j$, one beyond the horizon if absent. Assign a current hit the present time. Assign every error the time

$$
e_i=\min\left\{b_{y_i},\ \max_{j\in R_i} b_j\right\}.
$$

Until then the truth and at least one better rival persist. If every replacement can write arbitrary scores, the bound is exact simultaneously for all rows. At every update raise all touched truths above every old score and lower all touched rivals below every old score. Hence the $T$th smallest time is the first possible pass for a target of $T$ hits. This adapts an idea from [kinetic certificates](https://graphics.stanford.edu/~comba/papers/socg.pdf) and [top-k monitoring](https://cse.hkust.edu.hk/~dimitris/PAPERS/SIGMOD06-Topk.pdf).

**Theorem (snapshot cost).** With only forward full snapshots and arbitrary replacements, always taking this longest safe jump minimizes the number of snapshots pathwise among universally correct rules. For monotone subadditive prices of the set of changed columns, the post-anchor bill is at most twice the cheapest legal partition in hindsight on successful paths. The factor is sharp for this rule. No deterministic causal rule can guarantee a factor below $1+u=1.754877666\ldots$, where $u^2(1+u)=1$ and $u>0$. No zero-error randomized rule can guarantee a factor below $\sqrt{2}$ in expectation on each fixed trajectory. These lower bounds range over all finite calendars and successful paths. They already apply at unit prices, one column replacement per step and no setup charge.

To see the upper bound, later snapshots can only move the next possible pass later. A legal comparison interval therefore intersects at most two greedy intervals in their purchased updates. Subadditivity charges its cost at most twice. If terminal scoring is optional and no checkpoint passes, the ratio after the anchor can be unbounded. The [reference implementation](sequential/certificates.py) computes the earliest possible step and all single-class bounds from a score matrix. The [proof and lower constructions](sequential/EXPIRY.md) also distinguish full snapshots from partial scores and constrained model dynamics. These comparisons price column acquisition. Wall time also includes the work of finding out which columns to buy.

**Why the randomized bound improves on $4/3$.** On a hard family of calendars a rule must locate an unknown change point. The normalized bill includes a final unit of work common to every strategy. With threshold $T$ between zero and one, the reduced game charges one plus the sum of bids until a bid covers $T$, against hindsight cost $1+T$. This differs from [ordinary online bidding](https://arxiv.org/abs/cs/0504103). A uniform threshold gives $4/3$. In [Appendix Y](stream/SHARED.md) a nonuniform threshold and a randomized rule using at most three bids attain the same ratio $2/(1+b^2)$, where $b$ is the unique root in $(0.7,1)$ of

$$
3b^4-8b^3-18b^2+11=0 .
$$

This equality solves the reduced game at a ratio of $1.3363088553\ldots$. A stronger obstruction comes from chaining such deadlines. At a deadline an old error disappears. On one path that repair causes the first pass. On another, a new error has already appeared, allowing the search to continue. Buying just as the new error appeared would have certified failure much farther ahead. Learning when to buy is expensive because the same large block of columns is repeatedly rewritten.

To see the scale of the penalty, let the ratio of successive block scales, smaller to larger, be $r$. A fresh independent uniform threshold below $p$ makes a stage continue. At each reached stage the online rule pays at least one stage unit in expectation. Hindsight can pay as little as the larger of $r$ and the threshold on a continuing stage, up to rounding. Including the cost after the last stage, the limiting lower bound is

$$
\frac{1+p-r}{1-r+(p^2+r^2)/2} .
$$

Setting $p=1/\sqrt{2}$ and $r=1-p$ gives $\sqrt{2}$. [Appendix Y](stream/SHARED.md) constructs fixed trajectories, charges disjoint purchase times and gives the stronger deterministic obstruction. These results leave a gap to two. They concern the information in snapshots, with no access to the gradient updates used in Section 7.

**The cost of resolving the first ambiguity.** This connects the two information models. At the first possible pass let $U$ rows be potentially correct. All other rows must still be wrong. Under arbitrary replacements, every binary pattern on these $U$ rows is feasible. If a row probe reveals correctness, the validator must find either $T$ correct rows or $U-T+1$ errors among them. Put $m=\max(T,U-T+1)$. Use the known-count search order for $m$ witnesses and stop at either threshold. A minimal certificate for either outcome fits inside an $m$-set, so the expected bill is at most the known-count value. Inputs with exactly $m$ witnesses for the larger requirement attain that worst case. Thus for unit prices, the minimax bill for the decision alone jumps from zero before this check to $m(U+1)/(m+1)$. Even counting only failures, the worst-case expectation is at least $(T+1)/2$. The [weighted reduction](sequential/EXPIRY.md) explains why skipping an impossible pass can be valuable even when changing the search order saves little. Our timing implementation buys columns, so these row costs are not wall-time predictions.

### Two prospective tests on frozen representations

We trained class prototypes using [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and [ResNet-50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) features from [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) and [Tiny ImageNet](https://cs231n.stanford.edu/tiny-imagenet-200.zip). Centering and normalization follow the general approach of [SimpleShot](https://arxiv.org/abs/1911.04623). We center on one initial support per class, update the normalized class direction after each of 24 further examples per class, and score 40 validation images per class. Quantized dot products are exact under the specified accumulator. Inputs are resized to 112 pixels square. We check after each new training example. On six development paths, the target gain in correct predictions is 60% of the median increase from initial to final count, rounded down with a minimum of one. We multiply this gain by four for the larger panel and add it to each initial count, capping at panel size. The pretrained source overlaps the subject matter of Tiny ImageNet. The endpoint is agreement on a fixed path, not accuracy on unseen classes.

Block batches future versions for matrix multiplication, then updates a single cached column and its effect on each row's rank. Winner jumps using one winning rival per error. Envelope uses every outranking rival. Both switch to Block when a jump falls below its pilot cutoff. The snapshot optimum applies to pure Envelope without this fallback. Late variants start monitoring at the earliest successful development crossing. The [design](sequential/PROTOCOL.md) and [pilot](sequential/pilot.json) fix the thresholds, policies and forecasts before evaluation. Each method pays for scheduling, preparation, training, scoring, planning and speculation with cached features and single-threaded matrix operations on an Apple M1. The secondary clock adds both recorded extraction jobs per attempt, including development images. It is a conservative sensitivity analysis.

In 864 attempts with 18 new starts per cell, Envelope cleared both controls in zero of eight full-grid and zero of eight delayed cells. With eight consecutive updates per class on Tiny ImageNet and ResNet-50, Envelope saved 19.33% against Block but 9.24% against Winner with a 99.85% interval from −12.48% to 25.98%. In six full-grid cells Envelope never jumped. Pilot recommendations at a 3% threshold were right in five full-grid and six late cells. Always declining would have been right in six of each. Delaying the start changed 24 of 144 first crossings. All 308,525 logged counts agreed with the cached audit. The [complete report](sequential/REPORT.md) includes the failed forecasts.

### Batching the endpoints of runs

The first study motivated a cheaper check. For any run of updates to the same class, all truths in that class might become correct. Elsewhere only a current hit or a row with that class as its sole better rival can be correct during the run. Segment computes this upper bound using one column and the current rival counts. It batches the scores of run endpoints. Until the bound permits a pass it skips each interior and updates ranks at the endpoint. At the first unresolved gap it restores the previous state and replays from there with Block. A singleton is checked directly. The Rank ablation uses the same batching scheme but treats every row with just one better rival as potentially correct, regardless of that rival's identity.

**Exactly what does identity buy?** Let $h$ be the current hit count, $w_j$ the number of errors with truth $j$, and $u_j$ the number of errors with $j$ as their sole better rival. For a run updating only $j$, the largest possible hit count given the full table is $h+w_j+u_j$. With only the truths and numbers of better rivals, replace $u_j$ by the number of rows whose truth is outside $j$ and has exactly one better rival. This is sharp, since one can assign $j$ as that rival in all such rows. Over all choices of $j$ the excess in these upper bounds sums to $(C-2)n_1$ for $C$ classes and $n_1$ rows with exactly one better rival. Each such row enters $C-1$ relaxed bounds and only one exact bound. Thus the vector of unique-rival counts suffices to recover all the sharper bounds once truth errors and total hits are known. The two rules make different decisions exactly when the target exceeds the sharper bound but lies within the relaxed one. Maintaining these counts after updates still costs time.

In the [follow-up](sequential/FOLLOWUP.md) we retained the same panels and frozen settings. We tested 24 fresh starts in each of 12 cells, adding visits of geometrically distributed length with mean four before truncation. If the number of runs exceeded half the number of updates, both new methods reverted to Block. Each comparison used the ratio of total time per success and a paired 99.9% percentile interval from 100,000 whole-start draws. We required at least 20 successes, savings of at least 3% and a positive lower endpoint against each exact control. The 48 comparisons form one family. The nominal Bonferroni error budget is 4.8%. Bootstrap coverage at extreme quantiles with only 24 starts is approximate.

![Figure 3. Segment on the 12 frozen-feature workloads. Rows identify dataset and ResNet depth. Bars are paired 99.9% intervals. Filled points pass the prespecified criteria. All 24 starts reached the target in every cell. Positive values favor Segment.](figures/expiry.png)

Across 1,728 attempts, Segment passed all four comparisons in every repeated-update cell. Its advantage over the fastest measured exact control in each ranged from 19.54% to 31.50%. The control was Rank in six cells and Envelope in two. On Tiny ImageNet with ResNet-18 and bursts of eight, using the rival identity reduced mean scored columns from 1,005 to 573 and monitored checkpoints from 677 to 169. Time per success fell from 38.75 to 26.55 ms, a saving of 31.50% with a 99.9% paired interval of 25.37% to 35.39%. All four shuffled cells triggered the fallback to Block and none passed. On Tiny ImageNet with ResNet-50 and bursts of eight, the mean fell from 113.89 ms with Envelope to 85.68 ms with Segment. In the sensitivity calculation charging both extraction jobs per attempt, including development images and duplicated startup, every saving against an exact control was below 0.08%. LateBlock was faster in 11 of 12 cells but changed 111 of the 288 first crossings. It lost no successes. These [results](sequential/SEGMENTS.md) support using a different method when only eventual success matters.

**How much reuse would justify extraction?** Let $F$ be a common one-time extraction cost and $B,S$ the mean head costs of the fastest observed exact control and Segment. For $m$ jobs on the same features, saving a fraction $p$ of total time requires $m((1-p)B-S)\ge pF$. With the recorded costs, reaching 3% would take [103 to 199 jobs](sequential/REUSE.md) in the eight positive cells. No finite count suffices in the four mixed cells at the observed means. This calculation is retrospective. It assumes stable job costs, omits tuning and storage, and uses both extraction jobs, including development images. It is not a timed deployment.

### Does repetition in recorded data suffice?

We transferred the rule without further tuning to [smartphone activities](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) and [spoken letters](https://archive.ics.uci.edu/dataset/54/isolet). After choosing one random support per class, we processed the remaining training rows in file order. The original activity sequence contains 280 runs in 7,352 rows. The speech sequence contains 4,678 runs in 6,238 rows. File order need not represent a deployment chronology. Two target increases of 10 and 20 percentage points, rounded down in examples and capped at perfect accuracy, gave four settings. The [protocol](sequential/RECORDED.md) added a narrower block width and required beating five controls with paired 99.75% intervals.

None of the four settings passed across 576 attempts. Only the activity data activated the run algorithm. On the lower activity target Segment took 9.86 ms against 9.08 ms with Block. The slowdown was 8.61% with a 99.75% interval from 5.96% to 11.89%. All 24 starts paid for a speculative batch of 128 endpoints without skipping a single run. With a higher target, Segment took 19.03 ms per success against 19.07 ms for Winner, and only 19 of 24 attempts succeeded. On speech the dispatch rule chose ordinary Block. The [full transfer results](sequential/TRANSFER.md) show why long runs alone do not predict a win. A run must remain incapable of crossing the target for its interior to be skipped. A check of the first bound before launching the batch could avoid speculative work. Its net benefit remains untested.

### Paying once for a sequence of training jobs

The reuse calculation motivated a [prospective comparison](sequential/CAMPAIGN.md) on new ResNet-18 panels. From each training archive we excluded the previous development indices and drew 30 support and 40 query examples per class. The original evaluation had used other splits. We kept earlier policies and thresholds. Each method trained 600 heads per corpus, split equally among the three stream orders. The same queries served every episode. This constructed workload resembles repeated [few-shot evaluations](https://arxiv.org/abs/1911.04623) in its use of many support draws. It does not measure the frequency of such jobs in practice.

For each corpus, we timed feature preparation from local files through cache verification. We charged this common observed time once per method. In each episode we timed the entire call from support selection through return to Python. We used paired resampling within stream order, keeping the setup charge fixed. For each of eight comparisons we required at least 540 successes, identical exact decisions, at least 3% savings per success and a positive lower endpoint in a 99.4% interval from 50,000 draws. The [receipts](sequential/COSTS.md) include all controllers, the delayed benchmark and a separate uninterrupted check.

**Table 5.** Seconds charged for 600 fits. Shared preparation is included in each bill. Best names the fastest measured exact control. The final column shows paired percentage savings against it and the 99.4% interval. The gate was applied to every control before summarizing the fastest.

| Panel | Setup | Best | Bill | Segment | Saved (%) |
|---|---:|---|---:|---:|---:|
| CIFAR-100 | 17.74 | Rank | 27.62 | 25.75 | 6.76 [5.53, 8.48] |
| Tiny ImageNet | 34.94 | Rank | 62.44 | 57.52 | 7.88 [6.65, 8.97] |

Segment met all four comparisons on both corpora. The paired experiment comprised 7,200 fits on 1,200 matched starts. All 3,757,726 logged counts agreed with the cached reference. The exact methods succeeded on 600 CIFAR-100 and 600 Tiny ImageNet starts. LateBlock cost 24.52 s on CIFAR-100 and 50.86 s on Tiny ImageNet. It was faster than Segment in both cases and changed 253 and 182 first crossings, respectively, without losing any successes.

For a direct clock, Rank and Segment each repeated the same 600 starts per corpus in one uninterrupted session per method with its own fresh feature preparation. On CIFAR-100, Rank took 26.32 s and Segment took 22.33 s, including 16.98 s and 14.51 s for preparation, respectively. On Tiny ImageNet, Rank took 55.34 s and Segment took 56.65 s, including 29.26 s and 35.36 s for preparation, respectively. The method run second was faster in each case. Segment saved 15.17% on CIFAR-100 but took 2.37% longer on Tiny ImageNet. On Tiny ImageNet the 6.105 s of additional preparation more than offset its 4.794 s advantage during training and validation. These four sessions repeated 2,400 fits. Feature fingerprints and all decision fields matched the paired experiment. The direct clocks are descriptive. Preparation varies enough to affect the size of the difference, and there is only one session per method and corpus. Neither clock includes downloading the inputs, compiling the program or choosing the policies.

## 7. Can a screen help when both layers change?

A shared hidden layer changes which information is available. On every update all validation predictions can change. But a minibatch of eight examples can change the input matrix of a fully connected layer by rank at most eight. Suppose $P$ is a tile of validation features. Stack the training inputs since its last visit as rows of $X$, and their signed update coefficients as rows of $G$. The new preactivations are

$$
P W_t=P W_s+(P X^\top)G .
$$

This identity follows from the [dual form of gradient descent](https://proceedings.mlr.press/v162/irie22a.html). Propagating factored changes through products is central to [LINVIEW](https://www.cs.ox.ac.uk/files/9131/sigmod2014-linview.pdf). [Sun and colleagues](https://arxiv.org/abs/2407.04620) also batch Gram calculations for nonlinear learners. Rejecting after a deterministic error cutoff has precedents in [consensus scoring](https://bmva-archive.org.uk/bmvc/2005/papers/224/paper.pdf) and [adaptive capping](https://www.cs.ubc.ca/labs/algorithms/Projects/ParamILS/papers/09-JAIR-ParamILS.pdf). The experiment asks what their combination buys once each component has its own optimized control.

### When a longer window helps

Window computes cross-products on demand for one validation tile and several adjacent training batches at once. Only inputs are known ahead. The algorithm applies the gradients actually taken, accumulates pending changes when the tile is next needed, and rebuilds from weights when the gap is too large. It stops at the first tile boundary with enough errors. A skipped tile incurs no readout cost, although its previously purchased cross-products may go unused.

For input width $d$, hidden width $h$ and $r$ pending examples, one direct preactivation costs $dh$ scalar multiplications per validation row. A fresh factored update costs $r(d+h)$, with the first $rd$ potentially batched or wasted. The crossover is about 105 examples on HAR and ISOLET, 86 on USPS and 66 on gas. For $M$ validation row visits with $D$ rebuilt directly, $P_c$ cross-products purchased, $G_c$ applied and $c$ classes, the exact count of scalar multiplications in the validation matrix products is $Ddh+P_c d+G_c h+Mhc$. The duration depends on the shapes of the matrix products. A wider window may spend more multiplications and less time.

### What is the least work for a given number of inspections?

A new ranking may shorten a search but scatter visits across more rows. We isolate the second effect in a retrospective analysis. Let $m_t$ be the number of rows required at check $t$. Hold these numbers fixed, allowing the row identities to vary. Pay $F$ per row on first use, then $p(g)$ on a return after $g$ checks. If one check spans $s$ updates, the direct and incremental multiplication costs in our model are

$$
F=dh,\qquad B=8s(d+h),\qquad p(g)=\min(F,Bg).
$$

**Proposition (cache cost).** Among all assignments with these row counts, a common prefix at every check minimizes the total. So does changing the order immediately after any full check. More generally, on a horizon of at least three gaps with at least two rows, common prefixes are optimal for every count sequence exactly when $F$ dominates all return prices and $p$ is nondecreasing and discretely concave on positive gaps.

The sufficiency direction follows from [threshold decomposition for start-up costs](https://arxiv.org/abs/1503.01281) or [submodular rearrangement](https://arxiv.org/abs/1902.05520). Here is a direct work calculation. Write $F=kB+r$, $0\le r<B$, and let $M_j$ sum the largest demand in each sliding window of $j$ checks. Include the trailing windows after the final check by padding demands with zeros. For $k\ge1$ the minimum first-layer work equals

$$
(B-r)M_k+r M_{k+1}.
$$

Indeed, the cost $\min(g,j)$ with first price $j$ counts the union of length-$j$ intervals starting at a row's visits. Counting instead by window gives the number of distinct rows visited in it. This is at least the maximum demand, attained by one fixed order. A window spanning a change of order after a full inspection already contains all rows. Weighting these two capped prices gives the formula.

For general return prices, let $H$ be the largest possible gap. Put $\Delta_j=p(j)-p(j-1)$ for $2\le j\le H$ and $\Delta_{H+1}=0$. Matching the value at one and the successive differences gives

$$
p(g)=p(1)-\Delta_2+\sum_{j=2}^{H}(\Delta_j-\Delta_{j+1})\min(g,j).
$$

Use $g=H$ on first visits and add $F-p(H)$ per distinct row. The constant term costs the same for all assignments. Under the stated conditions the window weights and the distinct-row charge are nonnegative. Prefixes minimize each term simultaneously.

For necessity, use only rows $A,B$ in that order and leave unlisted checks empty. Request one row at checks $0$ and $g$, where $1\le g\le H$. Switching the last visit from $A$ to $B$ costs an extra $F-p(g)$, so $F\ge p(g)$. Next request both rows at zero and one each at $y-x,y$ for $1\le x<y\le H$. The same switch costs an extra $p(y)-p(x)$, proving monotonicity. Finally request both rows at $0,g+1$ and one each at $1,g$ for $2\le g<H$. Switching the visit at $g$ to $B$ costs an extra $2p(g)-p(g-1)-p(g+1)$, which must also be nonnegative. This proves discrete concavity. $\square$

The [full analysis](stream/LOCALITY.md) gives conditions under which this result carries over to random error searches. Predictive scores can change $m_t$ itself, so this does not select the best ranking.

For these runs, any change of rank follows a full inspection. The excess over the minimum therefore splits exactly into two charges. A direct rebuild after a gap $g$ costs an extra $\max(0,F-Bg)$ per returning row. Each unused inner product with a training example costs another $d$ multiplications. The $hc$ readout products per row are common at fixed demand. The identity bounds arithmetic, with no prediction that buying one product at a time is faster.

### A paired test with no frozen layer

We used UCI [activity recognition](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) (HAR) and [spoken letters](https://archive.ics.uci.edu/dataset/54/isolet) (ISOLET). The inputs were the released sensor and speech features, discretized to integers between $-7$ and $7$. A 128-unit clipped ReLU layer and a linear softmax readout both learned by minibatch gradient descent for up to 192 updates. We rounded the per-example hidden update coefficients before summing the outer products. The [arithmetic bounds](stream/PROTOCOL.md) ensure exact binary64 accumulation of the resulting integer preactivations and logits. Softmax itself uses floating point. The result concerns this quantized training rule. It does not imply exact equivalence for an arbitrary floating-point optimizer.

A row split of each training archive supplied development data. The targets were 82% correct on HAR and 69% on ISOLET. We checked every update or every fourth update under shuffling and every update on cyclic stretches of file order. File order preserves local clusters without asserting chronology. Prior prototype studies used parts of the same public test sets. Here the entire official test split serves as the validation panel and cannot estimate accuracy on untouched data.

We [locked the policies](stream/pilot.json) on five development seeds per task on an Apple M1. Linux received the same choices, with no separate tuning. Full recomputes the panel. Cut recomputes a prefix. Eager updates all rows one check at a time. Dual scores all rows with tuned tiles and windows. Immediate uses a prefix with just one check of cross-products. All three prefix policies, including Window, could sort by margin once at step 16. The clock includes the full ranking check, permutation, training, allocations and validation. Input loading, initial draws and the 33.716 seconds spent on development curves and grid timing were separate.

We sum time over 24 matched seeds including every failed attempt. We compare Window with the fastest of the five exact controls and reselect the fastest in each of 100,000 paired bootstrap draws. The approximate one-sided lower endpoint uses the $0.05/12$ quantile across each cell's draws. We required at least 5% observed savings, a positive lower endpoint, identical answers and 12 successes. Shared hosts and a single validation panel per dataset limit the interpretation of these intervals.

![Figure 4. Time saved by Window across two CPUs. Lines run from the adjusted lower endpoint to the estimate. The number after each order is the interval between checks in updates. Hits count first passes. Positive savings with zero hits indicate faster exhaustion.](figures/window.png)

### What transferred across CPUs?

All 20,736 paired reference counts matched between the M1 and an AMD EPYC 7763. All 2,016 timed returns agreed with the replay on their respective eligible steps. The exact methods produced identical first hits and passing counts. Three of the six workload conditions met every criterion on both hosts. On shuffled data checked after each update, Window saved 34.90% on HAR and 22.96% on ISOLET on the M1, and 24.64% and 9.98% respectively on Linux. On ISOLET in file order it saved 29.56% and 15.36%. That comparison includes margin ranking, which took 32.93 and 21.02 milliseconds in total for sorting and permutation. The fastest exact control for all three conditions changed from Dual on the M1 to Immediate on Linux.

Every fourth update gave a different picture. On HAR the M1 took 8.42% longer with Window despite 0.81% fewer validation multiplications than Immediate. A single Window run took 165 ms, about one fifth of that cell’s Window time. We retained it. On Linux the 3.02% improvement missed the size criterion. For ISOLET the lower endpoints were negative on both hosts. In HAR file order all 24 attempts exhausted the horizon on each host. Counting a faster failure as a win would conceal a learning problem. Mean peak accuracy in this condition was only 59.42%.

**Changing cadence and delaying the start have different consequences.** In a [retrospective check](stream/TABLES.md), every fourth count on each shuffled trajectory matched the corresponding stride-four replay. Among the 47 trajectories that ever met the target on the finer grid, 34 fell below it again on the very next update. Using the coarser grid changed 37 of the 47 first crossings, including one ISOLET success missed entirely. Among successes at both cadences the median extra training was 18 updates on HAR and 6.5 on ISOLET. We count each shared trajectory once.

**What if a later model is acceptable?** Delay used Window itself as the underlying policy for every-update monitoring, and Immediate at stride four. It was faster in every cell. Over the fixed mix on the M1, Delay used 3.332 seconds compared with 4.862 for Window. The Linux totals were 16.897 and 25.044 seconds. In the same HAR run on each host, the first eligible pass at update 76 was missed and Delay returned update 140. The other 143 returns coincided. If only eventual success matters, Delay deserves priority in this workload.

**What if there are only a few jobs?** On shuffled every-update HAR, tuning just Window on the M1 cost 788 ms. Its average advantage over the fastest exact control was 17.29 ms per attempt. Holding the target fixed and treating that competitor as already tuned, the observed rates imply 46 comparable jobs to recover this cost. The corresponding ISOLET projection is 130. These [exploratory calculations](stream/TABLES.md) extrapolate a measured average. They do not include evaluating the whole policy family from scratch.

### Why test a stricter control?

In an [untimed replay](stream/ACCOUNT.md) after the study, a separate NumPy trainer reproduced every dense count and reconstructed the observed work totals. The two excess charges above account for every extra validation multiplication, conditional on the chosen rows per check. The calculation exposes a weakness in Immediate. On shuffled HAR at stride one it used 57.79 billion validation multiplications. Of these, 22.51 billion could have been avoided by advancing the stale tiles after a skipped visit. Window instead used 37.96 billion, including 5.30 billion spent preparing products never applied. These totals compare different row demands. An even stronger test holds the ordering fixed.

After observing Immediate's excess work, we [registered an M1 follow-up](stream/FLOOR.md) and [froze the policies](stream/floor-lock.json) before training 24 new seeds per condition. We kept the panels and all earlier arms. At each tile visit Demand and DemandRank choose the cheaper of rebuilding and applying exactly the intervening updates. Only DemandRank buys the step-16 ranking. Each minimizes refresh multiplications for its own row counts. In every condition one of the two uses the same row order as Window.

**Table 6.** [M1 follow-up](stream/STRESS.md) across 1,296 attempts. Stride counts updates between checks. Saved is Window's percentage time saving against the fastest of seven exact controls (Best). Lower is the $0.05/6$ quantile of paired bootstrap savings, with Best reselected in each draw. A win requires at least 5% savings, a positive lower endpoint and at least 12 hits in 24 starts. All exact decisions agreed.

| Data | Order | Stride | Best | Saved (%) | Lower (%) | Hits | Win |
|---|---|---:|---|---:|---:|---:|:---:|
| HAR | Shuffled | 1 | Dual | 34.24 | 30.44 | 24 | Yes |
| HAR | Shuffled | 4 | Demand | −3.17 | −20.07 | 24 | No |
| HAR | File | 1 | Immediate | 39.81 | 36.43 | 0 | No |
| ISOLET | Shuffled | 1 | Dual | 21.13 | 14.01 | 23 | Yes |
| ISOLET | Shuffled | 4 | Immediate | 3.19 | −4.73 | 21 | No |
| ISOLET | File | 1 | Dual | 31.18 | 27.75 | 24 | Yes |

The same three conditions qualified, all with checks every update. In HAR file order, all 24 starts again reached the horizon without a pass. Delay was faster than Window in every condition but missed the first pass at update 72 on one HAR trajectory and returned update 80. We had no separate replay of that later count.

**More work, less time at fixed row order.** On shuffled HAR with a check every update, Demand needed 32.605 billion validation multiplications. Window used 37.668 billion to score the same rows at the same steps. Yet the respective training clocks totaled 1,366 and 746 ms. Window did 15.53% more of this arithmetic and saved 45.39% of elapsed time. The corresponding ISOLET comparison gave 6.59% more products and 43.00% less time. Both policies used the original row order in these comparisons. Buying wider products changes the shapes and frequency of matrix calls as well as memory traffic. We have not isolated these effects. The stronger result against Demand alone should not replace the comparison against all seven controls.

### Can a cost model select a window on unfamiliar data?

We took the calculation to two new datasets on the M1. [USPS](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps) has handwritten digits. The [gas sensor archive](https://doi.org/10.24432/C5RP6W) has measurements in successive batches. For gas we trained on batches 1 through 7, chose policies on 8 and 9 and evaluated on 10. The panel grew from 764 to 3,600 rows. For USPS we reserved 2,007 training examples for development and used the 2,007 official test rows as the final validation panel. We registered the [protocol](stream/TRANSFER9.md) before development. The [forecasts](stream/forecast9.json) preceded evaluation.

Price replays five dense development trajectories per condition. It reconstructs the exact row demands of each policy, including the effects of a possible ranking at step 16. To the validation multiplication count it adds an estimate for training, activation, sorting, movement and tile visits. We charge a further $xd$ per row each time a new block of cross-products is purchased. We used $16\le x\le64$, equivalent to computing two to eight extra minibatches of dot products. These prices are heuristics. No development timing enters this choice.

**Selection rule.** Let $a_i+b_i x>0$ be the summed bill of configuration $i$. For each of eight Window configurations compute its worst ratio to the least expensive Window over the price interval. Select the smallest such ratio. Only two prices need to be checked. The ratio to a given competitor is monotone or constant, and the ratio to the cheapest is the maximum over competitors. Taking the worst price therefore commutes with taking the worst competitor. This also lets us forecast a win when the selected policy beats all 20 configurations in the seven control families by at least 5% at both endpoints.

For comparison, Tuned selects from the same eight configurations by development time. Each control family also used development timings to choose its configuration, now including the tile sizes of Demand and DemandRank. Evaluation used 24 new paired starts per condition. Ten arms ran separately even when two selected the same configuration. The dense audit included Delay after its first eligible step.

**Table 7.** [Transfer on the M1](stream/OUTCOMES9.md). Predicted indicates a forecast of a qualifying win. The seven-control comparison and requirements are as in Table 6. Versus Tuned gives the time saved against the timing-selected window alone. Negative entries mean Price took longer.

| Data | Order | Stride | Predicted | Saved (%) | Lower (%) | Hits | vs Tuned (%) |
|---|---|---:|:---:|---:|---:|---:|---:|
| USPS | Shuffled | 1 | Yes | 22.91 | 19.74 | 23 | −4.64 |
| USPS | Shuffled | 4 | No | 2.85 | −4.09 | 19 | 20.15 |
| USPS | File | 1 | Yes | 31.10 | 19.73 | 11 | 3.31 |
| Gas | Shuffled | 1 | Yes | 6.40 | 2.43 | 2 | −4.05 |
| Gas | Shuffled | 4 | Yes | −22.37 | −29.46 | 1 | −8.97 |
| Gas | File | 1 | Yes | 4.53 | 0.51 | 3 | −1.35 |

The forecast identified two of the six outcomes correctly. Predicting no qualifying wins gave five correct answers, and predicting a win whenever checks were one update apart gave three. The sole qualifying win was shuffled USPS at stride one. There, Price took 516 ms across all starts, against 670 for Immediate and 493 for Tuned. Both Window policies ranked at step 16. Price bought 32 updates of cross-products at a time and Tuned bought eight. Price took 4.64% longer than Tuned. In both file-order conditions Price and Tuned selected identical configurations, so their measured differences reflect variation between runs.

Two errors are worth separating. First, a policy can primarily accelerate failed attempts. In file order USPS showed 31.10% savings but only 11 hits, missing the threshold by one. Gas reached the 48% target in at most three starts in any condition. Second, the cost model can misrank policies even on the development panel. On shuffled gas at stride four it predicted a 5.11% gain. The [development clocks](stream/forecast9.json) already favored DemandRank, which took 31.01 ms against 31.86 for Price over five starts. Price took 2.74% longer in development and 22.37% longer in evaluation. Price used no ranking and scored 86.7% of the available rows at its checks. DemandRank scored 69.5%, including its ranking pass. A resource estimate conditional on development traces does not certify the frequency of passing or the length of future searches.

The price rule also has a development cost. Dense trace collection and Python replay took 2.43 seconds for digits and 0.72 for gas. Summing the native clocks of the eight Window choices gave 2.10 and 1.41 seconds, respectively. Complete development including calibration, both approaches, controls and checks during selection took 15.49 and 7.34 seconds. The Python and native clocks have different boundaries. We found no consistent advantage to replacing timing with this proxy.

### What did the delayed control skip?

Price took less time than Delay on all three digit workloads. But postponing validation had also skipped a ranking at step 16. A separate NumPy replay reproduced all 20,736 reference counts and the inspection totals for all 1,440 runs. Moving a missed sort to the first eligible check in this [retrospective calculation](stream/REPLAY9.md) reduced row visits by 53.50% to 57.36% on digits. Delay can therefore give a misleading comparison if the first check also controls the order of subsequent checks.

We then [registered the change](stream/SHIFT9.md) and [fixed every configuration](stream/shift-lock9.json) on these same panels, with 24 new seeds per condition. Shift moves the missed ranking without changing eligibility. LatePrice starts at the same time with the Price settings and applies the same rule to its ranking. All timers include the initial full pass and permutation when required. We retained both exact policies and audited the returns at each policy's eligible steps.

**The timing comparison reversed.** In the [720-attempt follow-up](stream/SHIFT_RESULTS9.md), Price again beat the original Delay on all three digit workloads. Restoring the missed sort made Shift faster than Delay by 41.18% on shuffled digits at stride one, 36.92% at stride four and 39.55% in file order. The adjusted lower endpoints were 37.05%, 27.18% and 35.67% using the Table 6 method with the delayed target. There were 20, 15 and 16 delayed hits, respectively. On shuffled digits at stride one, the sort and permutation alone used 23.90 ms, included in the 407.35 ms for Shift versus 692.54 ms for Delay. On gas, Shift saved 29.66% and 12.02% at stride one on shuffled and file-order streams. Only three and two starts passed, respectively. At stride four the gas configurations were identical and Shift took 1.68% longer.

Price took 40.89% to 47.78% longer on digits than the fastest delayed alternative and lost that comparison on gas too. On these 144 starts, delayed eligibility happened to preserve every answer. The prior transfer cohort shows why this is not a guarantee. On the same shuffled gas trajectory at both cadences, delaying the start changed the first hit from update 64 to 116. A late-start benchmark needs to account for rankings tied to a skipped check. It also needs to state whether it is allowed to return a later crossing.

## 8. Implications and limits

The training update determines what can be reused. When updates affect one class at a time, rival identity can certify a whole run. Preparing features for a single job can still dominate the cost. When a small minibatch changes a shared layer, all predictions can move but a cached intermediate product can be cheap to refresh. When neither opportunity exists, a screen has to find decisive errors early enough to skip entire batches. The distinction matters. Both monitoring schedules and the within-checkpoint order can affect the bill, but changing the schedule can alter the answer itself.

For a new workload, first specify whether a later success is useful. If the first few checks provide an ordering, test moving that step to the new start before crediting a speed advantage to the original schedule. If so, measure a delayed version of the strongest exact policy as well as delayed full validation. Otherwise compare a cheap uniform screen with a single paid margin ranking. Before adding another ranking update, replay the two orderings on pilot trajectories. If they rarely move the decisive error past a batch boundary, there is little opportunity to save computation by changing that order alone. Check the full training clock because packing costs, memory layout and ordinary run-to-run variation can still reverse the result.

A single favorable timing is weak evidence for a general policy. In the initial two-layer study, both hosts use the same data and C++ implementation. The prepared inputs, short horizon, quantization and known training sequence limit transfer. The development split can contain people present in training. Neither true streaming arrival nor backpropagation through a large encoder was tested in this comparison. The prototype experiments use one host, short updates to a classification head and only two feature extractors. The 5,202,509 logged count checks across the four prototype experiments, excluding repeated direct-clock fits, compare against a reference sharing its score kernels with the timed implementations. Direct full argmax tests use small synthetic inputs. The image follow-up reuses panels on which we saw the failure of the first method. Bootstrap intervals describe variability on those panels. Family error budgets apply within each registered study, with no single simultaneous guarantee across the entire research program. It does not show that a procedure learned on one machine can choose the best method on a new one. Our timed workloads use short runs, a single evaluation panel per dataset and shared CPUs. AG News repeats the same seeds across hosts. Covertype has few repeated failures. The two MovieLens studies reuse the same corpus, use a simple factor model and measure short CPU runs. They provide no test of large neural recommenders. There is no independent laboratory replication, GPU-scale dense training study or evidence for accuracy at convergence. The minimax game describes a worst case under particular information constraints. Its optimality need not survive ranking information, group-dependent memory layout, or a misspecified turnover cap.

## 9. Reproducibility

The main studies contain 18,344 timed attempts across methods, plus 2,400 repeats in the separate direct clocks. These are not independent observations. Each uncertainty calculation uses the matched starts or campaigns specified in its study. The [AG News archive](scale/README.md) and [Covertype archive](dense/README.md) contain the prospective protocols, development choices, raw timing records, replay commands and tests. We report failed comparisons and distinguish subsequent mathematical and trajectory analyses from prespecified outcomes. Appendix N gives the invariant ordering and empirical bound. Appendices O and P derive the search and batch values. Appendices Q and R give the two-price classification and the sharp batch bounds. Appendix S gives the hindsight benchmark. The [joint training](retrieval/REPORT.md) and [personalization](retrieval/REPLAY.md) studies include timing records and code. The [frozen-feature studies](sequential/README.md) include the follow-up on activity and speech records. Appendices T through X derive the simultaneous ordering, adaptive batch bounds, snapshot results, hierarchy and matroid characterization. The [two-layer study](stream/README.md) adds 2,016 cross-host timing attempts, 1,296 local follow-up attempts, [1,440 transfer attempts](stream/OUTCOMES9.md) and [720 attempts in the delayed comparison](stream/SHIFT_RESULTS9.md) to the earlier 12,872. Appendices Y and Z analyze shared allowances and bidding. A [Lean development](stream/proofs/README.md) checks the skipped-item argument, its equality conditions and selected policy, bidding and deadline lemmas. Its scope excludes the full matroid induction, the continuous bidding distributions and the complete two-level theorem. The [initial comparison](sequential/PRIOR.md) and [extended literature check](stream/PRIOR.md) distinguish prior results from our proposed contributions. The [literature audit](retrieval/PRIOR.md) identifies results that overlap with our contributions. The supplement preserves the earlier validation studies and their proofs. This AI-assisted draft has received internal checks and no external peer review.

## Supplementary analyses

Sections S1 through S11 develop the earlier price bounds, Gaussian comparison, forecasts and image experiments. Their theorem numbers follow the original series. Appendices A through M give the corresponding proofs. Appendices N through X support the main article.

## S1. Earlier experiments and statistical motivation

Consider a training run whose first checkpoint above a target accuracy must be saved. The validation panel contains 6,000 images. Every ten updates, the training loop could score the entire panel, or score a prefix and return to training if very few predictions are correct. A third option becomes available after a prefix. If another partial check looks unpromising, the device can finish the panel in one batch. Which of these decisions can justify paying for an extra read?

Two comparisons give different answers. On a residual network, a screen reduced time per verified hit by 15.1% and 21.8% relative to full validation, yet the differences fell to 1.6% and 2.4% against a simpler two-look screen. On a plain network, changing the implementation of full validation produced a larger measured benefit than adding the screen to that implementation. The same count of omitted images can have different value on the two networks.

In the following analyses we ask how much a practitioner can gain by changing **when to read** or **which examples to score**. We give an exact asymptotic comparison for one known group against a uniform screen that can adapt every look. The proof separates a Brownian experiment describing the evidence from a decreasing reward describing the work still avoidable. This separation lets us compare policies with different group sizes on the same observation process. A complementary finite calculation uses recorded panels without a normal approximation.

The distinction has a practical consequence. A ranking can identify nearly all errors in a third of the panel and still be too expensive to use. We test the engineering claim separately. Earlier experiments compared completion rules on convolutional networks. We then tested a ranking learned from four dedicated models, paid for a history built from ordinary training starts, and isolated the cost of computing exact decision thresholds while holding the statistical rule fixed. The main article tests within-run rankings on two processors. A search game isolates the information in the last few errors needed for rejection, and a price bound asks whether changing their order can eliminate a batch. The controls distinguish the cost of checking a model from the cost of reaching a verified target.

### Related work and scope

[Arviv and colleagues](https://arxiv.org/pdf/2607.08522#page=8) study how much data model evaluation requires. [STAVAT](https://proceedings.mlr.press/v335/vossler26a.html) addresses sequential tier placement. [Asyncval](https://arxiv.org/abs/2202.12510) changes the schedule by separating validation from training. Our setting fixes a synchronous checkpoint grid. The test may reject a candidate early. A positive decision still requires the full count.

[Novikov](https://arxiv.org/abs/2210.07203) studies group-dependent testing costs. In particular, [his continuous-time work](https://doi.org/10.1080/07474946.2026.2620793) compares paid adaptive Brownian observations to a single one at matched risks. [Dyrssen and Ekström](https://www2.math.uu.se/~ereks021/screening.pdf) optimize Bayesian observation times. [Pilz and colleagues](https://api.repository.cam.ac.uk/server/api/core/bitstreams/73fc964b-11c9-488c-a2b3-1dbded220f83/content#page=3) continue a two-stage normal test within an intermediate band. The Gaussian likelihood-ratio calculation for one increment also appears in [Balle and Wang](https://proceedings.mlr.press/v80/balle18a/balle18a.pdf#page=3). Here elapsed information time determines the fraction of evaluation work left, and a positive decision requires completion. [Kalman and Moscovich](https://arxiv.org/abs/2606.15237) instead optimize stopping for binary ensemble votes under disagreement constraints.

[Active testing](https://proceedings.mlr.press/v139/kossen21a.html) selects examples to label. [Prabhu and colleagues](https://arxiv.org/pdf/2402.19472#page=5) rank examples by prior models' summed correctness. [Wu and colleagues](https://arxiv.org/abs/2601.20251) use historical responses for adaptive evaluation with replacement. Appendix B.4 of [Kato and Nakagawa](https://arxiv.org/pdf/2604.06116#page=19) handles a full inspection of selected risks followed by sampling the remainder. We reuse these ideas. Our comparison asks how much one such group can increase the price a screen can pay, even against every uniform adaptive policy in the stated class. The [literature notes](RELATED_PAID.md) specify which assumptions change.

[Multistage testing](https://arxiv.org/abs/0712.0721) already charges for stages and observations. [Alpha spending](https://doi.org/10.1111/rssb.12379), [finite-population audit sampling](https://arxiv.org/pdf/2604.06116#page=19) and [power comparisons under stopping](https://arxiv.org/pdf/2101.11595#page=15) offer ways to allocate risk. We use an error constraint on the whole decision at each possible passing count. Appendix C presents the free-observation comparison that motivates the paid problem.

[Hill and Kertz](https://digitalcommons.calpoly.edu/rgp_rsr/57/) give the bounded-process envelope that appears in our numerator. [Jones](https://www.sciencedirect.com/science/article/pii/0047259X9090038J) studies prophet inequalities with observation costs. [Batched Pandora's Box](https://arxiv.org/abs/2609.04059) also asks how the choice of inspections changes value. Here the comparator is the best admissible one-look test on the same nested information. We optimize the ratio of expected correct-stop reward to expected charged reads and construct experiments that attain the two bounds simultaneously. We make no priority claim for observation costs, the free envelope or the underlying concentration inequality.



## S2. The price of an observation

Each candidate has a hidden state. A full evaluation gives the right decision. A **look** reveals one of $d$ nested observations. From any later observation a policy can reconstruct all earlier ones. Looking does not alter subsequent evidence. A correct early decision at index $i$ earns $g_i\ge0$. A wrong one earns zero. The allowed vector of error probabilities across states remains allowed when any coordinate decreases.

A **committed list** visits prespecified indices in order until a decision or exhaustion. A wrong decision still incurs charges for the rest of the list, so mistakes cannot save future charges. An **adaptive screen** can also jump ahead or abandon screening and complete in full. We charge every visited look, allowing the adaptive upper bound to count just those visits. Risk must hold conditional on the entire chosen list for committed designs, or on the chosen first index for adaptive designs. A mixture that allocates extra risk to a rare first index is outside the comparison.

Write $s_i$ for the best probability of a correct early decision at look $i$ alone, $a$ for the analogous blind probability and $b$ for an upper bound on $s_d$. With expected gross reward $B$ and charged look count $L$, define
$$
G=\max_i g_i s_i,\qquad r_*=\sup_{\text{admissible screens}}\frac{B}{\mathbb E L}.
$$
At common price $r$, a positive net saving is possible exactly when $r<r_*$. The option of direct completion always has zero net value.

### Why a committed list breaks even at one look

Let $S_i$ be the probability of a correct stop by index $i$. A one-look rule can simulate the entire history up to $i$, returning a decision only if one was reached. This cannot increase any error probability, so $S_i\le s_i$. If the preceding scheduled probability is $S_j$, the new correct-stop mass is at most $S_i(1-S_j)$. The charge is due with probability $1-S_j$. Thus each position earns at most its charge probability times $g_i s_i$. Summing gives $B\le G\mathbb E L$. A single look attains the same supremum. This is Theorem 1 in [Appendix A](PRICE.md). It also handles different nonnegative prices attached to indices.

The result concerns the sign of the best net saving. At half the one-look threshold, for example, the sharp committed envelope with $a=0.01$ and $b=1$ rises from $0.50G$ at one look to $0.995G$ at two. Theorem 3 gives the full value curve. More cheap checks can be valuable even when they leave the break-even price unchanged.

### What abandonment buys

With $0<a\le b$ and $d\ge2$, Theorem 2 gives the sharp worst-case adaptive factor over nested experiments,
$$
\frac{r_*}{G}\le U_d(a,b)=
\max_{a\le S\le b}
\frac{1+(d-1)(1-(a/S)^{1/(d-1)})}{1+S-a}.
$$
The proof controls gross reward by the successive ratios of cumulative correct-stop probabilities. Their product is fixed once the endpoints are fixed. Equal ratios maximize the sum of the gains. Every path pays for the first observation, and each correct stop beyond it requires another charge. Optimizing these two bounds together gives the denominator. A label revealed at the first look can route each surviving candidate directly to its one useful later observation. The sharp construction uses freely chosen rewards and a passing state that has zero population mass but remains protected by the risk cap.

For $a=0.01$ and $b=1$, eleven possible looks give $U_{11}=3.026$ and arbitrarily many give $3.412$ to three decimals. Ignoring additional charges would instead give a gross-reward envelope of $1+\ln(100)=5.605$. These are worst cases over information structures. The uniform panel below imposes much more structure.

![Figure 5. Two different benchmarks. A shows the largest adaptive price factor over nested experiments at failure share one. Dotted lines give the limits as the grid grows. B shows the best single-look gross saving on a large uniform panel with one failing count, as a percentage of full work conditional on failure.](figures/bounds.png)

## S3. From nested information to a finite panel

The panel has $N$ items, $K$ correct predictions and a passing threshold $T$. A prefix of length $n$ in a fresh uniform permutation has a hypergeometric count. Impose probability at most $\alpha$ of ever rejecting, separately at each $K\ge T$. If a fraction $\varphi$ of candidates fail, $a=\varphi\alpha$ and $b=\varphi$. A randomized lower-tail test sized at $K=T$ maximizes rejection power simultaneously for all failing counts. Let $\pi(n)$ denote that power averaged over failures. With linear savings $g(n)=1-n/N$, the optimal single price is
$$
G=\varphi\max_n (1-n/N)\pi(n).
$$

### When failure is difficult to detect

For a single failing count $k$, let $T/N$ tend to $p$ and the standardized shortfall $(T-k)/\sqrt{Np(1-p)}$ tend to $D>0$. In the dense limit, an unseen fraction $x$ leaves a standardized separation of $D\sqrt{(1-x)/x}$. Proposition 5 in [Appendix B](PANELS.md) yields
$$
G/\varphi\ \longrightarrow\ \max_{0<x<1} x\,\Phi\left(D\sqrt{(1-x)/x}-z_\alpha\right),
$$
where $z_\alpha$ is the upper $\alpha$ quantile of the standard normal distribution. Close failures require long prefixes, which leave little work to save. For a mixture one must average powers before maximizing. Substituting a mean count can change the estimated threshold.

### A nine-item counterexample

Take $N=9$, $T=2$, and let every observed candidate have one correct prediction. Retain the 1% constraint at every passing count. The best single look over all lengths earns $4/225$. Inspect seven items. If any is correct, finish in full. Otherwise reject with probability $9/25$ and, on the remaining paths, inspect the eighth item. Reject there only if all eight are wrong. On a passing panel the second rejection is impossible. The first has probability at most $(9/25)/36=0.01$.

The extra reward is $16/2025$ at a mean cost of $32/225$ extra reads. This policy raises the break-even price by a factor of $325/257$, about 1.26. The improvement depends on skipping the eighth read for most candidates. Following the same list whenever the first decision is inconclusive would forfeit the advantage.

This example has two distinct extensions. With one failing count, fixed $T\ge4$ and $\alpha=T/N^2$, Proposition 7 approaches a factor of at least $2-1/T$. With mixtures, Theorem 8 bounds the factor by $1+\ln(N-1)$ and constructs a lower bound of $(1/2-o(1))\ln N$ at very small risk. Conversely, on a fixed grid of fractions with fixed risk, Proposition 9 gives convergence to one if negligible failure mass lies at shortfalls comparable to $\sqrt N$. We next resolve two regions inside that window and give a strict counterexample between them.

### The limit with every prefix available

**Theorem 10.** Suppose there is one failing count in the local regime above, and measure performance on failures while protecting every passing count. Let $A_\alpha(D)$ be the optimal adaptive critical price in the following experiment. Observe Brownian motion with drift $D$ on failure and any drift at most zero on a pass. A read after fraction $f$ reveals the path through information time $t=f/(1-f)$. Rejection earns $g(t)=1/(1+t)$ on failure. The first time is fixed and each subsequent time uses only purchased information. The finite uniform price converges to $A_\alpha(D)$ even if every prefix is available.

At $\alpha=0.01$, with $G_\alpha(D)$ denoting the limiting single price,
$$
\begin{aligned}
A_\alpha(D)&=G_\alpha(D) && (0<D\le0.354\ \mathrm{or}\ D\ge2),\\
A_\alpha(0.38)&>0.01321451>0.01321313>G_\alpha(0.38).
\end{aligned}
$$
These are sufficient ranges. We leave the rest of the intermediate region unclassified. The strict inequality concerns a very small price difference.

**Proof idea.** A finite grid can simulate a finer policy by purchasing each requested prefix rounded up and revealing the requested evidence internally. This costs at most one grid spacing in gross reward. On each fixed grid, adding independent uniform jitter to the counts permits a total variation comparison with Gaussian increments. Completing on extreme first observations protects passing totals far outside the local window. [Appendix G](boundary/LIMIT.md) gives the full argument.

For a proposed new time $s>t$, put $h=D\sqrt{s-t}$. The most a likelihood-ratio potential can gain in expectation from the new evidence is
$$
H(t,s)=\max_u \{g(s)\Phi(u+h)-g(t)\Phi(u)\}.
$$
If every increment is worth at most $G_\alpha(D)$, no policy can raise the price. At large signals one also uses the gap between a suboptimal first observation and the best first price. In the reverse direction, at a maximizing first time, $H(t,s)>G_\alpha(D)$ makes a narrow continuation band profitable. [Appendix E](boundary/UPPER.md) proves the upper bounds. [Appendix F](boundary/LOWER.md) gives exact rational inequalities for the counterexample over the entire continuum of competing first times.

### A finite limit on useful visits

**Proposition 10.1.** In the Gaussian experiment of Theorem 10, let $C(t)=\sup_{s>t}H(t,s)$. This function decreases strictly. Fix any first time $t_*$ maximizing the single-look price $G$. Among policies starting at that time, a strict improvement using any number of visits is possible if and only if $C(t_*)>G$. When this fails every later first time also fails. An earlier first time may trade a weaker initial test for more scope to adapt.

The key step is to maximize $H$ over all starts no earlier than $t$. If the maximizer were interior, a secant of $\sqrt{\Phi}$ would have slope equal to both endpoint derivatives. Strict unimodality of the derivative rules this out. The potential argument then charges every future visit at most $C(t_*)$. A narrow continuation band achieves the converse.

**Proposition 10.2.** Even with the first time free to vary, testing improvement at a price $0<p_0<1$ requires a finite number of visits in this continuous experiment. At each fixed first time an optimizer for expected failure reward minus visit costs exists within depth $\max\{1,\lceil D^2/(2\pi p_0^2)\rceil\}$.

The value of new information is bounded by the remaining reward times the total variation distance between the two increment laws. Useful visits must therefore consume more than $2\pi p_0^2/D^2$ of the panel fraction. [Appendix M](boundary/MONOTONE.md) proves both claims, including how to satisfy every passing drift with a boundary-null calculation. The depth bound leaves a continuous optimization over observation times. It does not numerically classify every signal in the gap.

### What knowing a group can buy

Now inspect a known group of fraction $1-m$ together with a uniform prefix of its complement in one read. Only the group's correct count is used. Conditional on that count, test the remaining requirement on the complement. The risk cap still holds for every passing pattern. If the complement's fraction correct on failure approaches $q$, its standardized shortfall becomes
$$
D'=D\sqrt{\frac{p(1-p)}{m q(1-q)}} .
$$
The price is $mG_\alpha(D')$ for one read and $mA_\alpha(D')$ with adaptive continuation. A smaller residual variance helps detection, but every inspected group member reduces the possible saving.

**Theorem 11.** Write $a=\max(p,1-p)$. For either price function $V=G_\alpha$ or $V=A_\alpha$, the sharp envelope over group fractions and compositions is
$$
\sup_{m,q} mV(D')=\max\{a,V(D)\}.
$$
Take the supremum over fixed local limits with $0<m\le1$, $0<q<1$ and $0\le p-mq\le1-m$. Consequently the sharp ratio of the best grouped single price to the uniform adaptive price, also optimizing over shortfall $D$, is $\max\{1,a/\alpha\}$.

The key comparison changes clocks to $u=(D')^2t$. All compositions then face the same drift experiment. Only the reward changes. For $m>a$, a convex chord bounds that reward at every stopping time by a weighted average of the ungrouped reward and $a$. For $m\le a$ the reward is already at most $a$. The endpoints are approached by using no group or leaving an almost pure complement. [Appendix H](boundary/SIDE.md) gives the sharp formula at every fixed group size. It requires extreme concentration to approach the upper endpoint. Even with $p=0.9$, $q=0.99$, $m=0.82$, $D=0.35$ and $\alpha=0.01$, a known group can exceed the uniform adaptive price by a factor of six. The comparison charges for scoring the group and assumes it is known in advance.

### A certificate for the empirical distributions

We treated each of the 12 archived full-check count distributions as a separate population. The distributions cross two tasks with six study and network combinations. They reuse the same benchmark panels. Each checkpoint has equal weight within its distribution. We retained passing checks when charging the first and subsequent reads. On $N=6000$ items we allowed all eleven multiples of 512 through 5,632 as possible prefixes, including adaptive jumps. At 1% risk, the adaptive critical price is between $G$ and $1.011G$ in every distribution under linear savings.

The upper bound uses a multiplier for risk at the boundary count. Relaxing the other passing constraints can only increase the optimum. For each fixed first length, a backward recursion compares rejection, completion and every later observation. An [integer verifier](price/certify.py) checks the stored multipliers with outward rounding and compares the upper bounds with attainable single-look values. It avoids resolving a small gap by subtracting two floating-point estimates. These are conditional certificates for the recorded mixtures. They give neither population coverage nor a bound on the percentage change in elapsed time.

## S4. Which prices can a device supply?

Suppose an uninterrupted chunk of $h$ items costs $t(h)$, including the read. Inserting a split at $n$ after $m$ items have been processed costs
$$
r(m,n)=t(n-m)+t(N-n)-t(N-m).
$$
For a single look, crediting only correct rejections gives expected net saving $\varphi\pi(n)t(N-n)-r(0,n)$. A predicted saving requires the cost of splitting a batch to fall below the expected cost of the suffix avoided.

The connection extends to any realized sequence $0=n_0<n_1<\cdots<n_j<N$. Write $I=1$ if the screen rejects at the last index and zero if it completes. Summing the split costs cancels all intermediate suffixes, leaving the path cost
$$
C=t(N)+\sum_{i=1}^j r(n_{i-1},n_i)-I\,t(N-n_j).
$$
This identity is exact for additive chunk prices. For the conservative score one credits only correct rejections, and a committed list pays its remaining split charges on errors. If $t(h)=c h+r$ for positive chunk sizes, every split costs $r$ and the avoided suffix is $c(N-n)+r$. Even this simple hardware model changes the reward from a linear image fraction.

**Charging for launches.** A batch that ends in rejection still costs one launch, just as direct validation does. Write $w_i=c(N-n_i)$. The one-look critical launch cost under affine prices is consequently
$$
C_1=\max_i \frac{w_i s_i}{1-s_i}.
$$
For $0<a<1$ and finite positive $C_1$, Proposition A.1 bounds the adaptive critical launch cost by $C_1[F_d(a/z)-z]/(1-a)$ where $z=\min(b,a^{1/d})$ and $F_d$ is the numerator function in Theorem 2. This result accounts for the dependence of the avoided suffix price on the launch cost. At $a=0.01$ and $b=1$, the unlimited-grid factor is $4.652$. Here the unsplit baseline also pays for a launch. Repeating the integer comparison under affine costs gives a factor at most $1.030$ on all twelve empirical distributions. These bounds hold within their respective cost models.

A lower bound on every split price permits a common-price upper bound for adaptive rules. Measurements of $r(0,n)$ alone do not give that lower bound. A device can be faster on two smaller chunks, and contention or memory layout can change their costs. An observed clock also credits time avoided on erroneous rejections. The cost-aware theorem therefore supplies a diagnostic, with assumptions to test before using it to select a policy.

### Estimating the price threshold from prior counts

For known prices, consider committed lower-tail rules with nonincreasing rewards. As the full count rises, coupled prefix counts rise and the first rejection moves later or disappears. The expected net score is nonincreasing in the full count. Proposition 4 uses this ordering to bound expected regret of empirical maximization over any such fixed family by $R\sqrt{\pi/(8m)}$, for $m$ independent identically distributed full counts and score range at most $R$ per rule. A two-action construction gives a lower bound of $R/(16\sqrt m)$. The rate does not require counting schedules. Checkpoints within one start are correlated, so inserting the number of archived checkpoints for $m$ would be unjustified.

Proposition A.2 allows arbitrary dependence within each start and unequal numbers of observed checkpoints. Suppose $m$ independent starts from one law each contribute at most $H$ checks. Let $p$ be the expected fraction of those slots that are occupied. The selector uses all counts. If every score lies in $[-R,R]$ and has range at most $R$, its expected regret per check under the length-weighted count law is at most
$$
R\frac{\sqrt{\pi/8}+\sqrt{1-p}}{\sqrt{mp}}+2\epsilon,
$$
where $\epsilon$ bounds any approximation error in the per-count scores uniformly. The proof draws one random slot per start only for analysis. Repeating one informative observation throughout a start gives a matching worst-case rate. This is a learning guarantee for a stable workload. A change of device or count law requires additional evidence.

[Appendix I](boundary/TRANSFER.md) gives a simultaneous alternative for selecting among policies after seeing the data. Let $b$ be the observed number of checks divided by a fixed upper bound on checks per start. Let $\gamma$ bound the change in the count CDF and $\eta$ bound the error of a candidate's conditional score. For $b>0$, subtract
$$
\min\left\{1,\gamma+\sqrt{\frac{\ln(2e/\delta)}{2b}}\right\}V+\eta
$$
from its empirical saving, where $V$ is total variation of the score over successive counts. The resulting lower bounds hold jointly with probability at least $1-\delta$ for independent identically distributed source starts. Abstain if none is positive or there are no checks. This result concerns expected saving per check. For a ranked group, a shift in error locations at fixed count also requires control through $\eta$.

## S5. Training experiments

The five [paired comparisons](EVIDENCE.md) used small convolutional networks on noisy CIFAR-100 and resized Tiny ImageNet. The targets were 486 and 117 correct predictions out of 6,000. A full pass was required at the first successful check on a late grid. A rejected checkpoint left training unchanged. These five studies are conditional on one Apple M1, the chosen panels and early targets. There were 165 failed attempts among 1,680. Different arms on a given start shared initialization and minibatch order, then trained independently.

Let $W_{ia}$ denote time on start $i$ under arm $a$ and $H_{ia}$ indicate a verified hit. We report $C_a=\sum_i W_{ia}/\sum_i H_{ia}$, with failures paying through update 240. Relative savings against $b$ are $100(1-C_a/C_b)$. The clock included initialization, preparation, training, scoring, synchronization and decisions. Development, tuning, shared loading, warm-up, writing and final audits were outside it. Intervals are pointwise 97.5% paired bootstrap ranges from 20,000 resamples of starts. They do not adjust for selecting contrasts after inspection.

### Controls and error protection

The two earliest studies used the within-start average of two full controls for the primary comparison. Later comparisons used a single full control and changed the implementation across studies. A [joint screen](../readcost/CAP.md) chooses rejection regions and future prefix lengths using a development model with a charge for extra reads. A simpler control first reads 2,560 images, then reads to 4,096 only for an intermediate range of counts. The [history rule](../plaincheck/THEORY.md) deliberately revisits examples that the previous checkpoint got right, pads to a fixed size and samples additional images uniformly. Its conditional test accounts for that selection. This policy lies outside the uniform-prefix certificate.

On a passive path the first passing checkpoint is determined independently of screening randomness. A valid marginal test there suffices for that first hit if sampling is independent of the path and predictions are invariant to batching and order. History-dependent tests require the corresponding conditional protection. The 1% cap is per protected decision. It does not control the chance of any error across all starts or guarantee recovery after a miss.

![Figure 6. Validation images and elapsed time per verified hit in two studies with 36 starts per task. Bars are paired intervals for time. A negative reduction means the screen cost more. The two-look comparator already removes most of the work saved by the joint policy.](figures/training.png)

### What the clocks showed

On the residual network, the joint screen saved 15.13% and 21.78% against full checking. Against the two-look control the differences were 1.62% with interval [−0.15, 3.47] and 2.41% with interval [0.23, 5.01]. Only 17 of 36 Tiny ImageNet starts succeeded, one below the required minimum. The [replication](../replicate/results/REPORT.md) therefore failed its primary two-task criterion. The separate added-value criterion also failed. Against a control that could stop early along a fixed order, the intervals for the joint advantage included zero on both tasks. The joint policy increased reads from 267 to 430 and from 486 to 783.

On the [plain network](../plaincheck/results/REPORT.md), the full implementation combining a packed optimizer and full-panel batches saved 4.48% and 6.03% relative to the previous full control. The history screen increased reads from 97 to 161 and from 212 to 328. It reduced scored images by 13.70% and 18.23%. Time savings were 0.11% with interval [−2.71, 2.76] and −0.22% with interval [−3.92, 2.50]. Both intervals allow modest gains or harms. Neither a proof of equivalence nor a demonstrated speed advantage follows.

### Why a later start remains a serious alternative

A delayed full schedule can omit entire checkpoints. It can also pass over the first hit. Once a recorded run stopped, subsequent outcomes were unavailable. A delayed start chosen using an earlier residual session skipped 7 of 32 recorded hits on CIFAR and 3 of 17 on Tiny. Depending on unobserved continuations, the modeled savings span the measured gain of the joint screen on CIFAR. A hindsight schedule assuming persistent passes can outperform the screen on either task. Appendix D gives the bounds and the evidence against assuming persistence. A fair contest requires continuing training beyond the first hit or assigning schedules prospectively.

## S6. Forecasting wall time

An [earlier synthetic pilot](overlap/README.md) missed its two-percentage-point tolerance on ten of twelve comparisons. An [archived forecast](predict/README.md) using the later workload's image and read counts called all ten residual directions correctly. An always-positive guess matched that performance. Substituting earlier counts missed all three available Tiny ImageNet intervals. This motivates a separate [timing protocol](dial/PROTOCOL.md) which freezes prices, decisions and predictions before measuring the evaluation paths.

### What was fixed before evaluation

The calibration timed 23 chunk sizes in 12 interleaved repetitions for each combination of seven execution settings and two output widths. The settings comprised three plain CNN widths, two residual widths, a small vision transformer and a CPU implementation of the smallest CNN. Each met four streams of counts, one per task and source architecture. The forecasting algorithm used counts from the earlier study to choose single and adaptive screens. An integer check verified all 84 policies, including the image-only controls. The largest rejection probability over passing counts was below 0.01.

The [frozen forecasts](dial/FREEZE.md) precede the evaluation clocks. The count archives were public, and the later schedules entered the whole-loop predictions. For each of 28 cells, 160 sampled checks shared their prefix counts across four policies timed in random order. These counts determined when to stop. Random inputs and random weights determined how long scoring took. The 4,480 sampled checks are repeated draws from four streams. They do not represent 4,480 independent training runs.

![Figure 7. Frozen forecasts and subsequent measurements relative to a single full batch. The dashed line denotes perfect prediction. Vertical bars show 95% bootstrap intervals over sampled checks. Each panel contains 28 cells, all on one computer.](figures/forecast.png)

### Which forecasts survived?

Of the 56 comparisons of single and adaptive screens against full evaluation, 49 forecast intervals excluded zero. All 49 predicted savings and all 49 showed savings. The declared direction test, P1, required at least four predictions on each side. It was therefore inconclusive before any timing took place. The regression of measured on predicted savings had slope 1.003, within the declared range [0.8, 1.2]. The median absolute error was 3.69 percentage points, above the tolerance of 3.00. The magnitude test, P2, failed.

A rule choosing the single screen whenever its predicted saving was positive used 79.96% of full time on the arithmetic mean of cell ratios. Always using a single look took 80.36%, the image-only choice 80.88% and direct evaluation 100%. The rule met P3. Its entire advantage over always taking one look came from the only cell in which it chose direct evaluation. Always using the adaptive policy, outside the declared P3 alternatives, took 74.76% in a descriptive comparison.

A second measurement found changes greater than 10% in 43 of 322 mean chunk prices. Retaining the original prices but substituting the actual paths changed predicted savings by a median absolute 2.36 points. Comparing these repriced paths to the observed clocks gave a median absolute difference of 1.45 points. Path differences include resampling noise. Price differences include errors of additivity. The two medians need not sum to the median absolute error.

Across 822 passing draws, two distinct checks were wrongly rejected by at least one policy. There were four missed decisions in total, one each for the single and image-only screens and two for the adaptive screen. These arms shared sampled counts. The exact risk checks concern the underlying randomized experiment, independent of realized miss frequencies.

### Comparing entire loops

We replayed 36 archived starts per stream with six policies each. The clock covered initialization, optimization steps on random inputs and the checks. All 864 executions finished with no recorded screening miss. The delayed baseline omitted all checks before the earliest recorded hit in its evaluation stream. This uses hindsight and cannot skip a recorded first hit. On both plain streams it skipped no checks, so differences between full and delayed full reflect repeated timing of the same schedule.

**Table 8.** Total seconds across 36 replayed starts. Delay uses full validation at the hindsight start. Combined applies the adaptive screen at that same start. The single and adaptive columns retain the original grid.

| Stream | Full | Single | Adaptive | Delay | Combined |
|---|---:|---:|---:|---:|---:|
| Plain, CIFAR | 13.51 | 13.20 | 13.11 | 13.35 | 13.07 |
| Plain, Tiny | 16.85 | 15.98 | 15.71 | 16.99 | 15.78 |
| Residual, CIFAR | 38.81 | 33.51 | 32.66 | 34.81 | 31.21 |
| Residual, Tiny | 53.46 | 44.39 | 42.05 | 45.84 | 38.45 |

Both declared residual comparisons passed. Relative to delay, the adaptive policy on the original grid saved 2.15 s [0.90, 3.45] on CIFAR and 3.79 s [2.32, 5.25] on Tiny. Combining delay with screening saved 3.59 s [2.50, 4.80] and 7.39 s [6.01, 8.84] relative to delay alone. Brackets give 95% paired bootstrap intervals over starts.

In an [exploratory comparison](dial/contrasts.py) against the single look, the adaptive policy reduced elapsed time by 0.66% [−0.82, 2.32] and 1.69% [0.46, 2.89] on plain streams and by 2.55% [1.29, 3.75] and 5.28% [2.91, 7.05] on residual streams. These differences concern savings at measured prices, so they can exceed a bound on relative break-even prices.

The [sixth arm](dial/README.md) delayed the start using an earlier session. Granting it an immediate pass whenever it skipped a hit reduced residual totals to 29.82 and 41.72 seconds. Those hypothetical continuations put it ahead of the adaptive arm on the original grid. Whether this competing schedule would retain its hits in actual training remains unresolved.

## S7. A prospective test of example priority

A reusable labeled panel allows earlier models to identify likely errors. We trained four auxiliary models per task and ranked examples by their error counts, breaking ties with a fixed random order. We used separate panels of 12,288 examples for development and evaluation from the training portions of [MNIST](https://bottou.org/papers/lecun-98h) and [Fashion-MNIST](https://arxiv.org/abs/1708.07747). The remaining 35,424 examples trained two-hidden-layer networks of widths (128,64) and (256,128) respectively. No official test labels entered the study.

On twelve development starts per task we set the passing count to the median at update 320, rounded down. We began validation one scheduled check before the earliest development hit. Every arm used this grid with 16 updates between checks and a horizon of 480. The frozen targets were 11,490 correct at or after step 256 on MNIST and 10,339 at or after step 160 on Fashion-MNIST. We have no evidence about hits before these grids.

The [search](priority/SEARCH.md) compared 71,717 policies, including 12,881 uniform policies, using 32 paired permutations per development check. Each family chose one or up to three reads on an eleven-length grid. We split the 1% risk into integer multiples of 0.1% and used exact hypergeometric upper tails of error counts. Ranked policies inspected a fixed group with the first prefix. Each rule confirmed every success in full.

We committed the [design](priority/PROTOCOL.md) before development and the [price forecasts and policies](priority/development/freeze.json) before evaluation. Twenty fresh starts per task ran in five arms each on one CPU thread, balanced across order positions. The primary comparison required at least 12 full hits, identical first hits, no disagreement on overlapping predictions, at least 3% lower time per hit than both uniform multistage and full validation, and positive lower endpoints of both paired 97.5% intervals. Both tasks had to pass. Forecasts omitted repacking overhead, which was included in wall time. Training and scoring the four ranking models were charged separately.

### What the extra information changed

On failing checkpoints, 12.5% of the MNIST validation examples accounted for 84.72% of errors. The corresponding figures on Fashion-MNIST were 25% and 88.29%. The groups had been chosen using the four auxiliary models. The following post hoc calculation asks whether additional uniform reads could compensate for that information on the observed distribution.

**Proposition 12.** Partition all prefix lengths into consecutive bins. Let $s_i$ be the maximum unconditional probability of a correct rejection at the right endpoint of bin $i$ and $g_i$ the unseen fraction at its left endpoint. For uniform screens without identities or other side information the adaptive price is at most
$$
\max_{i\le j}\frac{g_i s_i+\sum_{\ell=i+1}^j g_\ell(s_\ell-s_{\ell-1})}{1+s_j-s_i}.
$$
Indeed, for first bin $i$ and total correct rejection probability $u$, one can simulate every decision through bin $\ell$ using that bin's right endpoint. The cumulative correct mass is therefore at most $\min(u,s_\ell)$. Filling these caps as early as possible bounds gross reward above. Mean visits are at least $1+(u-s_i)_+$, since any rejection in a later bin requires another visit. Their ratio is linear fractional between successive caps. It suffices to check $u=s_j$ for $j\ge i$.

Using bins of 64 items and [integer bounds](priority/PRICES.md) on the full-arm distributions through first hit, the uniform adaptive prices were at most 0.14620 and 0.32043. The frozen single ranked looks at lengths 5,120 and 6,144 achieved at least 0.20205 and 0.35988. This separation covers every integer length and every number of adaptive reads, at a fixed first choice or with a separate cap for each first choice. It uses the empirical laws of 48 and 148 checks, linear scoring costs and a group already known. It excludes policies using the training step, identities or earlier checkpoints. It concerns the price threshold on these samples and has no sampling-error guarantee for future runs.

**Giving the comparator the same ranking.** A second post hoc control scores prefixes of the entire historical ranking in its original tie order. Give it free reads after the first, arbitrary jumps and randomized decisions. On a failing pattern let $\tau$ be the position of the first error beyond the allowance and $g(n)=1-n/N$. The best possible gross reward is exactly
$$
\alpha g(1)+(1-\alpha)g(\tau).
$$
A passing pattern can agree through $\tau-1$ by being correct thereafter. Coupling the decisions shows that at most $\alpha$ probability can be spent before $\tau$. Spending this probability at item one and otherwise inspecting until $\tau$ attains the bound. Averaged over all checks with zero reward on passes, the [fixed-order ceilings](priority/FIXED_ORDER.md) are 0.16414 and 0.34044 rounded up. The ranked single rule exceeds them by at least 23.0% and 5.7%. It uses the same ranking but draws a uniform complement, so the test can infer failure before the decisive error. Other randomized uses of historical scores remain open competitors.

![Figure 8. A compares single-look prices on the eleven-length grid. The pale extensions reach upper bounds for any uniform adaptive rule on that grid. B compares ranked multistage training with full and uniform multistage validation. The rows follow the same task order as A. Bars are paired 97.5% intervals. The dashed line marks the 3% target.](figures/priority.png)

### What the clock charged

**Table 9.** Mean milliseconds per verified hit across 20 starts per task. Each observed time includes initialization and any reordering of inputs. The four auxiliary models are charged separately below.

| Screening rule | MNIST forecast | MNIST time | Fashion forecast | Fashion time |
|---|---:|---:|---:|---:|
| Full | 1212.7 | 941.7 | 994.1 | 1714.8 |
| Uniform single | 1202.6 | 992.6 | 966.6 | 1633.5 |
| Uniform multi | 1200.5 | 1017.5 | 966.5 | 1615.1 |
| Ranked single | 1178.8 | 1027.7 | 955.2 | 1578.2 |
| Ranked multi | 1174.1 | 1000.2 | 954.8 | 1586.2 |

Every arm recovered all 40 first scheduled hits. No overlapping prediction differed. Neither task passed the primary criterion. Against uniform multistage, ranked multistage saved 1.69% on MNIST (97.5% interval −6.85% to 9.16%) and 1.79% on Fashion-MNIST (−7.57% to 8.23%). The forecasts were 2.20% and 1.21%. Against full validation the changes were −6.22% and 7.50%. Uncertainty includes variation across paired starts within this session. Shared load and fixed panels limit interpretation.

On MNIST the 18.1 ms saved on validation relative to full evaluation did not cover the extra 22.6 ms of setup. Identical training steps also took 54.1 ms longer on average. On Fashion-MNIST, full validation cost 404.1 ms per start even though the development tariff applied to the observed checks implied 166.2 ms. Charging 4.67 and 7.41 seconds once for the respective rankings made the campaigns 21.26% and 21.14% slower than uniform multistage. Against uniform multistage, the validation component alone saved 13.6 and 20.7 ms per start. Even matching setup and training times at these measured validation costs would yield only 1.34% and 1.28% savings. The [study report](priority/REPORT.md) includes all timed controls and a split by session half.

### What if a later hit is acceptable?

A [supplementary replay](priority/SCHEDULES.md) optimized a common subset of full validation times using development only. Dynamic programming tracked the unresolved starts and total cost at each update, covering 32,767 MNIST and 2,097,151 Fashion-MNIST subsets. The choices delayed 15 MNIST hits and lost five Fashion-MNIST hits on evaluation. A simpler development-selected late start on Fashion-MNIST cost 1538.2 ms per hit in replay, below the measured ranked times, with two delays and no losses. This calculation assumes omitted checks do not alter the cost of any other step. It changes the endpoint and cannot establish a measured speed advantage.

### Can earlier full runs supply the ranking?

A [retrospective check](priority/CACHE.md) used the same panel identities across training starts on noisy CIFAR-100 and Tiny ImageNet. We took the last complete predictions of earlier full runs and ranked by prior correctness. Correct answers were rare on these low-target tasks, so the inspected group prioritized likely correct examples. The targets were 486 and 117 out of 6,000. Two rules kept the group and prefix fractions from the ranked single policies above. We retained the original grids in the later full arms, totaling 1,062 checks over 144 starts.

**Table 10.** Prices as fractions of full image work. The uniform column rounds the upper bound over all adaptive lengths up. The other columns round ranked single prices down. Four and All use the last four or all earlier starts. Rules A and B inspect groups of 750 and 1,500 in total prefixes of 2,500 and 3,000.

| Network and data | Uniform | Four A | Four B | All A | All B |
|---|---:|---:|---:|---:|---:|
| Plain, CIFAR | 0.18513 | 0.15987 | 0.16784 | 0.17687 | 0.20132 |
| Plain, Tiny | 0.22170 | 0.18943 | 0.17362 | 0.22554 | 0.21686 |
| Residual, CIFAR | 0.39004 | 0.37163 | 0.34496 | 0.37991 | 0.35950 |
| Residual, Tiny | 0.39964 | 0.38607 | 0.34313 | 0.41004 | 0.36116 |

With four earlier models, neither rule cleared the uniform upper bound. With all 24 earlier plain or eight earlier residual starts, rule A cleared it on both Tiny streams and rule B on plain CIFAR only. These outcomes do not identify a single winning rule across streams. Overlap with an upper bound alone is inconclusive. These are additional calculations on existing trajectories already used in this project. They supply no independent timing or generalization guarantee.

## S8. When can a cache repay its cost?

The earlier comparison considered the cost of four dedicated models. In a sequence of restarts the first models can also be useful attempts. Can their predictions pay for the cost of constructing a ranking?

### A guarantee from partial information

Suppose a controller pays to inspect a group of $A$ items and a uniform sample from the remainder. Let $k$ be the total errors at a failing checkpoint and $c$ the errors in the group. Define $r_k(c)$ as the suffix cost times the probability of rejection at this first look. Let $\mu_k$ count such failures in expectation per start, through the first qualifying checkpoint. Suppose the group captures at least $M$ errors in expectation summed across these failures. A sharp lower bound on expected credit for skipped suffixes is

$$
V(M)=\max_{\lambda\ge 0}\left\{
\lambda M+\sum_k\mu_k\min_c[r_k(c)-\lambda c]\right\}.
$$

To see why a single average can suffice, place a straight line of slope $\lambda$ beneath each credit curve. Raise each line until it touches. Adding their expectations gives the expression in braces. The least favorable mixture fills the cheapest segments of the lower convex hulls first. Its attained credit equals the best such bound. Sharpness concerns the allowed error placements. A particular network may realize far fewer placements.

[Appendix J](cache/QUALITY.md) combines this bound with a lower bound on the expense of any adaptive uniform screen at the same scheduled checkpoints. It allows nonlinear chunk prices and charges for training, the first starts, acquiring the history and the risk of continuing after a missed hit. In a 40-item example a zero-miss screen retains the entire worst-case credit over an interval of capture levels. At $M=39$ it can certify a 3% gain after seven further starts where the simpler sufficient test allowing 1% misses needs 22. The competing uniform screens keep their 1% allowance. These are sufficient campaign lengths in a constructed example.

The capture guarantee evaluates a specified screen. Can we instead design a screen against the worst allowed placement? [Fauss, Zoubir and Poor](https://arxiv.org/abs/1811.04286) develop minimax sequential tests for Markov processes. [Appendix L](cache/MINIMAX.md) gives a finite-panel formulation for the present problem. It assigns a price to each risk constraint and uses a least favorable distribution over error placements. For fixed prices and distribution, the controller chooses any later length by comparing the cost of rejection with the expected cost of another chunk. With six items, one priority item and permissible total lengths 3, 4 and 6, the optimal worst-case validation charge per expected hit is 10.95205 units (rounded) with adaptive reads and exactly 11.0875 with one partial read. Both use the same rule across a failure and a terminal pass, under a 1% cap. This example includes missed successes but omits training and the cost of learning the group.

### Paying for the first two starts

We ran 16 paired campaigns of eight starts per task and strategy on Fashion-MNIST and [Kuzushiji-MNIST](https://arxiv.org/abs/1812.01718). Each split the 60,000 training examples into 35,424 for training and disjoint development and evaluation panels of 12,288. The networks have one hidden layer of width 96 and two of widths 128 and 64, respectively. We used one CPU thread, FP32, AdamW, batches of 128 and a 176-update limit. Validation every four updates deliberately makes the first hit valuable and the check expensive. This workload is a stress test of validation overhead.

On 14 development trajectories per task, the median correct count at update 120 set the targets of 9,903 and 10,373. The common grid started at updates 88 and 92. Starting full checks later, at 112 and 120, minimized development time per eventual hit on the 12 nonanchor paths. We froze a uniform policy, a single ranked look and multistage policies before timing. Each policy paid for its own within-campaign preparation. After two ordinary uniform starts, the ranked screens retained predictions from verified hits only. They then paid to extract scores, select a group, draw a fresh random complement, construct decision tables and repack the inputs. They used this order for the next six starts. A missing cache triggered a uniform fallback.

Margin prioritizes low sums of within-model ranks of the true logit minus its strongest rival. [Pleiss and colleagues](https://arxiv.org/abs/2001.10528) used this margin to study mislabeled training data. Votes prioritizes historical errors. Union inspects every item either model missed, adapting the hard group of [DPVS-Shapley](https://arxiv.org/abs/2410.15093). Bet uses historical error frequencies as fixed predictors and tests residuals in a uniform stream. It draws on [BranchCert](https://arxiv.org/abs/2611.41181) and [sequential evaluation](https://arxiv.org/abs/2607.17409). These adaptations require a full count to succeed. The [betting argument](cache/BET.md) and [comparison of assumptions](cache/RELATED.md) describe their scope.

All screens protect the first scheduled pass at marginal 1% risk on passive trajectories with invariant predictions. The random order couples outcomes within a campaign. We resampled whole paired campaigns 20,000 times for 97.5% percentile intervals. These are per contrast on each fixed panel and shared machine. The [timing criterion](cache/PROTOCOL.md) required at least 3% savings with positive lower endpoints against both Full and Uniform on both tasks, sufficient verified hits and exact agreement on overlapping predictions and realized first hits for every screen.

### An empirical limit on improving the ranking

Across 2,048 starts, all attempts eventually succeeded. Margin used 12.15% and 13.43% fewer items than Uniform. Yet it cost 4.96% more on Fashion-MNIST and 2.19% more on KMNIST. Validation saved 2.39 and 3.96 ms per hit, while preparation alone added 5.50 and 4.71 ms. The KMNIST Uniform and Union screens each delayed one hit. Late, using full validation, delayed 101 and 62 of 128 first hits. It was fastest on eventual success. The [complete comparison](cache/REPORT.md) includes forecast errors, all seven contrasts and component costs.

Could a better ranking fix this? On later starts Single captured 95.19% and 96.81% of all errors in failing checkpoints. But the inspected prefix already used 5,120 items. [Appendix K](cache/TRANSFER.md) keeps the measured training and preparation charges and prices validation chunks at frozen development rates. Even granting rejection of every later failure at this prefix, Single would cost 67.91 and 101.89 ms per hit against targets of 65.00 and 99.53 ms. This accounting argument rules out improving placement alone under those prices. It leaves open shorter prefixes or cheaper preparation. The zero-miss credit equality in the small example also fails on both observed profiles.

## S9. Does cheaper preparation change the result?

The repeated computation of hypergeometric thresholds offered a controlled intervention. The original algorithm computed large integer counts of error placements. We instead enclose each boundary probability between fixed-point integers, round both ends outwards and fall back to the original recurrence whenever an interval straddles a decision. [The proof and implementation](fast/CUTOFF.md) give the same thresholds under either route. No arm receives a precomputed table. Every screen has access to the acceleration. A duplicate arm, Legacy, keeps the original calculation for the identical Margin policy.

The [follow-up protocol](fast/PROTOCOL.md) transferred the policies without refitting to 24 new eight-start campaigns per task. We reused the two panels. Two randomized Latin blocks of twelve campaigns balanced arm position within task. The twelve arms included three screens transferred to the later grid. All 4,608 attempts eventually succeeded. The [audit](fast/REPORT.md) compared all 345,100 entries across 160 distinct tables. Margin and Legacy produced identical cached scores, predictions on inspected items, chunks, decisions and hits. This paired comparison isolates the implementation change. Differences between studies also include new seeds and machine conditions.

**Table 11.** Measured milliseconds per verified hit, including ranking and setup. Original and Fast use different groups of training seeds. Within Fast, Legacy repeats Margin with the original decision tables on exactly the same seeds. Late variants transfer the screened policies to the development-selected delay. A dash marks an arm absent from the original comparison.

| Strategy | Original F | Fast F | Original K | Fast K |
| --- | ---: | ---: | ---: | ---: |
| Full | 74.72 | 88.02 | 124.75 | 125.63 |
| Uniform | 72.25 | 77.01 | 109.80 | 110.26 |
| Votes | 75.32 | 76.83 | 112.36 | 106.92 |
| Union | 76.54 | 76.48 | 110.46 | 107.38 |
| Bet | 79.21 | 83.33 | 127.31 | 118.74 |
| Single | 73.10 | 76.96 | 108.55 | 106.75 |
| Margin | 75.84 | 73.78 | 112.21 | 105.43 |
| Legacy | – | 83.29 | – | 112.60 |
| Late | 67.16 | 66.20 | 85.01 | 87.18 |
| Late Uniform | – | 68.32 | – | 89.76 |
| Late Single | – | 68.51 | – | 90.12 |
| Late Margin | – | 67.69 | – | 87.20 |

F denotes Fashion-MNIST and K denotes KMNIST. Original used 16 campaigns of eight starts per strategy and task. Fast used 24 campaigns of eight. Each pair of strategies shared training seeds within a study. Arbitrary-precision arithmetic and interval arithmetic made the same decisions throughout the paired implementation comparison.

![Figure 9. Time saved per verified hit with the accelerated implementation. Positive values favor the named ranked method. Points use total elapsed time divided by verified successes. Bars give paired 97.5% campaign bootstrap intervals conditional on the observed panel. Late changes the first eligible checkpoint. Legacy changes only the table implementation.](figures/cache.png)

### The implementation passed its test

Against Legacy, Margin reduced time per verified hit by 11.42% on Fashion-MNIST and 6.37% on KMNIST. The respective 97.5% paired campaign intervals were 8.52% to 14.34% and 3.47% to 9.96%. Preparation fell from 11.00 to 2.67 ms and from 8.68 to 2.59 ms per hit. Validation itself changed by less than 0.1 ms per hit on either task. These component differences do not sum to the total gain without the measured differences in model setup and training.

For the two tasks respectively, Margin saved 16.18% and 16.08% versus Full. Against accelerated Uniform it saved 4.19% (0.24% to 8.67%) and 4.38% (2.32% to 6.37%). The savings against Uniform were positive in each of the four task-by-block comparisons. The paired intervals are per comparison, conditional on these two panels. The lower endpoints support a positive difference against Uniform but lie below 3%.

### Why the stronger claims failed

Margin returned all 384 first hits, as did Uniform. No overlapping prediction differed. The common-grid protocol required every screen to agree with Full. Union delayed one KMNIST hit, so the method criterion failed there. Differences against Votes, Union and Single had intervals spanning zero on both tasks. The best measured mean on each original grid is insufficient to conclude superiority to those alternatives.

Allowing any success by the horizon changes the comparison. Late reached all 384 targets and cost 66.20 and 87.18 ms per hit, while recovering only 61 and 95 of the original 192 first hits per task. Transferring Margin to this later start preserved every later-grid hit but cost 67.69 and 87.20 ms. This comparison did not retune the screening lengths for the later grid. Neither the complete competitor test nor the delayed strategy test passed.

The clock charges all ranking operations and both starts that supplied the history. It excludes the one-time 0.30 s build, input loading, offline development and analysis. As a sensitivity check we charged the entire multi-policy development search and compilation to Margin alone. At these observed rates it would take 151 and 93 eight-start campaigns, respectively, to recoup that bill against Full. This extrapolation assumes stable future costs and yields. It is a warning against deploying an expensive search for a short series of restarts.

### What if a deployment retains its decision tables?

For a fixed rule the threshold array depends on four integers, the remaining population, draw count, maximum errors and risk allocation. A fresh ranking can reuse the same thresholds even if no example retains its position. We therefore [registered a separate transfer](warm/PROTOCOL.md). Each strategy started with empty storage and paid for each distinct table once. A group whose size changed could still require new tables. Every campaign paid for its own training, history extraction, ranking and input packing. Only tables persisted.

We divided the previous training pool into 23,136 training and 12,288 validation cases per task. These panels were disjoint from the earlier campaign validation panels. They came from examples available to earlier training runs. Since both the split and the implementation changed, differences across studies cannot identify a causal effect of table reuse.

Each of ten strategies used 20 paired campaigns of eight starts per task. The point estimates charge the first campaign. The 97.5% intervals resample only the subsequent 19 campaigns in pairs. They describe performance after initial setup, conditional on the panel and observed history. Union may still incur related costs across campaigns. Having seen the previous results, we restricted the first-hit condition in this new protocol to Margin and Uniform. The earlier joint failure stands.

**Table 12.** Time per verified hit with persistent thresholds, in milliseconds. All includes the first build. Warm omits the first campaign. First counts exact first hits across all 160 starts. The Python arms use arbitrary-precision integers.

| Strategy | F all | F warm | F first | K all | K warm | K first |
|---|---:|---:|---:|---:|---:|---:|
| Full | 80.72 | 80.66 | 160 | 106.53 | 106.73 | 160 |
| Uniform | 72.69 | 72.53 | 158 | 96.51 | 96.58 | 160 |
| Python Uniform | 73.24 | 72.88 | 158 | 96.14 | 96.13 | 160 |
| Votes | 71.47 | 71.65 | 159 | 93.90 | 94.01 | 160 |
| Union | 71.79 | 71.17 | 159 | 93.43 | 93.64 | 159 |
| Bet | 79.63 | 79.62 | 159 | 104.27 | 104.53 | 160 |
| Single | 70.96 | 70.92 | 159 | 93.64 | 93.87 | 160 |
| Python Margin | 72.47 | 72.03 | 159 | 92.32 | 92.15 | 160 |
| Margin | 71.22 | 71.48 | 159 | 91.36 | 91.45 | 160 |
| Late | 64.47 | 64.35 | 59 | 79.09 | 79.30 | 39 |

Across 1,480 requests there were 182 table builds and 1,298 cache hits. Both pairs of numerical implementations agreed on every observed decision. With reuse, the overall gains from accelerated Margin versus Python Margin were 1.74% and 1.04%. After the first campaign they were 0.75% (−1.21% to 3.61%) and 0.77% (−0.95% to 2.51%). This comparison does not support a persistent benefit from faster arithmetic once the tables are in memory.

Against Full, Margin saved 11.77% and 14.24% including the first build. Against Uniform it saved 2.03% and 5.33%. In subsequent campaigns the latter comparison gave 1.45% (−1.39% to 3.97%) and 5.31% (3.12% to 7.35%). On Fashion-MNIST, Margin delayed one first hit and Uniform delayed two. Both preserved all 160 first hits on KMNIST. The [transfer test](warm/REPORT.md) passed on KMNIST alone.

The single ranked look was 0.26 ms faster per hit than Margin on Fashion-MNIST. On KMNIST, Margin saved 2.43% against Single, below the required 3%. No strategy using the proposed ranking cleared all controls on both tasks. Late was fastest for eventual success, recovering only 98 of 320 original first hits.

## S10. Interpreting the image studies

The three campaign studies separate the effect of choosing a ranking from the cost of implementing its test. Rebuilding an identical table is avoidable across campaigns. The algorithm for computing it matters most when the key changes or storage is short lived. When a deployment can keep the tables, the relevant comparison charges each build once. On that comparison only one of the two tasks supported the proposed ranking over Uniform at the prespecified margin. The experiments do not establish that a large network on a different accelerator would make the same choice.

For a fixed validation grid, start by measuring full validation and the cost of splitting it. Estimate a power curve from earlier complete counts. If a single split is already profitable, several cheap looks may increase net savings. If the charge depends only on the destination index and every single look loses, Theorem 1 rules out a profitable committed list. For path-dependent prices one must first bound the incremental charges. Before ruling out adaptive screens, check whether prices are common, rewards match the model and the empirical distribution resembles the intended workload.

The distinction matters most when a first hit is essential. If the endpoint permits any later checkpoint, tune a delayed full schedule on separate starts as well. A [wider network](../transferlab/results/REPORT.md) reached 55% on all three starts at its first scheduled check. There were no failed checkpoints to shorten. None of the five earlier training studies passed its primary test on both tasks. The main article adds a second processor and pilot-selected schedules on new workloads. More intensive dense models, training to convergence, later targets and independent replication remain open tests.

## S11. Reproducing the earlier analyses

The [reproduction guide](README.md) separates evidence replay, numerical exploration and exact certificate checks. The [cache study](cache/README.md), [arithmetic intervention](fast/REPORT.md) and [table reuse transfer](warm/REPORT.md) include raw clocks, policy freezes and replay checks. The [earlier records](EVIDENCE.md) and the [priority study archive](priority/README.md) retain all failed attempts and missed criteria. Appendix A gives the general paid bounds, Appendix B treats uniform panels, Appendix C proves the free-observation reduction and Appendix D documents the earlier training comparisons. Appendices E through I give the fixed-risk bounds, counterexample, convergence proof, group envelope and shift analysis. Appendices J through M treat the cost of a ranking, the empirical profiles, robust policy design and the finite-depth decision rule. Appendix N gives the order invariance and empirical bound. Appendices O and P give the search and batching results. The [text study archive](scale/README.md) contains the paired CPU receipts, pilot, reproduction instructions and exact checks. Computational checks and internal AI reviews provide reproducibility evidence. The manuscript has not undergone external peer review.
