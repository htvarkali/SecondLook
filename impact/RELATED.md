# When does skipping a measurement make training faster?

A restart controller can preserve every decision, avoid many gradient calls and still lose to simply training longer. We ask whether verifying that a proposed measurement is redundant saves elapsed time **and** whether the resulting controller beats alternatives that can change which starts succeed. These are separate comparisons.

## What prior work already covers

| Question | Closest precedent | Consequence for this study |
|---|---|---|
| When can we decide before acquiring a feature? | [Javdani et al., Eq. 2](https://proceedings.mlr.press/v33/javdani14.pdf#page=3) stop when all surviving hypotheses belong to a single decision region. [Audemard et al., Def. 1](https://ijcai.org/proceedings/2022/0091.pdf#page=3) require a prime implicant for a sufficient reason. | We test a given block of inexpensive features for sufficiency. We do not search for a minimal explanation or optimal acquisition order. |
| Can a forest force an answer for every completion? | [Chen et al., §3.3](https://papers.nips.cc/paper_files/paper/2019/file/cd9508fdaa5c1390e9cc329001cf1459-Paper.pdf#page=6) sum individual tree maxima. [Devos et al., §§3.2–3.3](https://proceedings.mlr.press/v139/devos21a/devos21a.pdf#page=4) bound feasible ensemble scores during search. | The [filter](filter.py) applies the independent extrema to a scalar restart margin, fixing observed coordinates and leaving four free. Different trees can choose incompatible completions. An inconclusive bound calls the original paid model. |
| Are fast leaf masks and guaranteed early exits new? | [Lucchese et al., §§3.1–3.2](https://pages.di.unipi.it/rossano/assets/pdf/papers/SIGIR15.pdf#page=4) use bitvectors for tree traversal. [Jang et al., Prop. 1](https://www.mdpi.com/2227-7390/14/13/2343) certify that unevaluated boosting stages cannot change the winner. | We retain all leaves compatible with known features to decide whether a whole measurement can be skipped. The unobserved features can affect many trees at once. |
| What determines the value of a restart monitor? | [Streeter, Thm. 1](https://arxiv.org/pdf/1902.08285#page=3) optimizes success per expected cost. [Hansen and Zilberstein, Def. 9](https://www.cs.cmu.edu/~eugene/refs/f-thesis/Hansen-zilberstein-01.pdf#page=10) model paid monitoring alongside continued computation. [Jain and Vedam, Prop. 4.3](https://arxiv.org/pdf/2610.36544#page=9) characterize lossless action selection from coarser progress signals for a single restart under a residual budget. | The latter preprint studies conditional action values. We preserve the decision of a particular fitted model, including its mistakes. Training until the next check can yield a successful run even before the next prediction. |

## A falsifiable distinction

The [earlier image audit](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8211797710) motivated this question. Its adaptive subdivision and hypothetical free verification differ from the timed, single-bound implementation. Those skip counts cannot be carried into this study.

1. **Fidelity.** Compare the filtered rule with its unfiltered counterpart on identical starts. Any changed limit, stop, or success requires investigation. A certified decision can disagree with Cheap, so substituting Cheap on every skip would test a different policy.
2. **Implementation benefit.** Include every check, even when it fails to certify. Compare actual paired elapsed totals. Account separately for compiling the filter. A faster warm controller may never repay setup at a small deployment volume. Savings may also reflect avoiding the paid forest's inference overhead.
3. **Training benefit.** Compare elapsed time per solve against the cheap rule, waiting and uninterrupted training. Charge failures and report a ratio as undefined when there are no solves. A faster implementation of a weak policy may lose every comparison here.

### How much room is there?

Over the same starts let $T$ and $S$ be Selective's total elapsed time and solves. Set $B$ to the sum of Selective's disjoint `probe_ns` and `paid_ns` intervals. The former measures curvature acquisition and the latter measures paid inference. Do not subtract the cheap gate or training steps. Let $C$ be added verification and setup time. If all other intervals and decisions stay fixed, any bypass costs **at least** $(T-B+C)/S$ per solve. It can remove no more than $B$ and cannot change $S$. To beat Wait at its observed $R$ per solve, it must therefore have $C < B-(T-SR)$. If the right side is nonpositive, even a free oracle removing every targeted call cannot strictly win under this accounting.

Two stricter variants help identify the mechanism. Use the probe time alone to ask whether accelerating only the measurement could suffice. For this particular Certified rule, include both intervals but only at starts with a forced action. The difference between that removable time and $B$ quantifies how much headroom the filter leaves untouched. Both variants are diagnostic unless separately prespecified.

This is an interpretation tool, conditional on positive denominators and separately measured intervals. Cache state, scheduling and interactions between calls can change the remaining time. Direct timed runs decide the empirical comparison. The inequality alone gives no bound on a different machine.

The candidate contribution is an empirical account of where action preservation, elapsed savings and competitive restart decisions come apart. This targeted search establishes substantial overlap with existing techniques. It cannot establish priority. Evidence on two 26-class tasks and one computer would still leave larger models and hardware transfer open.
