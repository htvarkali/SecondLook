# Prior work on the chronological validation objective

**The general optimization framework is established.** An exact solution for a particular schedule family requires a separate argument. The sources checked did not supply these exact formulas. Priority remains open.

## The game

Choose a distribution over assignments of $T$ times to $B$ independent validation orders. An adversary knows this distribution and fixes qualifying times $Q=(t_1<\cdots<t_q)$ before the draw. Let $D_j$ count distinct assigned slots among the first $j$ qualifying times. For identical predictions at the threshold each slot fails persistently with probability $p$. The expected number of qualifying checkpoints missed before the first verified hit, capped at $q$, is

$$
L_Q(A)=\sum_{j=1}^q p^{D_j(A)}.
$$

This follows by summing the probabilities of missing at least $j$ consecutive opportunities from the start. It is also the sharp upper envelope over arbitrary fixed qualifying prediction vectors under the common screen. A permutation of time labels can change which hits form an early prefix. Thus the symmetrization argument for the final term alone does not extend. This cost counts qualifying opportunities. It ignores elapsed time between them.

## Direct mathematical precedent

[Kawase and Sumita, Eq. (1)](https://arxiv.org/pdf/1805.07809#page=2) optimize a distribution over feasible sets against a worst-case objective. The following reduction is ours. Use pairs $(t,b)$ as elements and allow at most one pair per time, a partition matroid. Each scenario $Q$ has utility

$$
F_Q(A)=q-L_Q(A)=\sum_{j=1}^q (1-p^{D_j(A)}).
$$

For a partial assignment, count only slots assigned so far. In any prefix the gain from an added pair is zero outside the prefix or for a repeated slot, and $(1-p)p^d$ for a new slot when $d$ are present. These gains decrease as the set grows. Thus each utility is monotone submodular, any feasible assignment can be completed without losing utility, and their randomized robust problem includes this game exactly.

[Their Theorem 4.7](https://arxiv.org/pdf/1805.07809#page=22) gives a $1-1/e-\epsilon$ approximation for utility under a matroid constraint. For ratio $r$ this yields only $L\le (1-r)q+rL^*$ for worst-case loss. The additive term can dwarf the optimal loss. Direct scenario enumeration also has $\binom{T}{q}$ entries. Exact minimax losses, simple schedules and compact certificates for this special case remain meaningful targets.

## Closely related models

- **Adversarial deletions.** [Sallam et al., NeurIPS 2020, problem (R) and footnote 2](https://papers.nips.cc/paper_files/paper/2020/file/b0c7ae2316c7e8214fd659e4bc8a0dea-Paper.pdf#page=4) optimize a sequence against removals from it. Copies can encode repeated actions. Here the adversary fixes the surviving indices before seeing the realized schedule. The natural variable-length utility above also fails their sequence diminishing returns condition. Appending a fresh slot to the empty sequence gains $1-p$, while appending it after a different slot gains $1-p^2$.
- **Early detection and ranking.** [Krause et al., JMLR 2008, §§6.4–6.5](https://jmlr.csail.mit.edu/papers/volume9/krause08b/krause08b.pdf) treat worst-case detection penalties and sensor failures. [Chen et al., AAAI 2023, §1.1](https://ojs.aaai.org/index.php/AAAI/article/download/25862/25634#page=1) minimize worst-group coverage time through a common ordering. The validation assignment can reuse a slot, and each scenario counts only its own subsequence of times.
- **Imperfect search and inspections.** [Clarkson and Lin, §1](https://arxiv.org/pdf/2305.10342#page=1) minimize expected detection time for a hidden location with independent detection attempts on revisits. [Rothenstein and Zamir, §1.1](https://ratio.huji.ac.il/files/dp151.pdf#page=3) study elapsed delay after a strategic violation with an imperfect inspection and a perfect endpoint. Persistent failure of a reused order is the relevant dependence here.
- **Channels and interrupted schedules.** [Tan et al., §§2–3](https://arxiv.org/pdf/1404.3265#page=4) consider two users finding a shared channel under persistent availability. [Banerjee and Ulukus, INFOCOM 2022](https://user.eng.umd.edu/~ulukus/papers/conf/infocom2022.pdf) analyze a bounded number of blocked time slots under a cumulative information-age cost. These capture persistence and timing separately. Their objectives differ from a hidden chronological subsequence scored by distinct cached orders.

A useful empirical comparison should report the all-miss rate, missed qualifying count and elapsed time separately. A better bound for one quantity need not improve either of the others.
