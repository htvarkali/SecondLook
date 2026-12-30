# Priority review of the validation certificates and their search cost

**Verdict.** Retain the scheduling lemma as a candidate contribution. Credit the exact search cost to Lidbetter. The proof that certain local failures suffice against *every* schedule is doing the work. Neither the discovery-versus-verification gap nor the minimax search formula is new.

This review concerns the binary disclosure model in `notes/validation/README.md` and `SEARCH.md`. The audit checked original theorem statements and formulas through web and academic full-text searches, including 2026 preprints. This is a targeted priority challenge. Failure to find an exact precedent does not establish novelty.

## An exact reduction on the hard family

Fix the histogram, prices, grid and the first two structural conditions of the local result. Write $x_{ti}=1$ for a disclosed or actual **miss** one grid step after path $i$ first hits at $t$. Restrict the input family by setting every other post-hit cell to success, keeping only these immediate columns for positive-deficit groups $D$ free. On that slice the universal-optimality predicate evaluated on a fully specified input is exactly

$$
F(x)=\bigwedge_{t\in D}\mathbf{1}\!\left\{\sum_{i=1}^{h_t}x_{ti}\ge k_t\right\}.
$$

The upper direction uses the schedule-specific sufficiency proof. For the reverse direction, deleting just the deficient visit wins if its group has fewer than $k_t$ marks. No further failures are available there. When $k_t=1$ this is an OR in that group. A certificate for the positive side requires $k_t$ distinct marks in every group. In the larger promised family, these immediate witnesses are still sufficient and the restricted family still supplies worst cases. Other kinds of witnesses can exist outside the slice. The verifier must require genuine observations even when the searcher is promised enough marks.

## The decisive precedent

Thomas Lidbetter, [*Search Games with Multiple Hidden Objects*, SIAM Journal on Control and Optimization 51(4), 3056–3074 (2013)](https://doi.org/10.1137/120893938). The [published text hosted by LSE](https://researchonline.lse.ac.uk/id/eprint/55103/) gives the following results. The repository PDF includes a cover sheet.

- [Page 3059, §2 and Theorem 2.1](https://researchonline.lse.ac.uk/id/eprint/55103/1/__lse.ac.uk_storage_LIBRARY_Secondary_libfile_shared_repository_Content_Lidbetter%2C%20T_Search%20games_Lidbetter_Search%20games_2015.pdf#page=5) gives the deterministic worst-case cost for a fixed ordering and solves the randomized game with a hidden $k$-subset of $h$ boxes. The adversary assigns mass to each subset proportional to the product of its search costs.
- [Page 3060, Lemma 2.3, Eq. (2.1)](https://researchonline.lse.ac.uk/id/eprint/55103/1/__lse.ac.uk_storage_LIBRARY_Secondary_libfile_shared_repository_Content_Lidbetter%2C%20T_Search%20games_Lidbetter_Search%20games_2015.pdf#page=6) gives the expected cost against that distribution. If $e_j(c)$ is the elementary symmetric polynomial in the box costs, that value is $\sum_i c_i-e_{k+1}(c)/e_k(c)$.
- [Pages 3062–3063, Lemma 2.10 and Theorem 2.11](https://researchonline.lse.ac.uk/id/eprint/55103/1/__lse.ac.uk_storage_LIBRARY_Secondary_libfile_shared_repository_Content_Lidbetter%2C%20T_Search%20games_Lidbetter_Search%20games_2015.pdf#page=9) prove that adapting the order to previous responses does not improve the value. The same author rederives the ordering formula in [§6, pp. 14–15, Eq. (3)](https://arxiv.org/pdf/2502.10551#page=14).

At unit cost the value is exactly

$$
h-\frac{\binom{h}{k+1}}{\binom{h}{k}}=\frac{k(h+1)}{k+1}.
$$

For $k=h$ every cell is required. For the promise of **at least** $k$ marks, apply the same randomized order and stop at $k$. Additional marks only bring the stopping point forward. Equality follows by allowing exactly $k$ marks. The deterministic adaptive adversary leaves the marks until the last $k$ distinct probes.

Costs add across groups. For a lower bound draw the hidden subsets independently from Lidbetter’s distributions. Fix the other groups’ inputs and the algorithm’s random coins. The induced strategy in one group is an adaptive search with no information about its hidden set beyond its own observations. Sum the expected lower bounds and average over fixed inputs. Searching groups successively attains the sum. This also covers known positive, unequal per-cell prices **for search**. It does not determine the cheapest hindsight certificate with arbitrary prices, where later cells might be more economical. Nor does it price shared training prefixes or checkpoint reloads.

The reported values $4$ and $22/3$ are therefore applications of an existing game. They require no new minimax theorem.

## What the other precedents establish

| Source and location | Implication for this project |
|---|---|
| [Cicalese et al., Proposition 2, pp. 7–8](https://arxiv.org/pdf/1006.4136#page=7) | A symmetric Boolean function is fixed by a partial assignment exactly when its possible Hamming weights are in a single constant block. Positive verification of one threshold therefore requires $k$ marks. |
| [Grossman, Komargodski and Naor, Example 3.3](https://eccc.weizmann.ac.il/report/2019/113/download/) and [Liu and Mande, Theorem 3.4, p. 7](https://arxiv.org/pdf/2309.15026#page=7) | The OR example separates a one-bit certificate from a full deterministic search. The symmetric-function proof puts the decisive marks at the end. The latter theorem itself optimizes a two-sided ratio to certificate size. |
| [Gkenosis et al., §2, p. 4 and §7, Lemma 2, p. 10](https://arxiv.org/pdf/2111.08793#page=10) | With independent bits of probabilities $p_i$, one-sided positive verification of a threshold orders by increasing $c_i/p_i$. This expected-cost model uses a known prior. A uniform fixed-size set of marks is dependent. [Nielsen et al., Theorems 1–2](https://arxiv.org/pdf/2507.05877#page=2) address two-sided stochastic evaluation and the cost of fixing the order. |
| [Gupta and Manoj, Theorem 1.3, p. 2](https://arxiv.org/pdf/2204.01224#page=2) | Their queries evaluate an unknown function on selected inputs. Here the predicate is known and an individual input bit costs a query. Their query bound cannot be substituted. |
| [Marques-Silva et al., Proposition 1, p. 4](https://proceedings.mlr.press/v139/marques-silva21a/marques-silva21a.pdf#page=4) and [Ignatiev et al., Theorem 1, p. 2](https://alexeyignatiev.github.io/assets/pdf/inams-kr21-ea.pdf#page=2) | Monotone predicates can be certified at extremal completions. Inclusion-minimal sufficient sets hit every minimal change reversing the output. Minimum cardinality adds an optimization step. |
| [Megow and Schlöter, §1.1, MINSETIP, pp. 2–3](https://arxiv.org/pdf/2211.01097#page=3) and [Schlöter, Definition 1 and K-ILP, pp. 3–4](https://arxiv.org/pdf/2507.02657#page=4) | Optimistic competitor gaps become covering requirements. MINSETIP requires $\sum_{i\in S}(w_i-L_i)x_i\ge w^*-L_S$ for every alternative. K-ILP similarly requires $\sum_{i\in P}(U_i-p_i)x_i\ge U_P-p^*$ for every packing. Each selected coefficient acts independently there. |
| [Bampis et al., Observation 2.7, p. 8](https://arxiv.org/pdf/2107.00572#page=8) and [Diwan et al., STACS 2026, Definitions 5–7, Corollaries 9 and 28](https://drops.dagstuhl.de/storage/00lipics/lipics-vol364-stacs2026/html/LIPIcs.STACS.2026.32/LIPIcs.STACS.2026.32.html) | Fixed-realization verification, mandatory queries and vertex covers are established. For a fixed matroid basis the reduction uses pairwise circuit exchanges. The present thresholds can require larger witness sets. |
| [Ghasemi Nezhad, Nov. 2026 preprint, Theorems 1.1–1.2, Lemma 2.1](https://arxiv.org/pdf/2611.29623#page=3) | Certificate costs already sum over independent graph blocks in MST verification. The randomized guarantees are competitive ratios on restricted graphs. Our schedule competitors couple adjacent groups, so independence would need proof. |
| [Dürr et al., p. 2](https://arxiv.org/pdf/2404.17214#page=2) and [Qin, Dec. 2026 preprint, §2, p. 4, Lemma 1](https://arxiv.org/pdf/2612.24566#page=4) | A batch chosen before answers must work for every realization. A named certificate selected after observing the realized outcome has different quantifiers. |

## What remains schedule-specific

For fixed first hits the reference schedule has a fixed price $\rho=C_B/H_B$. Under the encoding miss = 1, the predicate $\min_A(C_A-\rho H_A)\ge0$ is monotone. The all-success completion on unspecified cells is its least input. A true set of observed misses certifies the predicate exactly when it intersects the set of actual misses erased by **each** falsifying completion. This is ordinary hitting-set duality, possibly with exponentially many constraints.

One distinction from direct additive covering is that a later miss contributes nothing while an earlier selected visit still detects the path. Its contribution can become positive once the earlier visit is also revealed to miss. Consequently a single fixed additive coefficient per cell per competing schedule need not represent its cost effect. This does not preclude an expanded covering formulation.

The narrow remaining claim is that, under the specified spacing, deficit and available-miss hypotheses, the lower bounds from individual deletions are attained simultaneously against *every* schedule, including joint deletions and inserted visits. I found no equivalent scheduling lemma in the sources above. The current proof barely uses the ratio. The lower bound preserves detections, and the upper bound already proves a total-work inequality while lost detections can only help the reference. Present the ratio as a consequence, avoid a general claim of new fractional optimization, and keep observed certificate sizes separate from any savings in real training.

## Addendum on resumable prefix costs

**The deterministic factor $w$ (denoted $d$ in [the prefix note](PREFIX.md)) and the proposed dual update have direct precedents.** The schedule-specific step is to generate a nonempty clause $R$ of at most $w$ unseen cells from current observations. Every valid certificate for the realized input must expose at least one member of $R$. Reaching a cell can reveal a success. Only the obligation to inspect is used for the cost comparison.

- [Erlebach et al., STACS 2008, §2.1, Lemma 2.1 and Theorem 2.2](https://arxiv.org/pdf/0802.2855#page=5) give the general witness-set argument for unit updates. A width bound controls competitiveness. Their witnesses apply to every compatible realization. Here it suffices to prove the obligation for instances admitting a positive certificate.
- [Iwata and Nagano, 2009, §4.4, DCP and Theorem 8](https://www.kurims.kyoto-u.ac.jp/preprint/file/RIMS1668.pdf#page=11) and [Du, Hou and Liu, Algorithm 2 and Theorem 2, pp. 196–198](https://combinatorialpress.com/article/jcmcc/volume%20120/approximation-algorithms-for-the-submodular-hitting-set-problem.pdf#page=6) give the submodular-cost covering dual. Take cells as vertices and clauses as hyperedges. Nested exposures cost $f(X)=\sum_i\max(\{C_i(j):(i,j)\in X\}\cup\{0\})$, a monotone submodular function by diminishing marginal increases. For nonnegative loads $z_{ij}=\sum_{R\ni(i,j)}y_R$, the inequalities $z(S)\le f(S)$ for all $S$ are equivalent to $\sum_{j\le t}z_{ij}\le C_i(t)$ for every row prefix. Necessity uses the prefix itself. Sufficiency bounds each row by its longest chosen prefix and sums. Raising $y_R$ therefore charges precisely the proposed suffixes. The published algorithms add a maximal tight set. Taking one tight prefix at a time also preserves tightness of the purchased union, with zero increments allowed on ties.
- [Koufogiannakis and Young, §2, Observation 1 and Algorithm 1, §3, Corollary 1](https://arxiv.org/pdf/0807.0644#page=10) already imply the online factor. Give each row a nondecreasing budget $b_i$, minimize $\sum_i b_i$, and impose the upward-closed constraint $\bigvee_{(i,j)\in R}[b_i\ge C_i(j)]$. At most $w$ variables occur. Expose the longest affordable prefix. Each realized clause sequence costs at most $w$ times its offline covering optimum, which in turn is at most the cost of the cheapest valid certificate. The online budgets and suffix dual can make different choices.

The deterministic lower bound with one hidden miss among $w$ rows reduces to the OR example above when the schedule construction realizes it at unit acquisition cost. Its value is in matching the bound **within that scheduling family**. The factor assumes resumptions pay only the incremental prefix price. It excludes restart overhead unless that overhead is captured by the same cumulative price function.
