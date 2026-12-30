# Priority audit of the validation schedule certificate

**Verdict.** The strongest candidate result is the reduction from all competing fixed schedules to disjoint requirements on first-hit groups under explicit spacing conditions. The printed interior result actually certifies minimum **total work**. In the decisive upper construction every disclosed miss precedes the mandatory horizon, so every dense success is recovered on the optimistic completion. The lower construction also preserves the solve count. A terminal extension below makes the denominator consequential.

## Closest overlaps

| Source and checked location | Consequence for the claim |
|---|---|
| [Viscolani, §§2–3](https://www.numdam.org/item/RO_1991__25_2_203_0.pdf#page=3), following the [classical inspection model](https://doi.org/10.1137/0111080) | Inspections already cost money, leave the process unchanged and trade off against detection delay. Under persistence and linear prices, subtracting the cost of reaching each first hit or horizon leaves exactly check cost plus delay. |
| [Finkelstein and Markovitch, §3](https://csaws.cs.technion.ac.il/~shaulm/papers/pdf/Finkelstein-Markovitch-aij2001.pdf#page=6), [Eqs. 3–4 and Lemma 1](https://csaws.cs.technion.ac.il/~shaulm/papers/pdf/Finkelstein-Markovitch-aij2001.pdf#page=8) | Their Boolean goal persists. They already compare a schedule with a single point removed. Specialize Eq. 3 to linear prices and retain the terminal failure term to obtain the local deletion gap. The paper even discusses classifier checks in §2.1. |
| [Nemhauser, Wolsey and Fisher, Eqs. 1.1–1.3 and Prop. 2.1(vi)](https://thibaut.horel.org/submodularity/papers/nemhauser1978.pdf#page=5) | On the persistent completion each positive-time hit contributes the maximum update saving over eligible checks. Subtract a modular check cost. Once restricted to support, the full-set deletion test follows from diminishing returns. |
| [Hohzaki and Iida, §2](https://www.jstage.jst.go.jp/article/jorsj/37/1/37_KJ00001202914/_pdf#page=2), [Alberti et al., Def. 7 and Thm. 2](https://userweb.fct.unl.pt/~lmp/publications/online-papers/runtime_verification.pdf#page=4), [Yang and Zhang, after Thm. 1](https://arxiv.org/pdf/2607.26887#page=6) | Targets can disappear under a lifetime law. Intermittent events with prescribed patterns admit covering schedules. The sensing preprint explicitly observes that a loss may cross back after first reaching a threshold. These are precedents for the hazard of skipping checks. |
| [Hansen and Zilberstein, Thm. 3](https://www.cs.cmu.edu/~eugene/refs/f-thesis/Hansen-zilberstein-01.pdf#page=10), [Echevarrieta et al., §4.4, Alg. 5 and Fig. 19](https://arxiv.org/html/2610.34501v1) | The former optimize when to observe and stop under Markov quality dynamics. The latter adjust policy validation frequency using estimated validation cost relative to training during nonmonotone reinforcement learning. Their target is best-policy tracking. |
| [Kossen et al., §§2–3](https://proceedings.mlr.press/v139/kossen21a/kossen21a.pdf#page=2), [AlgoPerf, timing rules](https://arxiv.org/pdf/2306.07179#page=30) | Active testing queries labels to estimate test risk. AlgoPerf excludes periodic evaluations from the clock. Here a query concerns an entire checkpoint’s threshold status on one path, and validation has a modeled price. |
| [Diwan et al., Defs. 5–7 and §4](https://drops.dagstuhl.de/storage/00lipics/lipics-vol364-stacs2026/html/LIPIcs.STACS.2026.32/LIPIcs.STACS.2026.32.html), [Megow and Schlöter, MINSETIP](https://arxiv.org/pdf/2211.01097#page=3), [Gupta and Manoj, §§3.1 and 5](https://arxiv.org/pdf/2204.01224#page=3) | Verifying a fixed optimum for all consistent inputs, covering additive deficits and using the least favorable Boolean input are established ideas. Here encode a miss as 1 and test whether B wins. The predicate is monotone. A later disclosed miss can matter only if earlier selected opportunities were blocked, so additive accounting needs a separate proof. |
| [Lidbetter, 2013](https://doi.org/10.1137/120893938), [Lidbetter and Lin, Table 1 and §2.1](https://arxiv.org/pdf/1710.05332#page=6) | Finding all marks is the single-look hidden-object game. Equal costs give uniform hiding and uniform search. The later paper’s Theorem 2 concerns a different game allowing repeated looks. The project’s search calculation applies the single-look result once the reduction is proved. |

The deterministic adversary and the independent uniform-subset lower bound in SEARCH.md are valid even when groups are interleaved. They require actual queried, named witnesses and a fixed input before randomization. Trusted promises alone would settle the yes/no question. Six retrospective cells do not measure validation speed, storage, replay cost or generalization.

## Proposed extension with terminal misses

Use the notation of the validation note. Prices are positive, checks are passive, schedules are static with both endpoints compulsory, and unspecified post-hit statuses are unrestricted. Let $R_B=W_B/S_B$ with $S_B>0$. Give a schedule with zero detections no finite ratio. Compare schedules by $W_A-R_B S_A$, which is zero for B.

For each positive deficit $d_t=vL_t-a(u_t-t)h_t$ use these rules.

- **Interior, $t+g<H$.** Set $k_t=\lceil d_t/(ag+v)\rceil$. Require the first $k_t$ consecutive grid successors to be in B and $d_t\le ag h_t$. For $k_t=1$ this drops the previous restriction on the second successor.
- **Terminal, $t=H-g$.** Set $k_t=\lceil d_t/R_B\rceil$. No spacing or deficit cap applies here.

Require at least $k_t$ true misses at $t+g$ among the $h_t$ first hits at $t$ in both cases. The minimum certificate size is still $\sum k_t$. The search bounds carry over with these new counts.

**Necessity.** Delete only $t$ from B. Other groups still detect their first hits. For interior $t$, fewer than $k_t$ disclosures in this group cannot block all of the first $k_t$ successors on any path in the optimistic completion. Each forced delay costs $ag+v$, so the deficit survives. At the terminal time the schedule must run to H anyway. Each disclosed miss in this group costs it exactly one detection and no extra work. Its residual is $-d_t+R_B x$ for $x$ terminal misses. This remains negative when $x<k_t$. Disjoint groups give the sum.

**Sufficiency.** Reveal the prescribed immediate misses. First price any A under persistence. For $n_A(t)$ the next selected time after an omitted $t$, the exact work difference is

$$
W_A^{\rm pers}-W_B=\sum_{t\in B\setminus A}\big[a h_t(n_A(t)-t)-v L_t\big]
+\sum_{q\in A\setminus B}vL_q .
$$

Every path pays for its initial check and one additional check for each selected time strictly before its first hit, or every selected time before H on failure. This proves the check terms. For an omitted nondeficit $t$, its summand is nonnegative unless $n_A(t)<u_t$. In that case pair it with the extra check $q=n_A(t)$ inside $(t,u_t)$. It contributes $vL_q=vL_t$, and these intervals are disjoint.

For each omitted interior deficit, skipping $t+g$ as well delays the full group at least one additional interval, enough by the cap. If A retains $t+g$, each chosen miss adds at least $ag+v$ relative to persistence, because there is another compulsory or selected check later. For an omitted terminal deficit, the loss of $k_t$ detections adds $R_B k_t$ to the residual. These charges concern disjoint paths. Thus the residual is nonnegative even on the completion most favorable to A. Any further misses can only increase it.

**Example where the ratio changes the answer.** Take $H=2$, $g=a=v=1$, two first hits at 1 and five at 2. B costs 31 for seven detections. Endpoints alone cost 28 for seven under persistence. The deficit is 3. Reveal one true miss at 2 among the two early hits. Endpoints now cost 28 for at most six detections, so $28/6>31/7$ despite less work. Exactly $\lceil 3/(31/7)\rceil=1$ witness suffices. This extension is a derivation for review, separate from the fitting-set results.

## Search scope

Targeted web searches and full-text arXiv searches covered inspection delay, costly monitoring, transient detection, event sampling, adaptive validation frequency, active testing, offline verification and hidden-object games. The table cites primary texts at the relevant arguments. The 1963 inspection and 2013 search articles are background references, with the specific models checked against the linked accessible papers. I found no exact combined spacing-and-disclosure theorem in the checked material. Terminology, paywalls, indexing and preprint revisions limit this finding. It cannot establish priority.
