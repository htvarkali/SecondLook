# What can yesterday’s correct predictions buy?

Let a full check of N examples pass if at least T are correct. For a given checkpoint freeze its correctness vector before sampling. An early rejection means continue training. Only a full count may stop training with a hit. The past supplies a set A of a < T IDs, usually the previously **observed** correct predictions. Stale positives simply become wrong on reevaluation. Assume 0 < 2T ≤ L < N.

### Revisit, then sample

Except at the first check, take all A and pad with uniformly selected other IDs to form a census of T examples. Sample another l = L − T uniformly without replacement from the remaining M = N − T. Score all L together. Let c and x be the correct totals in the two parts. With F(x; M,d,l) the lower tail for a sample of l from M items containing d successes, reject when

$$F(x; M,T-c,l) \leq 0.01.$$

Otherwise evaluate the rest and add up all the bits. Conditional on the census, a passing checkpoint leaves at least T − c successes outside it. A monotone coupling adds successes to a fixed uniform sample. The rejection probability therefore peaks at T − c and is at most 1% by the discrete CDF inequality. When c = T the tail is one. The first check uses a uniform L-sample of the entire panel with the same rule. [Integer cutoffs](census.py) count placements exactly, with an independent direct sum in [replay](replay_plain.py). Padding permits one small lookup table across all histories.

No earlier failing checkpoint can stop the run. Conditional on a latent training path with a first full hit, the algorithm reaches that checkpoint, and averaging the conditional guarantee over earlier decisions controls the probability of missing it. No guarantee is given for simultaneous correctness, after a miss, for an adaptive optimizer driven by screens or for unseen validation panels. Fresh orders must be independent of potential predictions given past information. Predictions must be invariant to grouping and order. Separate deterministic pseudo-random streams and observed overlap audits approximate and check aspects of these conditions. They cannot prove them.

### Sharp criterion for rejection under every ordering

Let the current checkpoint fail by g ≥ 1 successes and let j of its T − g current successes be **outside A**. The following condition is necessary and sufficient for rejection for every feasible padding and sample at that checkpoint.

$$F(j; N-T,g+j,L-T) \leq 0.01.$$

**Proof.** After padding suppose r ≤ j successes remain. The census has T − g − r, leaving a null of g + r. At most r successes can be observed outside it. The largest possible tail is bounded by F(r; M,g+r,l), nondecreasing in r. To see this, add a single success to the population and keep the sample indices fixed. A count at most r becomes at most r+1. The bound at j is attainable. There are at least T − a wrong IDs outside A, so padding can avoid all remaining successes. The sample can contain all j because l ≥ T. Both events have positive probability. This proves both directions.

**Why a separation is possible.** Fix the gap g and innovation count j. In the least favorable placement the rejection tail is the chance that at least g of g+j null successes are unobserved. By a union bound it is at most

$$\binom{g+j}{g}\left(\frac{N-L}{N-T}\right)^g.$$

Thus when T/N → p and L/N → q with 0 < 2p ≤ q < 1, a sufficiently large *constant* g suffices for every fixed j. This regime requires a ≥ T − g − j. It can be very rare in real training. With j = 0, N = 6,000 and L = 3,584, g = 6 suffices at T = 486 and T = 117. The larger ratio is 2,416/5,514, whose sixth power is below 0.01.

Compare any randomized level-α rule using only the count in one uniform L-sample of the whole panel. Its power at T − g is at most

$$\alpha + g\max_y \Pr(Y=y),\qquad Y\sim\mathrm{Hypergeom}(N,T,L).$$

Indeed, the likelihood ratio of the T − g law to the T law decreases with the observed count. Comparing successive masses gives a ratio of ratios (T−g−y)/(T−y) times (N−T−L+y+1)/(N−T+g−L+y+1) on their common interior. The support also shifts left. Thus the total variation distance is the largest difference of lower tails. Under a shared sample, flipping g positives to negatives gives a new count Z with Y − g ≤ Z ≤ Y. Each tail difference is bounded by the probability of an interval of g consecutive Y-values. This yields the display even for nonmonotone randomized count tests. Stirling’s formula at the hypergeometric mode gives a largest mass asymptotic to 1 divided by the square root of 2πNp(1−p)q(1−q). For fixed g the advantage over α vanishes. The comparison concerns rules without history or identities. It implies neither uniform dominance nor a bound on sequential adaptive competitors.

### Falsifiable mechanism

Given a particular observed A, let u of its IDs still be correct and K be the full current count. The random padding contributes Y with hypergeometric parameters (N−a, K−u, T−a). For each c = u + Y the conditional rejection probability equals F(h(c); M,K−c,l), where h(c) is the integer cutoff for T−c. [power.py](power.py) averages this expression and compares it to the uniform test at the same L. The first checkpoint is excluded. Use only histories where the full arm supplies the current vector. Count unavailable steps. Hold each earlier history fixed. These are one-step probabilities evaluated numerically, with integer checks of the all-order criterion. If retained positives are scarce the implied gain may be negligible. Even a large probability shift must cover reordering, extra reads and training time.

### Scope relative to prior work

* [Kato and Nakagawa, Appendix B](https://arxiv.org/pdf/2604.06116#page=19) already combine complete inspection of selected items and random inspection of the remainder. Their one-sided procedure also allows full inspection. [Sequential stratified inference](https://arxiv.org/abs/2409.06680) covers a broader class of sampling problems.
* [STAVAT](https://proceedings.mlr.press/v335/vossler26a.html) addresses threshold certification for benchmark scores. [BranchCert](https://arxiv.org/abs/2611.41181) reuses evidence across editing rounds. [Learn then Test](https://arxiv.org/pdf/2110.01052#page=5) explains fixed-sequence error control.
* [Contiguous Parameters](https://github.com/PhilJd/contiguous_pytorch_params) already reduces optimizer overhead by flattening tensors. PyTorch also has a [native MPS fused AdamW kernel](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/mps/operations/FusedAdamWKernelImpl.mm). Our experiment requires output parity with the previously timed optimizer.

The proposed contribution is the sharp, testable history condition and the separation of optimization and screening effects on this workload. We make no priority claim for the building blocks or the lemma.
