# What the earlier papers already establish

## Validation while both layers change

**The update and the rejection test each have direct precedents.** [Irie, Csordás and Schmidhuber, Corollary 1, equations (11)–(13)](https://proceedings.mlr.press/v162/irie22a/irie22a.pdf#page=3) write a trained linear layer as its initial map plus a sum of input–error outer products. Take the initial map at the tile’s last visit, transpose to row notation and stack the intervening examples. This gives exactly

$$P W_t=P W_s+(P X^\top)G.$$

Even the use of this identity to maintain a cached product has a precedent. [Nikolic, ElSeidy and Koch, LINVIEW, §§4.1–4.3 and Example 4.5](https://www.cs.ox.ac.uk/files/9131/sigmod2014-linview.pdf#page=4) propagate factored low-rank changes through matrix products. Set their $\Delta A=0$, $A=P$ and $\Delta B=X^\top G$. [Sun et al., §2.5, equations (7)–(8) and Appendix A](https://arxiv.org/pdf/2407.04620#page=9) already use a masked Gram matrix to compute intermediate outputs within a training minibatch and extend the approach to nonlinear networks.

[Hutter et al., §4.1.1, Procedure 4](https://www.cs.ubc.ca/labs/algorithms/Projects/ParamILS/papers/09-JAIR-ParamILS.pdf#page=12) preserve a search trajectory by dividing accumulated nonnegative costs by the **full** number of runs and abandoning a candidate once this lower bound exceeds a cutoff. With unit costs for errors and zero for correct predictions, cutoff $(N-K)/N$ gives precisely the rejection rule after $N-K+1$ errors. [Capel, p. 4, “A trivial early bail test”](https://bmva-archive.org.uk/bmvc/2005/papers/224/paper.pdf#page=4) uses the same deterministic test for model scoring, separately from his statistical proposal.

Timing training to a target validation accuracy is established in [DAWNBench, §3.1](https://cs.stanford.edu/~deepakn/assets/papers/dawnbench-sigops19.pdf#page=3). [Zhuang and Zuccon, pp. 1–2](https://arxiv.org/pdf/2202.12510#page=2) accelerate checkpoint validation with asynchronous execution and corpus subsets, assessing agreement with whole-corpus results.

**Defensible claim.** Test whether refreshing only visited tiles, reusing cross-products over a known input window and rejecting on actual errors jointly reduce elapsed time against the fastest exact control. Specify the quantized learner, hardware, cadence, earliest passing checkpoint and exact passing count. Equality of cached and dense scores depends on the arithmetic bounds and common training trajectory. The schedule alone implies no speedup.

## Bidding with one common charge

[Chrobak et al., Theorems 1–2](https://www.cs.ucr.edu/~neal/Chrobak08Online.pdf#page=3) already allow a known bid universe. Their classic bounds of $4$ and $e$ apply across universes under the sum-of-bids objective. [Epstein and Levin, p. 2](https://math.haifa.ac.il/lea/bounded_bidding.pdf#page=2) charge the largest $k$ bids. [Angelopoulos and Jin, p. 6](https://ijcai.org/proceedings/2019/0763.pdf#page=6) cap total spending. [Angelopoulos and Simon, equations (2)–(3)](https://proceedings.neurips.cc/paper_files/paper/2025/file/618f396e2df006be25412505a793879a-Paper-Conference.pdf#page=4) optimize a ratio of expectations for a supplied prediction law subject to worst-case robustness. Here the requirement at **each** threshold is $\mathbb E\sum b_i\le\lambda T+(\lambda-1)h$. Translating every bid by $h$ would charge $rh$ on a path of $r$ bids.

**The lower-bound method has a close algebraic precedent.** In [Chrobak et al., Lemma 1, equations (2)–(3)](https://www.cs.ucr.edu/~neal/Chrobak08Online.pdf#page=9), take grid points $T_i=i/n$, prior masses $p_i$, $\pi(i)=T_i p_i$ and $\mu(i)=V(T_{i-1})-V(T_i)$. Multiplying (2) by the integer bid index $b$ yields exactly

$$T_b\Pr(T>T_{t-1})\ge V(T_{t-1})-V(T_b).$$

The unshifted dual objective is $[V(0)-V(1)]/\mathbb E T$. Charging both sides once gives the lower bound $[h+V(0)-V(1)]/[h+\mathbb E T]$. Thus a claim to the potential inequality itself would be too broad.

**Defensible claim.** For $h\ge1$ and $0<T\le1$, give the explicit random list of at most three bids, matching threshold law and exact ratio, alongside the two-bid deterministic optimum. The original calendar transfers only a lower bound of approximately $1.3363088553$ at $h=1$ to the snapshot model. The [subsequent chain of deadlines](SHARED.md#3-chaining-snapshot-deadlines) yields a stronger bound. That construction also needs independent review.

## Chained deadlines

Two service models have superficially similar costs. [Dinitz, Fineman and Umboh, Introduction](https://doi.org/10.4230/LIPIcs.ICALP.2026.77) study requests with unknown true deadlines and predictions. An order incurs a common charge and costs per type. The algorithm can choose the items served. A snapshot instead buys *all* changed columns since the last one. The input calendar is known. A deadline here is the first time at which the last observed table no longer rules out a pass. It depends on the observation history, and a purchase can change it. [Bhore, Pawłowski and Umboh](https://arxiv.org/abs/2604.13428) study acknowledgment and waiting costs. In the snapshot model an uncertified skip is infeasible regardless of delay cost. Neither service result alone supplies a lower bound here. A valid reduction would have to preserve both the calendar and the information available at every purchase.

## Shared miss quotas

[Lidbetter’s 2013 abstract](https://epubs.siam.org/doi/10.1137/120893938) already gives the product-weighted first block, randomized remainder and worst-case product prior. With singleton groups and $k_i=0$, the exact layer of the proposed game is precisely his unrestricted search for $m-q$ targets. [Lidbetter and Lin, Example 6](https://arxiv.org/pdf/1710.05332#page=12) also restrict a product prior to selected placements in a game allowing repeated searches. [Ghuge, Moondra and Singh, pp. 3–4](https://arxiv.org/pdf/2604.02611#page=3) formulate the same physical stopping requirement for a uniform threshold under a specified joint law, minimizing expected probe count. Here group constraints restrict the adversary, and the guarantee ranges over every placement at heterogeneous prices. The proposed extensions are the compensating last-group distribution, the two-level solution and the reduction of the best deletion bound to groups. The literature search did not separately establish priority for the later two-level proof.

## Search limits

Targeted web and arXiv full-text searches covered dual SGD, incremental matrix maintenance, checkpoint reuse, validation subsets, adaptive capping, consensus scoring, bounded and additive bidding, contract scheduling, restricted hiding and correlated certification. I checked the linked primary passages, using the publisher abstract for Lidbetter (2013). I found no exact match for the combined validation schedule or the shifted bidding solution in those passages. This check cannot establish priority across other terminology, unindexed work or inaccessible texts.
