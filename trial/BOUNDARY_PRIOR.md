# What is established about the validation boundary?

**The statistical guarantee has a close precedent. The count update follows from an established identity plus a short decomposition.** The sources below leave open whether someone has published precisely the same implementation.

## Sequential rule

[Kato and Nakagawa, Appendix B.2, Eq. (18)](https://arxiv.org/pdf/2604.06116#page=19) use one-sided stopping on a uniformly sampled finite population, with full inspection otherwise. Count correct predictions as their marked items and set their smallest protected count to $k$. The [coupling in Appendix C.1](https://arxiv.org/pdf/2604.06116#page=21) then gives the same worst case at $k$. Their [Algorithm 1, Eqs. (11)–(15) and Proposition 4.1](https://arxiv.org/pdf/2604.06116#page=7) propagate surviving probability one draw at a time and choose feasible boundaries using disjoint first stops.

The screen uses a cumulative allowance $\alpha j/m$ at look $j$ in place of their constant cap. This is an instance of [Lan and DeMets’ spending-function principle](https://doi.org/10.1093/biomet/70.3.659). At exactly $k$ hits every complete string has mass $1/\binom nk$. Multiplying through and rounding the cap down gives the exact integer test, including unused allowance. Counting first entries of fixed-weight binary paths also appears in [Wagner’s PVAL2, Fig. 5 and accompanying derivation](https://peerj.com/preprints/1962v3.pdf#page=8) for a different rejection region.

## Derivation of the count update

For a segment from $i$ to $j$ let $N=t_j-t_i$, $r=h-c_i$ and $\phi(S)$ indicate survival at the intervening looks when precisely the positions in $S$ are hits. Survival is an increasing Boolean event. Write $A(h)=A_{ij}(h)$. For $0\le r<N$, [Marichal, Corollary 10, Eq. (14)](https://arxiv.org/pdf/1211.4999#page=9) gives the following identity for a nonconstant event by taking all components, uniform component order and signature index $N-r$, then multiplying by $N\binom{N-1}{r}$.

$$
(r+1)A(h+1)-(N-r)A(h)
=\sum_{|S|=r}\sum_{u\notin S}\big[\phi(S\cup\{u\})-\phi(S)\big].
$$

Directly, every larger set appears $r+1$ times and every smaller set $N-r$ times. This argument also covers constant events. The right side counts single flips that change failure to survival.

For the prefix constraints, partition those flips by the last look $\ell$ violated before adding $u$. The corrected prefix has count $c_\ell+1$ and the added hit can be any of its $c_\ell+1-c_i$ new hits. The uncorrected suffix starts at $c_\ell$ and survives subsequent looks. Thus each part contributes exactly

$$
(c_\ell+1-c_i)A_{i\ell}(c_\ell+1)A_{\ell j}(h),
$$

which yields the implemented recurrence. The potentially useful computational detail is caching these prefix factors and scanning only the successive cutoff heights. The cited results do not prove this implementation is fastest. Compare exact cutoffs, integer bit costs, elapsed setup and memory against per-draw propagation and grouped binomial convolution before making a performance claim.
