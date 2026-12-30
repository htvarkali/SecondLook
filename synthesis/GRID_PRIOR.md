# Prior work on skipping unseen checkpoints

**The singleton rule has a direct precedent.** Xie, Zhou, Liang, Favaro and Sesia test whether a new label was previously unseen. Their randomized conformal Good–Turing test already appears in [the October 2025 preprint, equation (9) and Proposition 1](https://arxiv.org/pdf/2510.13037v1#page=7). For $N=m+1$ starts, $s$ calibration singleton labels and independent uniform $U$, the $k=0$ test uses $\lceil U(s+1)\rceil/N$. Its rejection probability is $\min(1,\lfloor N\alpha\rfloor/(s+1))$. [Version 2, equations (6)–(7) and Theorems 2–3](https://arxiv.org/pdf/2510.13037v2#page=6) establishes optimality among frequency-profile rules at grid levels. Their single unseen-label decision can use one shared coin. Independent checkpoint coins reproduce the marginals but change the joint schedule.

**Continuous randomization is standard.** Give each finite hit its augmented label count as conformity score and give no-hit a score above every finite count. Adding an unseen checkpoint makes it one of $s+1$ tied minima, counting only finite singletons. [Vovk et al., equation (2)](https://arxiv.org/pdf/1603.04416#page=3) gives smoothed $p=U(s+1)/N$. Restore all seen labels and no-hit after thresholding. This restoration matters because ordinary smoothed conformal prediction can exclude a repeated label. Given augmented counts $h$ with $S$ finite singleton labels, the resulting miss probability is $\min(\alpha,S/N)$ by exchangeability.

**Check the denominator.** For skip probabilities $p_j$ based on calibration counts, uniform validity over finite exchangeable laws requires and suffices that

$$
\sum_{j\text{ finite},\,h_j>0} h_j p_j(h-e_j)\le \alpha N
$$

for every histogram. This groups identical test labels in [Tibshirani, Barber and Ramdas, equation (21)](https://arxiv.org/pdf/2608.27310v2#page=6). The guarantee averages over all starts. With one hit in the bag and $N\alpha\ge1$, every actual hit can be missed. For coverage conditional on a hit, replace $N$ on the right by $N-h_\infty$. The singleton rule then uses the number of calibration hits plus one. Neither guarantee protects each fixed path.

**Cost optimization also has precedents.** For additive planned savings with prices $c_j$ and calibration histogram law $w$, each decision enters exactly one constraint. Fractional knapsack orders eligible exclusions by $c_j w(h-e_j)/h_j$. For a positive exchangeable prior predictive law this ranks by cost divided by predictive probability. Compare [Hoff, preprint Theorem 6, matching coverage](https://arxiv.org/pdf/2105.14045#page=24) and [Tibshirani et al., Theorem 7 and following remark](https://arxiv.org/pdf/2608.27310v2#page=12). The stronger research question concerns realized time per verified hit. Early stopping and continuation after a miss can make costs depend on joint skip decisions that additive rankings ignore.

For example, suppose checks reveal exact pass or fail, and the first passing checkpoint $i$ is the only pass. A later check $j$ costs money only if $i$ is skipped and $j$ is retained. That event has probability at least $\max(0,p_i-p_j)$. Skipping each checkpoint $k$ when $U\le p_k$ with the same uniform draw attains every such lower bound simultaneously. This argument makes no priority claim and allows no later recovery.
