# What if the competitor gets exactly the same rankings?

This post hoc benchmark uses the same four earlier models, panel labels, ranking and tie order as the [frozen ranked rule](development/freeze.json). The competitor scores prefixes of the entire list from most to least likely error. It can randomize its decisions and jump to any longer prefix of this fixed list. After the first visit it may read **for free**, even after every item. Require rejection probability at most $\alpha$ for every fixed passing pattern, holding the ranking fixed. The ranking can include predictions and labels, but it does not itself rule out any correctness pattern of the evaluated model.

## Exact optimum

Let $E=N-T$, $g(n)=1-n/N$, and $\tau$ be the position of the $(E+1)$st error in this order, with $\tau=N+1$ on passes. For every failing pattern the maximum gross reward with free additional reads is

$$
\alpha g(1)+(1-\alpha)g(\tau).
$$

**Upper bound.** Copy the failing pattern through position $\tau-1$ and fill the remaining positions with correct predictions. This is a passing pattern that shares every observation available before the decisive error. Couple any randomized controller across the two paths with the same coins. Thus the probability of rejecting the failure before $\tau$ is at most $\alpha$, regardless of the number or placement of reads. Such rejections earn at most $g(1)$. Other rejections earn at most $g(\tau)$. This gives the stated expression, including $\tau=N$. A passing pattern earns zero.

**Attainment.** At the first item reject a certified failure, and otherwise reject with probability $\alpha$. If still undecided, inspect each subsequent item until the error allowance is exceeded or the panel ends. On every passing pattern only the coin can reject. This rule attains the bound simultaneously on every failure. It also shows why the same comparison at zero risk uses $g(\tau)$ alone.

At a single fixed length $n$, the exact conditional optimum is $g(n)$ for $\tau\le n$ and $\alpha g(n)$ for $\tau>n$ on failures, with zero earnings on passes. Maximize the population average over all lengths to get the best single price in this order. A controller paying for each visit has critical price at most the free optimum, since mean visits are at least one.

## Recorded distributions

The [exact calculation](fixed_order.py) evaluates the full-arm checkpoints through the first scheduled hit, keeping passing checkpoints in the denominator. It uses the same correctness records and groups as the [uniform comparison](PRICES.md). The single-length competitor may choose its best length in hindsight. The ranked statistical rule uses its development-selected group and prefix length, then draws uniformly from the complement.

| Task | Best fixed-order single | Free extra reads, zero risk | Free extra reads, 1% risk | Ranked statistical single |
|---|---:|---:|---:|---:|
| MNIST | 0.09106 | 0.15990 | 0.16414 | 0.20205 |
| Fashion-MNIST | 0.18540 | 0.33514 | 0.34043 | 0.35989 |

The [rational outputs](fixed_order.json) include every decisive position, with 12,289 denoting a pass. The ranked single price is at least 23.0% and 5.7% higher than the respective free-read ceilings. This improves on a deterministic use of the identical ordered list. Randomizing the remaining examples allows statistical inference about the unseen suffix before the decisive error is found.

The result does not dominate all procedures with access to historical scores. In particular, randomized stratification, different tie orders, predicted group-specific variances and adaptive choices of the next item can change the comparison. Assigning a cap conditional on the realized random complement would also change the ranked experiment. The risk for that method is over its random permutation for each fixed passing pattern. The ranking cost is common in this comparison and excluded from both prices. The comparison estimates no elapsed-time effect.
