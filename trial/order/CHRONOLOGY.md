# How many qualifying visits are missed before stopping?

[Exact formulas](chronology.py) · [Exhaustive primal and dual checks](test_chronology.py)

These are candidate results for independent review. The objective counts qualifying visits missed before detection, including all of them when a run fails. Elapsed time also depends on the gaps between visits, validation expense and training cost. No claim of originality or speed follows from solving this game.

## Model and proof strategy

There are $T$ scheduled times and $B$ independent cached uniform permutations of the validation images. The procedure draws a complete slot assignment $A$ independently of the permutations and the potential training trajectory. An adversary knows its probability law and chooses a fixed set $Q=\{t_1<\dots<t_q\}$ of qualifying times without seeing the realized assignment. At each time the same screen rejects a checkpoint meeting the target with probability at most $0<p<1$, attained at the target boundary. All survivors get full verification. Assume the trajectory and correctness vectors are unaffected by screening.

Let $d_j$ count distinct slots among $A(t_1),\ldots,A(t_j)$. The event of missing at least $j$ qualifying visits requires every one of those visits to fail screening. Each occupied slot contributes at most one factor of $p$, because rejections within a slot form an intersection. Independence across slots gives the bound $p^{d_j}$. Taking identical sets of exactly the target number of correct examples at every qualifying visit attains all these bounds simultaneously in the unrestricted binary model. Such a pattern need not occur in a particular network.

For nonnegative weights $w_j$, the sharp worst-case expected loss at given $Q$ is therefore

$$
\mathbb E_A\sum_{j=1}^q w_j p^{d_j}.
$$

Unit weights give the expected count by the tail-sum identity. The minimax value minimizes the largest such expectation across fixed $Q$. Each proof gives an assignment distribution that upper bounds every fixed subset, and a distribution on subsets that lower bounds every deterministic assignment. Averaging the latter also covers randomized assignments. A subset law is a lower-bound certificate, independent of the realized assignment.

## Result 1. Two slots and three qualifying times

For $B=2$, $q=3$ and unit weights, the minimax value for every $T\ge4$ is

$$
3p^2+p(1-p)\frac{7+5\rho}{4},
\qquad \rho=\frac{(T\bmod 2)-T}{T(T-1)}.
$$

A uniformly shuffled list with slot counts differing by at most one attains it. At $T=3$ the value is $p+2p^2$, attained by assigning different slots to the first two visits.

**Proof.** Encode slots by signs $x_i\in\{-1,1\}$. Write $r_{ij}=x_i x_j$. For a triple $i<j<k$, the indicators of a common slot on the first two and on all three are $(1+r_{ij})/2$ and $(1+r_{ij}+r_{ik}+r_{jk})/4$. Thus the loss equals

$$
3p^2+p(1-p)(7+3r_{ij}+r_{ik}+r_{jk})/4.
$$

Over all pairs, the mean product is $((\sum_i x_i)^2-T)/(T(T-1))\ge\rho$ by parity. A uniform balanced shuffle makes its expectation $\rho$ at every pair, proving the upper bound.

For $T\ge5$, draw five distinct times uniformly. Use the latest one as $k$ and choose a uniform pair among the other four as $i,j$. Within the five, each pair among the first four has expected coefficient $3/6=1/2$. A pair involving the latest time has expected coefficient $2/4=1/2$. All ten pairs therefore receive equal weight, despite the chronological asymmetry. After averaging over the five-set, the expected weighted sum is at least $5\rho$. This proves the lower bound.

At $T=4$, use time four and a uniform pair among the first three. At least one of those three pairs shares a slot. The expected loss is at least $p+2p^2+p(1-p)/3$, equal to the formula. At $T=3$ the first term is $p$ and each subsequent term is at least $p^2$.

## Result 2. Three qualifying times and at most twice as many times as slots

Suppose $q=3$, unit weights, $B<T\le2B$ and $p(T-3)\le1$. Set $n=T-1$ and $r=(n-B)/\binom n2$. The minimax value is

$$
p+p^2+p^3+p(1-p)\big((1+p)r+2p/n\big).
$$

Balance the first $n$ times with a uniform shuffle. Each slot appears once or twice. Assign time $T$ uniformly among slots used just once. The whole list has balanced counts but gives the final time a special role.

**Proof.** For a qualifying triple $i<j<k$ let $I_{ij}$ indicate equal slots, and $I_{ijk}$ indicate that all three share a slot. Subtract $p+p^2+p^3$ from the loss and divide by $p(1-p)$. The result is

$$
(1+p)I_{ij}+p(I_{ik}+I_{jk})+(1-2p)I_{ijk}.
$$

Under the proposed assignment no three share a slot. Each pair among the first $n$ collides with probability $r$. Each pair involving $T$ collides with probability $1/n$. Since $r\le1/n$, a triple containing $T$ maximizes the expected loss.

For the lower bound choose time $T$ and a uniform pair from the first $n$. Let $n_b$ be the counts among those first times and $a$ the count of the slot assigned to $T$. Multiply the expected normalized excess by $n(n-1)$ to obtain

$$
(1+p)\sum_b n_b(n_b-1)+2p(n-1)a+(1-2p)a(a-1).
$$

If $a\ge2$, another slot has count $b\le1$ because $n\le2B-1$. Moving one use from the distinguished slot to this other slot reduces the expression by

$$
2\big((2-p)(a-1)+p(n-1)-(1+p)b\big)\ge2(1+p(n-3))>0.
$$

If $a=0$, another slot has count $b\ge2$ because $n\ge B$. Moving one use into the distinguished slot reduces the expression by $2((1+p)(b-1)-p(n-1))\ge2(1-p(n-2))\ge0$. A minimum is thus attained at $a=1$. The remaining counts minimize their sum of squares when balanced. This matches the proposed assignment and proves the lower bound.

The improvement over uniformly shuffling **all** balanced counts is exactly

$$
\frac{2p(1-p)(2B-T)(1-p(T-3))}{T(T-1)(T-2)}.
$$

This follows by using collision probability $(T-B)/\binom T2$ for each pair in the full shuffle. The improvement is strict when $T<2B$ and $p(T-3)<1$. In particular the four-time, three-slot counterexample becomes an exact optimum. At $T=2B$ the ordinary balanced shuffle is itself optimal under the stated condition.

## Result 3. One fewer slot than times

For $B=T-1$ and arbitrary $3\le q\le T$, reserve the single repeated slot for time $T$ and choose its partner uniformly from the earlier times. This rule is optimal exactly when $(q-2)w_{q-1}\ge p(T-q)w_q$. [Proof and the next regime](ONE_REPEAT.md) · [Independent exact checks](test_one_repeat.py)

For three qualifying times with larger error probabilities, see [the remaining cases for $B<T\le 2B$](extra/THREE.md). These additional cases do not affect the experiment at 16 checkpoints with a 1% budget.

## Limits and reproduction

Run `python -B -m unittest -q test_chronology` and `python -B chronology.py` in this directory. Tests enumerate every allocation up to slot relabeling and every qualifying subset for small instances. They compare exact fractions on both sides of each certificate. The driver gives a few examples for $p=1/100$. With $T=16$ and $q=3$ the ordinary uniform balanced strategy is optimal for two or eight slots. It is strictly improvable for twelve or fifteen slots. The formulas do not classify all other regimes.

The results concern a fixed number of opportunities chosen before the slot assignment is realized. Changing the objective to elapsed time, allowing adaptive choice of qualifying times, or restricting correctness vectors to a given model can change the game. A screen with an upper bound instead of an exact attainable $p$ yields conservative guarantees.
