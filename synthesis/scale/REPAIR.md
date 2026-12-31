# Searching for a changing set of errors

Let a panel of $N$ items contain a known set of $K$ old errors, with $1\le K\le N$. In a new, failing checkpoint there are at least $K$ errors. At most $d$ of the old items are now correct, with $0\le d\le\min(K,N-K)$. An adversary fixes the placement before the searcher uses private randomness. A certificate requires physical observation of $K$ distinct current errors. Every inspected item reveals one bit. No information from other checkpoints is assumed beyond the old set and the bound. This section solves the individual inspection problem with additive prices.

## Exact repair value for arbitrary turnover

Write $M=N-K$. Consider the separate repair experiment above. Charge one unit per distinct item, require $K$ observed current errors, and allow arbitrary interleaving. Repeated probes are unnecessary because observations are deterministic. After shuffling each group, a single randomized decision before the last old probe suffices for every $0\le d\le\min(K,M)$. Write

$$
w_a=\binom{K}{a}\binom{M}{a},\qquad
c_a=\frac{a(M+1)}{a+1},\qquad
\bar c_d=\frac{\sum_{a=0}^d w_a c_a}{\sum_{a=0}^d w_a}.
$$

**Theorem.** The minimax expected number of inspected items in the repair experiment is

$$
V_d=K+\bar c_d.
$$

**Lower bound.** Put equal probability on each placement of exactly $K$ errors with at most $d$ outside. There are $w_a$ placements with $a$ outside. Under this distribution, inspecting old items first maximizes the probability of completing the certificate by every fixed probe budget.

To see this, condition on any observed history and fix private coins. The remaining error set is uniform over all subsets of a fixed size with an upper bound on the number outside. The bound subtracts the outside errors already seen. Induct on the remaining budget. With zero probes or no errors left the claim holds immediately. For either possible first probe group, the induction hypothesis permits an old-first continuation on both outcomes. This continuation can use the same order of the remaining items regardless of the observed bit. Extend it past completion just for counting. Hence the best completion probability for that first choice is the fraction of admissible error sets contained in a fixed prefix. Replacing an outside item of this prefix by an uninspected old item cannot decrease that count. Sets containing the removed location are mapped injectively to sets containing its replacement, which respects the upper bound. The most old items possible in the prefix are therefore optimal. This proves the induction, including policies that change order after every observation.

Summing the tail probabilities over budgets gives the minimum mean inspection count under this distribution. An old-first policy reads all $K$ old items and reaches the last of $a$ uniform outside errors in mean $c_a$ further probes. Thus every rule has worst-case cost at least $K+\bar c_d$.

**Matching policy.** For $d=0$ inspect the old set. Otherwise let $p_0=p_{d+1}=0$ and set

$$
p_j=\frac{K}{j w_j}\sum_{a=j}^d w_a(c_a-\bar c_d),
\qquad 1\le j\le d .
$$

Shuffle both groups independently and uniformly. After inspecting $K-1$ old items, let $j$ be one plus the number of old corrections observed. With probability $p_j$ search the outside group before taking the last old item. Otherwise inspect the last old item first. In either case stop at the instant $K$ current errors have been observed. If the outside group is exhausted first, take the remaining old item if needed.

For exactly $a$ old corrections and $a$ outside errors, the last old item is a correction with probability $a/K$. On that event searching outside first saves one old probe. If the last old item is an error, searching outside first forces a full outside scan, adding $M-c_a$ probes in expectation. Thus the expected charge is

$$
K+c_a-\frac{a}{K}p_a+\frac{K-a}{K}\frac{M-a}{a+1}p_{a+1}.
$$

This equals $K+\bar c_d$ for each $a$. Multiply by $w_a$ and use $(a+1)^2w_{a+1}=(K-a)(M-a)w_a$ for $a<d$ to telescope the defining tails. At $a=d$ the last term vanishes. Extra outside errors can only hasten completion for a fixed shuffle and coin because the decision depends solely on the initial old observations.

**Feasibility of the probabilities.** The $c_a$ increase, so the weighted upper tail defining $p_j$ is nonnegative. Since the full centered sum is zero, the same expression equals

$$
p_j=\frac{K}{j w_j}\sum_{a=0}^{j-1}w_a(\bar c_d-c_a).
$$

For fixed $j$ this increases with $d$. At $D=\min(K,M)$ all placements of exactly $K$ errors are allowed. The old-first expected cost there is the expected last position of $K$ uniformly placed errors among $N$ items, giving $\bar c_D=KM/(K+1)$. Substitution in the charge equation gives the constant solution $p_j=K/(K+1)$ for $1\le j\le D$. The equation determines the probabilities uniquely by backward substitution from $p_{D+1}=0$ since the coefficient of $p_a$ is nonzero for $a\ge1$. Therefore $0\le p_j\le K/(K+1)<1$ throughout. This proves the theorem. $\square$

With one possible correction, $w_0=1$ and $w_1=KM$, giving

$$
V_1=K+\frac{M+1}{2}\frac{KM}{KM+1}.
$$

The [independent finite checks](test_repair.py) include adaptive search trees. The initial scan is empty if $K=1$, and $V_1=3/2$ for $K=M=1$. At $d=\min(K,M)$ with exactly $K$ errors, this recovers the unrestricted equal-cost search game of [Lidbetter](https://epubs.siam.org/doi/10.1137/120893938). The intermediate cases constrain how many targets can lie outside a designated set. These results concern a promised failure, unit probe costs, a known turnover cap and fresh randomization. They do not optimize the measured batch tariffs or establish that the stable order used in training has this minimax guarantee.

## When changing the inspection order helps

Let $F_d$ be the minimax value with the same promises and unit prices, but the searcher samples a complete order **before** the current probes. It still stops as soon as it observes $K$ errors. The current placement is chosen without seeing the private randomization. A fixed order here may use all old identities. It differs from a fixed partition, which only fixes the batch lengths.

**Strict separation.** Put $D=\min(K,M)$ and $Z=\sum_{a=0}^d w_a$. At both endpoints $d=0,D$ we have $F_d=V_d$. For every $0<d<D$,

$$
F_d-V_d \ge \frac{\bar c_d-d}{Z-1} > 0.
$$

Thus even though the old-first rule minimizes the mean under a least favorable distribution, committing to an order cannot achieve the minimax value at an intermediate turnover cap.

**Proof.** For zero turnover query the old set. Without a restriction, use a uniform random permutation. Its mean on exactly $K$ errors is $K(N+1)/(K+1)$ regardless of their locations, and additional errors can only help. This agrees with the unrestricted result of [Lidbetter](https://epubs.siam.org/doi/10.1137/120893938).

Fix an order. Write $T_0$ for the position of the last old item, the cost on the placement consisting of all old items. For a budget $t$, the number of placements of exactly $K$ errors completed by that budget counts admissible subsets of the prefix. By the exchange argument above, old-first maximizes the count. Whenever $K+d\le t<T_0$ the deficit is at least one. Indeed, keep exchanging outside items for missing old items. In the final exchange the common prefix set contains $K-1$ old and $t-K$ outside items. Choose $K-d-1$ of those old and $d$ of those outside. Adding the new old item makes an admissible subset, whereas adding the removed outside item violates the cap. This subset is outside the image of the exchange injection.

Summing deficits over budgets, the total cost across the $Z$ placements is at least $ZV_d+\max(0,T_0-K-d)$. Remove the all-old placement. The remaining total is at least $ZV_d-K-d$. This holds for each order, hence also for any mixture. Averaging over those $Z-1$ placements gives the stated bound.

For positivity, fix $d$. Increasing $K$ or $M$ increases each ratio $w_{a+1}/w_a$ for $a<d$. The normalized weights therefore shift toward larger $a$ because the new masses divided by the old ones increase and cross one at most once. The $c_a$ increase in $a$ and do not decrease in $M$. Thus $\bar c_d$ is smallest at $K=M=d+1$. Of $C=\binom{2d+2}{d+1}$ unrestricted placements there, only the all-outside placement is excluded. Using the unrestricted mean and subtracting that placement's outside cost $d+1$ gives

$$
\bar c_d-d=\frac{C/(d+2)-1}{C-1}>0
$$

at this minimum since $C\ge 2d+2>d+2$. $\square$

**Exact fixed-order value for small turnover.** If $0<d<D$ and $K\ge d(d+1)$, then

$$
F_d=K+c_d-\frac{d}{(K-d+1)\binom{M}{d}}.
$$

Independently shuffle each group. Start with $K-d$ old and $d$ outside items, then the remaining old items, then the remaining outside items.

**Proof.** Consider uniform placements with exactly $K-d$ old errors and $d$ outside errors. For a prefix of length $t$ containing $x$ old items the number of completed placements is

$$
\binom{x}{K-d}\binom{t-x}{d}.
$$

For $t\ge K$ the proposed order has the largest feasible $x$ with positive count, namely $\min(K,t-d)$. Decreasing $x$ by one multiplies the count by

$$
\frac{x-K+d}{x}\frac{t-x+1}{t-x+1-d}
\ \le\ \frac{d(d+1)}{K}\ \le\ 1.
$$

Thus the order maximizes the completion count at every budget. The group shuffles make its mean equal on all placements in this class. Compared with old-first, coverage changes only for $t=K+j$ with $0\le j<d$. The total gain in covered placements across those budgets is

$$
\sum_{j=0}^{d-1}\binom{K-d+j}{K-d}=\binom{K}{K-d+1}.
$$

Dividing by $w_d$ and subtracting from the old-first mean $K+c_d$ gives the claimed value as a lower bound for every fixed-order mixture.

Now suppose $a<d$ old items are corrected. It suffices to consider exactly $a$ outside errors, since extras can only help. With $J_a$ the last outside error position in the outside shuffle and $J_0=0$, the cost is at most $K+\max(d,J_a)$. Coupling random subsets by inclusion, this is largest in expectation at $a=d-1$. Then $J_{d-1}\ge d-1$, with equality occurring with probability $1/\binom{M}{d-1}$. The excess over $K$ is therefore at most $c_{d-1}+1/\binom{M}{d-1}$. Since $M\ge d+1$,

$$
c_d-c_{d-1}-\frac{1}{\binom{M}{d-1}}
\ \ge\ \frac{d+2-2}{d(d+1)}
\ =\ \frac{1}{d+1}
\ \ge\ \frac{d}{(K-d+1)\binom{M}{d}}.
$$

This proves the matching upper bound. $\square$

For $d=1$ and $K,M\ge2$, the exact gain is $(M+1)/(2(KM+1))-1/(KM)$ items. For $K=M=2$, the values are $V_1=16/5$ and $F_1=13/4$. The gain can be much smaller than one item and gives no guarantee about the elapsed time of Move. [Angelopoulos, Lidbetter and Panagiotou](https://arxiv.org/abs/2401.01149) study potentially incorrect predictions of a single target's location. [Lidbetter and Lin](https://arxiv.org/abs/1710.05332) also consider multiple objects in one location. The [exact checks](test_adaptivity.py) enumerate fixed orderings of the two groups on small inputs. The distinction here is a hard cap on exchanges from a known set of $K$ distinct targets.

## Exact repair at two probe prices

Let the old group have size $K\ge1$ and the outside group have size $M=N-K$. The next checkpoint is promised to fail. It has at least $K$ errors and at most $d$ corrections among the old witnesses, with $0\le d\le\min(K,M)$. A rule must actually observe $K$ distinct current errors. It pays $A>0$ per old item and $B>0$ per outside item. Placements are fixed before private randomization. The rule can interleave the groups after any observation. Repeated reads give no new information.

**Theorem.** Define

$$
\begin{aligned}
u_a&=\binom{K}{a}\binom{M}{a}(B/A)^a,\qquad
c_a=\frac{a(M+1)}{a+1},\\
\mu&=\frac{\sum_{a=0}^d u_a c_a}{\sum_{a=0}^d u_a}.
\end{aligned}
$$

The minimum worst-case expected price is $V_d(A,B)=AK+B\mu$. A mixture of at most $d+1$ randomized quota rules attains it. Each needs at most two group changes. This holds in either ordering of the prices.

**Lower bound.** Use a prior supported on placements of exactly $K$ errors with at most $d$ outside. Give each placement mass proportional to the product of the prices of its errors. The total mass for $a$ outside errors is proportional to $u_a$. Conditional on any possible history, the unknown errors follow the same product rule with the remaining number of errors and remaining outside allowance. To see this, fix the rule's private coins. The observations determine the queries made along the history, so they restrict the placements only through the bits already seen. The price factors of revealed errors are common to every compatible placement.

Under this prior it is optimal in expectation to inspect old items first. Induct on the number of remaining items. The claim holds at completion. For either first group, the induction hypothesis permits the same old-first order of the remaining labels after either outcome, stopping upon completion. Orders within groups are interchangeable. It therefore suffices to compare fixed orders. Conditional on reaching an adjacent outside and old pair, the expected cost in that order minus the cost in reversed order is

$$
B\Pr(\text{only old remains})-A\Pr(\text{only outside remains}).
$$

Each event means that the indicated item of the pair is the only unobserved error. In every other case both items are inspected and the suffix costs agree. The difference vanishes when both singleton placements are feasible by the product rule. If only one is feasible it is the old item, since moving an error inside respects the cap. Hence all such swaps weakly improve the order. This proves the induction for adaptive rules too.

Given $a$ outside errors, the old-first policy reads all $K$ old items and then reaches the last outside error in mean $c_a$ probes, counting zero for $a=0$. This is the mean maximum of $a$ uniform positions among $M$ by symmetry of the $a+1$ gaps. Thus the least expected cost under the prior is $AK+B\mu$, a lower bound on every rule's worst case.

**Matching policy.** For $d=0$ read the old set, which also handles $M=0$. Otherwise set

$$
\begin{aligned}
f_a&=\frac{Aa}{K-a+1},\qquad
g_a=B(M-c_a)=\frac{B(M-a)}{a+1},\\
L_0&=1,\qquad L_{d+1}=0,\qquad
L_j=\frac{B\sum_{a=0}^{j-1}u_a(\mu-c_a)}{u_j f_j}
\quad(1\le j\le d).
\end{aligned}
$$

Draw $J$ with $\Pr(J=j)=L_j-L_{j+1}$ for $0\le j\le d$. Shuffle each group independently and uniformly. Inspect outside until $J$ outside errors are found or the group is exhausted. For $J=0$ skip this stage. Then inspect old items and finally resume outside if necessary. Always stop as soon as $K$ errors are witnessed.

Suppose first that exactly $a$ old witnesses are corrected and exactly $a$ outside errors exist. When $J<a$, all old items and the outside prefix through its last error are inspected. When $J=a$, only the old prefix through its last error is needed, saving $f_a$ in expectation since its mean length is $(K-a)(K+1)/(K-a+1)$. When $J>a$ the same old saving applies but the outside group is exhausted, adding $g_a$. Thus the conditional mean cost is

$$
AK+B c_a-f_a L_a+g_a L_{a+1}=AK+B\mu.
$$

The equality follows by multiplying by $u_a$ and using $u_{a+1} f_{a+1}=u_a g_a$ for $a<d$. At $a=d$ use $\sum_{a=0}^d u_a(\mu-c_a)=0$. Adding outside errors cannot increase either group's probe count for fixed shuffles and $J$. For $J\le a$, the required outside prefix ends no later and the number of old errors sought is unchanged. For $J>a$, the original outside scan was exhaustive and the new old search needs at most $K-a$ errors. Every admissible placement is obtained from one of these exact cases by adding outside errors.

**Why the mixture exists.** It remains to show that the $L_j$ decrease weakly. We have $L_1=\mu/M\le1$ and $L_d\ge0$ by centering and $c_d\ge\mu$. Rearrange the equal-cost equations as $f_a L_a+g_a(1-L_{a+1})=B(M-\mu)$. Subtract the equation at $a-1$ from that at $a$, for $1\le a\le d$, to obtain

$$
\begin{aligned}
f_{a-1}(L_{a-1}-L_a)+g_a(L_{a+1}-L_a)
&=t_a(L_a-h_a),\\
t_a&=f_a-f_{a-1}+g_{a-1}-g_a,\\
h_a&=(g_{a-1}-g_a)/t_a .
\end{aligned}
$$

The positive increments $f_a-f_{a-1}=A(K+1)/[(K-a+1)(K-a+2)]$ increase, and the positive decrements $g_{a-1}-g_a=B(M+1)/[a(a+1)]$ decrease. Thus $t_a>0$ and $h_a$ decreases. At a local minimum $L_a\ge h_a$, and at a local maximum $L_a\le h_a$. Any strict rise would lie on an increasing stretch with an interior local minimum at its start and an interior local maximum at its end, allowing ties at either boundary. The endpoint inequalities ensure both are interior. The two bounds forbid this rise. Therefore the mixture has nonnegative probabilities summing to one, proving the theorem. $\square$

When $A=B=1$ this gives the unit-price value. When $K=1$ the old group is a singleton and the same formulas apply. When $B>A$, forcing the first $K-1$ probes to be old can be strictly suboptimal. Take $K=M=d=2$, $A=1$ and $B=3$. The value is $76/11$ and the probabilities for $J=0,1,2$ are $2/11,3/11,6/11$. With both errors outside, any rule inspecting an old item first pays at least $7$. The [exact checks](test_weighted.py) compare the value to unrestricted adaptive search under the prior and enumerate the mixture on small placements.

These are additive item prices for a single promised failure with a known turnover cap. The shuffles are fresh. A measured price per batch, a possible successful checkpoint or a reused stable order changes the problem.

## The price of committing to the old group first

**Corollary (a sharp bound).** Let $U=AK+B c_d$ be the worst-case expected charge for inspecting all old items first and then a uniformly shuffled complement, stopping on the $K$th observed error. For every feasible turnover cap and both price orderings,

$$
0\le U-V_d(A,B)\le \frac{d}{K+1}\max(A,B)<\max(A,B).
$$

The first expression for $U$ follows by placing exactly $d$ replacements outside. Fewer corrections or more outside errors can only shorten this search in expectation. Every randomized fixed-order optimum has cost between $V_d(A,B)$ and $U$. The bound on $U-V_d$ is attained when prices coincide and $d=\min(K,M)$. It is not an equality claim for the gap between the two optimal policies.

**Proof.** Use the weights $u_a$ of the two-price theorem. For $0\le a\le d$ define

$$
H_a=AK+B c_a-\frac{Aa}{K+1}
+\mathbf{1}\{a<d\}\frac{B(K-a)(M-a)}{(K+1)(a+1)}.
$$

The last two terms cancel in the weighted sum, since $u_a B(K-a)(M-a)=u_{a+1}A(a+1)^2$ for $a<d$. Thus the weighted mean of $H_a$ is $V_d(A,B)$. For $a<d$ direct simplification gives

$$
H_a=AK+\frac{BKM+(B-A)a}{K+1}.
$$

At $a=d$ the formula omits a nonnegative final term from the unsimplified expression, so $H_d$ is at most the continuation of this affine function. If $A\ge B$ the function is nonincreasing and the minimum is $H_d=U-Ad/(K+1)$. This proves the bound in this case. At equal prices and the unrestricted cap the omitted term is zero and all $H_a$ coincide, proving sharpness.

If $B>A$, compare with equal prices $B,B$. Relative to those weights the factors $(B/A)^a$ are increasing. They increase the weighted mean of the increasing sequence $c_a$, since the covariance of two increasing functions of the same variable is nonnegative. Hence $U-V_d(A,B)=B(c_d-\mu)$ is at most the corresponding equal-price gap, already bounded by $Bd/(K+1)$. Finally $d\le K$. $\square$

The [rational checks](test_weighted.py) cover equal, unequal and extreme prices. This conclusion compares worst-case expected costs, not the worst possible difference between the policies on an individual placement. It does not apply to a price per batch or to features that predict which identities are wrong.
