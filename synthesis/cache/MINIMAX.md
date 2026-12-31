# Choosing a screen against the worst error placement

The [capture theorem](QUALITY.md) certifies the credit of a specified rule. Here the rule itself is a decision. Even with a known error histogram, optimizing separately at each total error count would give a controller information it does not observe. We derive a finite game in which a single policy must handle every count. A six-item example admits matching lower and upper certificates at 1% risk.

## Information and objective

Use a fixed group of size $A$, then a uniformly permuted complement of size $d=N-A$. The observations are the group error count $c$ and complement error bits. At a read the controller may reject, choose any later grid length or pay to finish. Verification requires all $N$ items. No rejection is allowed before the first paid read. The incremental charge $t_{uv}$ from total length $u$ to $v$ is known, finite and nonnegative. A common rule applies at each checkpoint, with no side information from earlier checks. Randomization is independent of the predictions. For each first length $i$ used and every passing pattern the conditional rejection probability is at most $\alpha$. In particular an algorithm cannot allocate a larger risk to a rare first length.

Let $\mu_k$ be expected occurrences of total error count $k$ up to and including the first scheduled pass or the horizon. This time include passes. Fix a feasible lower bound $M$ on total mean capture at failures. The placement ambiguity set $Q$ consists of nonnegative arrays on feasible pairs $(k,c)$ satisfying

$$
\sum_c q_{kc}=\mu_k,\qquad
\sum_{k>E,c} c q_{kc}\ge M.
$$

The objective is worst expected charge over $Q$ through this reference endpoint. Missed passes receive no automatic credit as verified hits. We treat the success denominator separately below. This is a game over possible error placements, abstracting from restrictions imposed by a particular trained model. A placement may be assigned to each checkpoint occurrence without altering its total count. Expected charges are additive without independence across checkpoints, provided all potential checks up to this endpoint occur and the rule ignores previous checks.

## A dual game with computable lower bounds

Write $h_{kc}(j,x)$ for the probability of a particular ordered string of $j$ complement bits containing $x$ errors. An impossible binomial coefficient is zero. Give each passing pair a nonnegative risk price $\lambda_{kc}$. For fixed $q$ and $\lambda$ set

$$
\begin{aligned}
h_{kc}(j,x)&=\frac{\binom{d-j}{k-c-x}}{\binom{d}{k-c}},\\
W_c(j,x)&=\sum_k q_{kc}h_{kc}(j,x),\\
R_c(j,x)&=\sum_{k\le E}\lambda_{kc}h_{kc}(j,x).
\end{aligned}
$$

Use complement lengths for $j,v$ and total lengths for the price subscripts. Put $V_c(d,x)=0$. For each earlier state compare rejection with every admissible next length, including completion.

$$
\begin{aligned}
D_c(j,x;v)&=W_c(j,x)t_{A+j,A+v}\\
&\quad+\sum_{y=0}^{v-j}\binom{v-j}{y}V_c(v,x+y),\\
V_c(j,x)&=\min\{R_c(j,x),\ \min_{v>j}D_c(j,x;v)\}.
\end{aligned}
$$

If only one partial look is permitted, use $v=d$ in this recursion. For a first total length $i$ set $b=i-A$ and

$$
B_i(q,\lambda)=t_{0i}\sum_k\mu_k+
\sum_{c,x}\binom{b}{x}V_c(b,x)
-\alpha\sum_{k\le E,c}\lambda_{kc}.
$$

**Minimax theorem.** With first length fixed at $i$, minimum worst-case charge equals $\max_{q\in Q,\lambda\ge0} B_i(q,\lambda)$. If the controller may privately randomize its first length, with conditional protection as above, the value is

$$
\max_{q\in Q}\ \min_i\ \max_{\lambda\ge0} B_i(q,\lambda).
$$

Thus a single placement law and separate risk prices at each first length certify a lower bound even for randomized first lengths. For deterministic selection of the first length, the outer operations are instead $\min_i\max_{q\in Q}$. With $A=0$ and one known total the fixed-first formula gives an exact counterpart to the uniform price floor for the specified observation grid and charges.

**Proof.** For fixed $i$ consider the finite collection of deterministic decision trees. A randomized policy is a probability mixture of them. Impose one linear inequality per passing pair, including pairs of zero occurrence weight. Bound the policy's expected charge by a common variable at every vertex of $Q$ and minimize that variable. The finite linear program is feasible by always completing and has bounded value. Its dual mixes the placement vertices into a single $q$ because their coefficients sum to one. The other multipliers price the passing risks. Strong duality leaves the minimum over trees of weighted charge plus risk penalties, minus $\alpha\sum\lambda$.

For a particular observed prefix, rejection incurs weighted penalty $R_c$. A jump pays its price times the prefix weight $W_c$. Each possible next ordered string is counted by the binomial multiplicity in $D_c$. These likelihoods are unconditional weights of strings, so the recursion needs no normalization at unreachable states. At equal $(c,j,x)$ the same continuation minimizes the sum regardless of the order of earlier bits or earlier jumps. Backward induction gives $B_i$. This argument does not reveal $k$ to the policy.

For a randomized first length take the convex hull of the individually risk-feasible policy sets over lengths. Against each fixed $q$ the optimum is the cheapest of the fixed-length values. The finite minimax theorem on the two polytopes interchanges the mixed policy and the placement law. The resulting placement is common to all first lengths because it cannot depend on the private draw. This proves the second formula. $\square$

## A 1% game with a strict advantage

Use $N=6$, $A=1$, $E=2$, first lengths 3, 4 or 6, and $t_{uv}=v-u+0.1$. There is a four-error failure and then a two-error pass at the final checkpoint. Require $M=3/4$ on the failure. The least favorable law used for the lower bounds puts the group error on three quarters of failures and on every pass. Price only passing pairs $(2,0)$ and $(2,1)$.

**Table 1.** Risk prices and resulting lower bounds on expected total charge for the two checkpoints. All decimals in this table are exact.

| First | Next options | Price at 0 | Price at 1 | Bound |
|---|---|---:|---:|---:|
| 3 | 4 or 6 | 2.7 | 5.225 | 10.88325 |
| 3 | 6 only | 4.65 | 6.5875 | 11.590125 |
| 4 | 6 only | 1.05 | 2.8875 | 11.048125 |
| 6 | None | 0 | 0 | 12.2 |

For the adaptive upper bound read three items. Reject with more than two observed errors and finish with fewer than two. At exactly two, reject with probability $0.1$ if $c=0$ and $0.025$ if $c=1$. Otherwise read one more item, reject if a third error has appeared and finish in every other case. On a two-error pass the respective probabilities of reaching the randomized boundary are $0.1$ and $0.4$, giving risk $0.01$ in each case. A pass with fewer errors cannot be rejected.

For the one-look upper bound read four items. At more than two errors reject. At exactly two errors reject with probability $1/30$ if $c=0$ and $1/60$ otherwise. Finish whenever the rule does not reject. The corresponding boundary probabilities on a two-error pass are $0.3$ and $0.6$. Evaluating the four placement vertices gives worst charges 10.88325 and 11.048125, matching the lower bounds. The improvement requires neither a change of group nor knowledge of the hidden total.

## Counting missed successes

In this two-checkpoint game there is one terminal opportunity for a verified hit. For a proposed ratio $z$ minimize worst expected charge minus $z$ times expected hits. Replace $\lambda_{kc}$ by $\lambda_{kc}+zq_{kc}$ in $R_c$ alone and subtract $z$ from $B_i$. Indeed a false rejection loses exactly one hit on this path. The worst ratio of expected charge to expected hits is at most $z$ for some policy exactly when this modified game has nonpositive value, since each expected hit count lies in $[0.99,1]$.

**Exact ratio.** The minimax ratio of expected charge to expected verified hits is the larger root $z$ of

$$
(10.9625-z)(z-3.2)=0.081.
$$

It lies between $10.952051152$ and $10.952051153$. The best one-look ratio is exactly $11.0875$. Thus the strict advantage survives the success denominator.

**Upper certificate.** Let $a=0.03/(z-3.2)$. The root is in $(10.95,10.96)$, so $0<a<0.01$. Change only the two randomized rejection probabilities in the adaptive policy to $10a$ for $c=0$ and zero for $c=1$. The pass miss probabilities become $a$ and zero. For failures the expected charges are $5.42-10.8a$ and $4.49$, respectively. Hence the worst failure law uses group error probability $3/4$ and costs $4.7225-2.7a$. Passing charges are $6.21-3.2a$ and $6.24$. At the two extreme pass placements the ratios are

$$
\frac{10.9325-5.9a}{1-a}=10.9625-2.7a=z.
$$

Both equalities follow from the root equation. Any mixture also attains this ratio at the worst failure law.

**Lower certificate.** Keep this failure law. Let $u$ denote pass mass at $c=0$. First minimize expected charge plus penalties $w_0,w_1$ on the two conditional pass rejection probabilities. Use

$$
w_0=2.7+3.2u,\qquad w_1=2.025+3.2(1-u).
$$

The penalized minimum at each first length is $B_i(q,w)+\alpha(w_0+w_1)$ with other prices zero. It is concave in $u$ as the minimum of affine functions of $u$ over deterministic trees. At both endpoints $u=0,1$, the recursion gives the triple

$$
(10.9625-0.03u,\ 11.0875,\ 12.2)
$$

for first lengths 3, 4 and 6. Concavity lower-bounds every intermediate triple by the same affine interpolation. Now choose $u=2.7/(z-3.2)$. Then $w_0=zu$ and $w_1\le z(1-u)$ since $z-3.2>4.725$. Replacing these penalties by the actual cost of losing a hit at price $z$ only increases the minimum. Every first length therefore costs at least $10.9625-0.03u=z$ including the lost-hit penalty, even before enforcing the risk cap. Subtracting $z$ proves the desired nonnegative lower bound for charge minus $z$ times expected hits. $\square$

**One-look ratio certificate.** Read four items. Reject only if at least three errors are already visible. A pass always costs 6.2. On the failure, rejection probabilities at $c=0,1$ are $2/5,7/10$, giving charges 5.36 and 4.73. The largest total is $6.2+0.25(5.36)+0.75(4.73)=11.0875$ with no misses. Conversely, choose that same failure placement law, give each pass placement probability one half and use zero risk prices. At a target ratio of 11.0875 the modified dual bounds for first reads 3, 4 and 6 with no further partial reads are $879/1600$, zero and $89/80$. All are nonnegative, which also rules out improvement by privately mixing the first lengths.

The [rational certificates](minimax.py) and [tests](test_minimax.py) use exact fractions, including the decimal inputs. This example concerns validation cost alone on a constructed grid. Extra training costs, an earlier pass with possible continuation, or a policy informed by previous checkpoints require their own accounting.
