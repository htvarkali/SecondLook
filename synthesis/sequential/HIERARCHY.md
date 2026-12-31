# Exact inspection costs under hierarchical quotas

Suppose a validation panel has a known minimum number of errors overall, with additional lower bounds for groups and their subgroups. How much can a searcher save by deciding where to inspect next after each observed bit? For nested or disjoint groups the upper-shadow bound is exact. The policy uses the change in each location's inclusion probability between two adjacent sizes of feasible miss sets.

## Model and value

There are $n$ locations. A hit at location $i$ means that it contains a witness, such as a validation error. Each inspection reveals one fixed bit and costs a known $c_i>0$. The adversary fixes all bits before the searcher's private randomization. The searcher must physically observe $K$ distinct hits, with $0\le K\le n$. Costs add across inspections. The searcher can choose the next uninspected location after every response.

The promises are integer lower bounds $0\le\ell_G\le |G|$ on the number of hits in groups $G$. The groups are laminar, meaning that any two are disjoint or one contains the other. Include the whole panel with lower bound $K$. Assume at least one placement with exactly $K$ hits satisfies all promises. Placements with extra hits are allowed. The promises constrain the placement. The observed certificate may consist of any $K$ hits.

Write $r=n-K$. The miss set $D$ satisfies $|D\cap G|\le |G|-\ell_G$ for every group. Call such sets independent and denote the family by $M$. Its maximum size, or rank, is $r$. Set $x_i=1/c_i$ and define

$$
A_j(M)=\sum_{D\in M,\ |D|=j} \prod_{i\in D}x_i,\qquad
A_{-1}(M)=0,\qquad H(M)=\frac{A_{r-1}(M)}{A_r(M)}.
$$

**Theorem.** The minimum worst-case expected inspection bill is $\sum_i c_i-H(M)$. A randomized adaptive policy attains that bill in expectation on every placement with exactly $K$ hits and pays at most that much in expectation on every surplus placement.

The [two-group interval problem](UNIVERSAL.md) takes groups $O,E$ with lower bounds $K-d,b$. It gives the same value by complementation. Its explicit quota rule uses at most two group changes. The present policy can change groups after any probe and uses the known target $K$. Simultaneous optimal ordering for unknown counts is a separate question.

## The lower bound

The miss sets form a laminar matroid. We use its extension property and closure under deletion and contraction. See [Fife and Oxley, Lemma 3.1 and Theorem 1.5](https://arxiv.org/pdf/1606.08354#page=8). Both facts can also be seen directly. Arrange groups by inclusion, adding singleton leaves so each node's children partition it. At a leaf the rank is its miss capacity capped at one. Inductively a node's rank is the smaller of its capacity and the sum of the child ranks. Any feasible set below that rank can grow by one in a child below its rank. This proves extension to maximum size. Removing a location after a hit simply removes it from every group while retaining the miss capacities. After a miss, also subtract one from every capacity on its path to the root. The latter operation applies when that miss is feasible. Both preserve nesting. If groups coincide after removal, retain the tighter capacity.

Give each exact hit set $X$ probability proportional to $w(X)=\prod_{i\in X}c_i$. Its complement is a size-$r$ independent set with probability proportional to $\prod_{i\in D}x_i$. For a policy with fixed coins, each uninspected $i$ on $X$ contributes $w(X)c_i=w(X\cup\{i\})$ to the unnormalized saving. Each extension $Y=X\cup\{i\}$ contributes at most once. On $Y$ the policy would observe exactly the same responses through the certificate, so the first $K$ observed hits uniquely identify $X$.

By extension, the complements of the distinct sets in the upper shadow are exactly the independent sets of size $r-1$. Complementation contributes the same factor $\prod_i c_i$ to numerator and denominator. The expected saving under this prior is therefore at most $A_{r-1}/A_r$. Allowing surplus placements preserves this lower bound on the worst-case bill.

## Inclusion probabilities

For each feasible size $j$, sample an independent set of size $j$ in proportion to the product of its $x_i$. Let $p_{i,j}$ be the probability it contains $i$.

The monotonicity below is also a consequence of Harper's normalized matching theorem for products, as described after [Kahn and Neiman, Lemma 23](https://arxiv.org/pdf/0712.3507#page=10). Each upper truncation retains the surviving conditional layer laws. We give the single-location argument here because the search policy uses precisely those marginals.

**Lemma.** For each location $i$, $p_{i,j}$ is nondecreasing in $j$, also in every residual hierarchy after observations.

**Proof.** At each node record the sequence of total weights by size, subject to all constraints within that node. At a leaf the sequence is $(1,x_i)$ or $(1)$ if a miss is forbidden. Combine child sequences by convolution and discard coefficients above the parent's capacity. Every resulting sequence is positive from zero through its rank and log-concave.

Indeed, a sequence $a$ with this support is log-concave exactly when all order-two minors of the matrix $(a_{v-u})_{0\le u,v\le n}$ are nonnegative, taking missing entries as zero. Adjacent minors give the log-concavity inequalities. For a general minor the two diagonal indices lie between the two off-diagonal indices and have the same sum. Decreasing successive ratios give the inequality when the off-diagonal product is positive. The zero case is immediate. Convolution multiplies these matrices, so the Cauchy–Binet formula preserves the inequalities. Truncation at the upper end preserves them as well.

At a parent, let $B_a$ be the weight sequence for the child containing $i$ and $C$ the convolution for its siblings. Given parent size $s$, the child's size $a$ has probability $P_s(a)$ proportional to $B_a C_{s-a}$. On common support the ratio $P_{s+1}(a)/P_s(a)$ is proportional to $C_{s+1-a}/C_{s-a}$ and is nondecreasing in $a$. Both support endpoints move weakly right. Thus, for $a>b$,

$$
P_{s+1}(a)P_s(b)\ge P_s(a)P_{s+1}(b).
$$

Multiplying the difference by $h(a)-h(b)$ for a nondecreasing $h$ and summing over $a>b$ shows that the expectation of $h$ cannot decrease. Conditional on its size the child retains its own product law. Take $h(a)$ to be its inclusion probability for $i$ at size $a$. It is nondecreasing at the leaf, and the argument propagates this property to the root. The same reasoning applies after each removal. $\square$

## A policy attaining the bound

Induct on the number of remaining locations, using $n,K,r,M$ for the current state. Savings are relative to scanning every location in that state. For $K=0$ stop immediately, since $r=n$ and $H(M)=\sum_i c_i$. For $r=0$ every location must be inspected and $H(M)=0$. Otherwise put

$$
p_i=p_{i,r},\qquad s_i=p_{i,r-1},\qquad H=H(M).
$$

If $p_i=0$, extension implies that a miss at $i$ is impossible. Inspect it and reduce $K$ by one. Removing it leaves both coefficients in $H$ unchanged. If $p_i=1$, every maximum miss set contains $i$. Skip it without inspection and leave $K$ unchanged. The remaining family $M'$ after deleting $i$ has rank $r-1$. Every independent set in $M'$ can be extended by $i$, since extending it to a maximum set in $M$ must add $i$. Hence

$$
A_r(M)=x_i A_{r-1}(M'),\qquad
A_{r-1}(M)=A_{r-1}(M')+x_i A_{r-2}(M').
$$

Thus $H(M)=c_i+H(M')$. Skipping saves $c_i$ even when a surplus placement has a hit there. In both boundary cases an exact placement leaves an exact residual placement.

Now suppose $0<p_i<1$ for every remaining location. For an inspection of $i$, let $H_i^+$ and $H_i^-$ denote the residual saving ratios after a hit and a miss. The residual ranks are $r$ and $r-1$, respectively, since both outcomes occur on exact placements. Split each of the two coefficients by membership of $i$. A hit retains the terms omitting $i$. A miss retains those containing $i$ and cancels their common factor $x_i$. This gives

$$
\begin{aligned}
H_i^+&=H\frac{1-s_i}{1-p_i},\qquad H_i^-=H\frac{s_i}{p_i},\\
H&=(1-p_i)H_i^++p_iH_i^-,\\
\Delta_i&=H_i^+-H_i^-=H\frac{p_i-s_i}{p_i(1-p_i)}\ge0.
\end{aligned}
$$

The sign follows from the lemma. If some $\Delta_i=0$, probe that location and recurse, since either response leaves the same saving ratio $H$. Otherwise put $W=\sum_i 1/\Delta_i$. Choose location $i$ with probability $\pi_i=1/(W\Delta_i)$ and recurse after its observed response. Decrease $K$ only on a hit.

For any fixed feasible miss set $D$, the inspected location earns no saving. The induction hypothesis on the remaining locations gives expected saving at least

$$
\begin{aligned}
\sum_i\pi_i\left(H_i^+-\mathbf{1}\{i\in D\}\Delta_i\right)
&=H+\frac{\sum_i p_i-|D|}{W}\\
&=H+\frac{r-|D|}{W}\ge H .
\end{aligned}
$$

The second equality uses the fixed size of the weighted maximum sets. For $|D|=r$ each residual placement is exact, so the induction bound and the final inequality are equalities. This proves the theorem. $\square$

The proof uses laminarity to establish extension, closure of the residual family and monotonicity of inclusion probabilities. The policy only needs the last property at the two largest sizes of each residual family. A collection of overlapping quotas with no nesting guarantee requires a separate check of these properties.

## Computing the policy

The tree gives all first-probe probabilities without enumerating placements. At the root, $A_j$ is a polynomial in the $x_i$, with each variable appearing at most once per monomial. Writing $\mathrm{D}_i$ for differentiation with respect to $x_i$ gives

$$
p_{i,j}=\frac{x_i}{A_j}\mathrm{D}_i A_j.
$$

Compute the two required gradients by reversing the convolution calculation once for each root coefficient. Initialize its derivative to one and the other output derivatives to zero. For every retained product $B_a C_b$ contributing to coefficient $a+b$, pass that coefficient's derivative times $C_b$ to $B_a$ and times $B_a$ to $C_b$, adding contributions. Discarded coefficients pass zero. The derivatives at the leaves give the displayed probabilities.

Combine children two at a time, introducing unconstrained intermediate nodes. Suppress unary nodes by keeping the tighter capacity. A merge on disjoint subtrees of sizes $u,v\ge1$ uses $O(uv)$ arithmetic operations, including its reverse pass. Each unordered pair of leaves is separated at exactly one merge, so a decision costs $O(n^2)$ arithmetic operations. Rebuilding after every removal costs $O(n^3)$ over a search and storing all coefficient and derivative arrays takes $O(n^2)$ space. These bounds count arithmetic operations. The inspection objective excludes planning time, batching overhead and numerical precision costs.

For example, take six unit prices, require three hits, and allow at most one miss among the first two locations and at most two among the first four. The first four have weight sequence $(1,4,5)$. Combining with the last two and truncating at three gives $(1,6,14,14)$. The minimax bill is $6-14/14=5$. For a location in each successive pair, $14p_i$ equals $5,7,9$ and $14s_i$ equals $4,5,5$. The first-probe probabilities per location are consequently proportional to $180,98,45$. The probability that the first probe falls in the first pair is $180/323$.
