# A risk constraint for arbitrary adaptive validation reads

## Model

Fix $N$ binary predictions with $K$ correct and passing threshold $T$, where $1\le T<N$. Reveal the bits in a uniform random order independent of the predictions. At zero observations a policy may request a positive prefix from a finite grid or finish the full panel. At each requested prefix it can reject, finish directly, or request any later grid prefix. Only a full check can declare success. Choices use revealed bits, prior choices and independent randomness. They cannot use example identities, side information or other checkpoints.

Write $q_K$ for the chance of rejecting given $K$. The risk budget is $q_K\le\alpha$ for all $K\ge T$. For a fixed empirical distribution $w_k$ of checkpoint counts, normalized to sum to one, let $B$ be the expected net saving per check. Each rejection at $n$ earns $N-n$ when $K<T$ and $-R$ otherwise. Each scoring read beyond one per checkpoint costs $h$, with $R\ge h\ge0$. Full verification without intermediate reads scores zero.

## A sufficient cap and its limit

Restrict rejections at proper observed prefixes to counts satisfying

$$
(N+1)x\le n(T+1).
$$

**Claim.** Under this restriction $q_K$ is nonincreasing for $K\ge T$, even for history-dependent jumps. The risk constraint therefore reduces to $q_T\le\alpha$.

**Proof.** Fix the random coins. The strings ending in a first rejection are prefix-free. A particular length-$n$ string with $x$ ones has probability

$$
p_k(n,x)=\frac{\binom{N-n}{k-x}}{\binom Nk}.
$$

For $T\le k<N$ with positive denominator mass, its adjacent ratio is

$$
\frac{p_{k+1}(n,x)}{p_k(n,x)}
=\frac{(N-n-k+x)(k+1)}{(k+1-x)(N-k)}
\le 1
\quad\Longleftrightarrow\quad
(N+1)x\le n(k+1).
$$

The cap gives this inequality. Also $x\le T$, so any zero mass at $k\ge T$ remains zero thereafter. Sum over first-rejected strings and average over the independent coins. The cap alone sets no numerical risk level. The procedure must still satisfy the budget at $T$.

**Counterexample without the cap.** Let $N=300,T=3$. Read one bit. If it is one, jump to length two. Otherwise jump to length 299. At the chosen stage reject for $x\le1$, else finish. The stage cutoffs $(-1,1,1)$ are nondecreasing. For $K\ge3$ the long branch never rejects. The other rejects precisely on the ordered pair 10, giving $q_K=K(300-K)/(300\cdot299)$. Thus $q_3<1\%$ but $q_{150}>25\%$. A target-only check for unrestricted adaptive schedules can be unsafe.

## Optimality within the cap

For $\lambda\ge0$ maximize $B-\lambda q_T$. Use weights per **particular bit string** at state $(n,x)$, without a factor $\binom nx$. Write

$$
F=\sum_{k<T}w_k p_k(n,x),\qquad H=\sum_{k\ge T}w_k p_k(n,x),\qquad M=F+H.
$$

The unnormalized Bellman value $V_\lambda(n,x)$ is the maximum of the following available actions.

* Finishing directly gives zero.
* Rejecting when allowed gives $(N-n)F-RH+hM-\lambda p_T(n,x)$. The credit $hM$ replaces the full-panel read.
* Jumping to $m>n$ gives $-hM+\sum_y\binom{m-n}{y-x}V_\lambda(m,y)$, over feasible later counts.

Each extension counted in the sum has the same value at a given later count. This recursion includes all histories because conditional on count the arrangement of earlier bits carries no information about the suffix or $K$. At $x\ge T$ direct completion is weakly optimal since $R\ge h$. There is no rejection at $n=0$. Keep the null penalty even at states with $w_T=0$. For rational inputs, clearing denominators at the outset permits integer arithmetic throughout the recursion.

The set of deterministic history policies is finite. Independent randomization yields the convex hull of their $(q_T,B)$ points. Maximizing reward under one linear inequality attains a vertex or the intersection of an edge with $q_T=\alpha$. Equivalently the capped optimum equals

$$
\min_{\lambda\ge0}\{V_\lambda(0,0)+\lambda\alpha\}.
$$

If an unconstrained reward maximizer within the cap is feasible, take it. Otherwise at a minimizing multiplier, minimizing and maximizing risk **among tied Bellman maximizers** gives two count policies with risks $q_L\le\alpha\le q_H$. Ties can be resolved recursively by tracking unnormalized rejection mass under $T$ as a secondary objective. If an endpoint meets the budget exactly, take it. Otherwise draw the higher-risk policy independently before seeing any bit with probability $(\alpha-q_L)/(q_H-q_L)$. An implementation using finite random ticks can round this probability down and report the resulting loss of reward. Two arbitrary approximate maximizers need a separate primal and dual check.

## A certificate beyond the cap

Let $B_*$ maximize reward with the same observations, grid and costs, all passing-count risk constraints, and no rejection cap. Let $L$ be the reward of any certified feasible policy. Drop the cap and dualize only the target risk. For any nonnegative rational multiplier,

$$
0\le B_*-L\le V^{\mathrm{free}}_\lambda(0,0)+\lambda\alpha-L.
$$

Indeed every feasible policy satisfies $B\le (B-\lambda q_T)+\lambda\alpha$. Run the same recursion allowing every positive proper prefix to reject, with no inherited cutoffs. Even a nonoptimal multiplier gives a valid upper bound. A positive gap includes possible looseness from relaxing the other passing-count constraints. Tighten it by replacing $\lambda p_T$ with $\sum_{k\ge T}\lambda_k p_k$ and $\lambda\alpha$ with $\alpha\sum_k\lambda_k$ for any nonnegative multipliers. Certify the bound with exact arithmetic or rigorous numerical enclosures. Never deploy an unrestricted dual optimizer on the strength of the target check alone.

## Scope and precedent

This is a conditional model of one checkpoint. On a fixed passive path it protects the first passing check when that check sees an independent uniform ordering and the policy ignores earlier checks. It gives no simultaneous guarantee, timing result, recovery trajectory or generalization bound. The cap is sufficient and can exclude feasible policies.

[Vora's ballot-audit proof](https://arxiv.org/pdf/1902.00999#page=20) also compares the mass of stopped strings at a majority boundary. [Beutler and Ross](https://www.sciencedirect.com/science/article/pii/0022247X85902884) develop a related two-policy Lagrangian approach under long-run constraints. This derivation makes no priority claim.
