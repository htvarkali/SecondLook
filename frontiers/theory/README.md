# When can one bit per restart rule out a promised saving?

**Exploratory mathematics and synthetic examples.** This study uses no training records, fitted policies or prospective data. The examples were chosen to investigate power. They do not amend the locked test.

A count of early successes can be decisive for one distribution and provably useless for another. We show two limits. In one example every test based on a single fixed event has power at most 5%, yet testing three different events against different possible reference costs gives **99.08% power** at 256 starts. In a second example every such interval procedure is also limited to 5% power. Both comparisons use the same population null and allow the full 137-outcome alphabet.

## Decision and null

Use the [paired restart model](../../diagnostics/inference/README.md). Each independent, identically distributed start yields $(T,C,S)$. A hit occurs at the first successful check at updates $0,5,\ldots,80$. A miss is infinite, coded 85. A frozen unpaid reference stops at the first hit or a limit $L\in\{10,15,\ldots,80\}$. Thus $C=\min(T,L)$ and $S=1\{T\le L\}$. Include every possible pair, even those absent from the data. Require $\mathbb E C,\mathbb E S>0$. Define the population reference work per success $R=\mathbb E C/\mathbb E S$ and $u_*=R/(80+R)$.

The null says an oracle that pays four updates on every survivor at update 10 can attain work per hit at most $0.85R$. The oracle knows the unchanged future at its single abandonment decision. In particular, hits through 10 take precedence. This is a necessary opportunity condition for paid predictors in this class. Selective purchases, modified training paths and incomplete logs are outside it.

For $u\in[0,1]$ put $w=(1-u)/80$ and

$$
X_o(u)=w[\min(T,10)+4\,1\{T>10\}]
 - 1\{T\le80\}[0.85u-w(T-10)_+]_+,\qquad Y_o(u)=uS-wC .
$$

A miss contributes no subtracted term, even at $u=1$. At $u_*$ the second moment function has mean zero. Multiply the first by $80+R$ to get minimum cost minus $0.85R$ times success on that path. Retain a future hit precisely when its delay is below that credit, with ties optional. A zero-success rule has positive expected work, so feasibility is equivalent to $\mathbb E X(u_*)\le0$.

## Proposition 1 · Certified event bounds with an unknown price

Let $A$ be **any** event on the alphabet and $I$ a closed interval. For any $\lambda\ge0$ and real $\mu$, set

$$
b_I(A)=\max_{v\in\partial I,\ o}\left\{1_A(o)-\lambda X_o(v)-\mu Y_o(v)\right\}.
$$

Every feasible law with $u_*\in I$ satisfies $\Pr(A)\le b_I(A)$. Indeed $X_o$ is concave, and $Y_o$ affine, in $u$. The expression being maximized is convex and its maximum on the interval is attained at an endpoint. Evaluate the inequality at the actual $u_*$ and take expectations. The signs then give the claim. Clipping at 1 is safe. A negative upper bound proves the corresponding null family empty and can be replaced by zero.

The [solver](events.py) minimizes the epigraph bound with a three-variable linear program. This is the dual of maximizing event mass over distributions on **endpoint and outcome pairs** subject to the two moment constraints. The relaxation allows a different endpoint for each outcome. It can overestimate what a common price permits. A single interval for the entire unit range is generally weak.

**Tightness under refinement.** For a fixed event, if the interval widths tend uniformly to zero, the ideal maximum of the optimized bounds converges to the optimum over common $u\in[0,1]$ with the two moment constraints. The upper bound is immediate. For the reverse direction, take a subsequence attaining the limsup, choose maximizing intervals and corresponding optimal distributions of endpoint-outcome pairs, and pass to limits of their endpoint locations and outcome marginals by compactness. Both endpoints converge to the same point. Continuity on the finite alphabet passes both moment constraints and the objective to that common-price law. This argument uses finite LP duality and discards empty subproblems. It concerns the compact relaxation. A point at $u=0$ or $1$ may violate the positivity assumptions. Exact sharpness for a specified event requires a matching admissible law or limit. Finite rounded multipliers need only be valid.

**Arithmetic.** A floating-point solver proposes multipliers. We round them to multiples of $10^{-8}$, enforce the sign restriction and recompute the worst value with Python integers over **every** endpoint and outcome. At $u=j/m$, the common scale for $X,Y$ is $20\cdot80m$. All reported bounds used in tail tests are rational. The code checks full interval coverage. The solver can affect efficiency, but its floating-point objective never authorizes a rejection.

For the event that the reference succeeds at 20 or 25, splitting the largest current bound until 32 intervals remain gives an upper bound within $10^{-7}$ of $54/61$. A law putting mass $54/61$ on a hit at 20 and the remainder on misses costing 80 attains that value. See the [analytic sharp bound](../../diagnostics/inference/README.md) for the exact result.

## Proposition 2 · Different events for different prices

Cover $[0,1]$ with finitely many intervals. **Before the evaluation sample**, choose one event $A_I$ and its certified bound for each interval. Given fixed sample size $n$, choose the smallest $k_I$ such that

$$
\Pr\{\operatorname{Binomial}(n,b_I(A_I))\ge k_I\}\le\alpha .
$$

Allow $k_I=n+1$. Reject only when **every** interval's count reaches its threshold. Under the null, one fixed interval contains $u_*$. Its event indicators are iid Bernoulli with mean at most its certified cap. Its upper tail has probability at most $\alpha$ by monotonicity. Overall rejection requires that rejection, regardless of dependence across counts. Repeated events collapse to the largest required cutoff. This is an intersection–union test. Trying multiple designs and reporting whichever rejects invalidates this argument.

For design only, use a specified synthetic alternative. Enumerate its nonempty support subsets on each of 64 equal intervals. For each candidate with design mass $p$ and cap $b<p$, maximize $p\log(p/b)+(1-p)\log((1-p)/(1-b))$, with limiting values at endpoints. Score other candidates zero and break ties by the larger gap then enumeration order. This is a planning heuristic. Calibration uses the full alphabet and exact integer binomial tails. Smaller design alphabets permit this exhaustive search. No optimality for the joint rejection probability is claimed.

## Two separation results

Let $E,L_1,L_2,W,M$ denote respectively reference successes at 5, 55, 70, a miss abandoned at 10, and a miss run to 80. The mixed laws put probabilities $(0.10,0.30,0.35,z,0.25-z)$ on these atoms. At $z=0.25$ the perfect-oracle ratio to the reference is $119/110$. At $z=0.12$ it is $476/531$. Both exceed $0.85$ and so are alternatives.

**Single-event impossibility.** For either alternative and any fixed event $A$, there is a feasible law having exactly the same probability of $A$. Consequently any level-$\alpha$ test using only the sequence of indicators of that event, even a randomized or two-sided test, has power at most $\alpha$ at that alternative for every $n$. The complete sequence has the same distribution under its matched null. The event itself is deterministic and identical for all starts. The test may randomize its final decision. This argument does not cover randomized measurement kernels, changing indicators between starts or observing the population price directly. The three-event construction retains more information per start.

Here is a finite proof by enumeration. Only the 32 subsets of these five atoms matter because the matching null laws also use those atoms. [The witness generator](witness.py) supplies an exact rational witness for every subset. At prescribed price $r$, write $y_i=rS_i-C_i$. Put one side's required probability $q$ on atom $i$ and split the remainder across two atoms $j,k$ on the other side. To preserve the reference ratio, assign

$$
p_j=\frac{-q y_i-(1-q)y_k}{y_j-y_k},\quad p_k=1-q-p_j .
$$

Enumerate both orientations and distinct indices with nonzero denominator, using just two atoms on the required side for an event of probability zero or one. Keep nonnegative feasible vectors. For $z=0.25$ use prices $5,10,\ldots,300$. For $z=0.12$ use **only 80**. All 64 witnesses pass a separate check of total mass, event probability, positive cost and wins, exact price and the oracle target by directly enumerating retained-hit cutoffs. No solver tolerances enter this proof. For example, at $z=0.12$ the event $W$ has a matching null $(358,0,0,93,324)/775$ with price 80.

**Three events can suffice at $z=0.25$.** The design based on this law selects three contiguous groups of intervals. Reoptimizing one multiplier pair per group gives this short certificate. Decimal multipliers are exact. Caps here are rounded up for display.

| Range of $u$ | Event | $\lambda$ | $\mu$ | Cap | Alternative mass | Required count at 256 |
|---|---|---:|---:|---:|---:|---:|
| 0 to 27/64 | $L_1,L_2,W$ | 2.63864361 | 0.31457445 | 0.813491 | 0.90 | 219 |
| 27/64 to 39/64 | $E,L_1,L_2,W$ | 2.02611793 | 1.82214021 | 0.950468 | 1.00 | 250 |
| 39/64 to 1 | $E,L_1,L_2$ | 0 | 1.51928783 | 0.593472 | 0.75 | 166 |

Every event mass exceeds its cap. Thus this fixed three-interval design has power tending to one by the law of large numbers, since each binomial cutoff divided by $n$ tends to its cap. This separates it from every fixed single-event test.

**The same construction has a strict limit at $z=0.12$.** All 32 matching laws can share $R=80$, hence $u_*=1/2$. Any fixed cover contains that price in at least one interval. The test for that interval uses one event, whose matching null belongs to this interval. If that component is calibrated for every null in the interval, its rejection probability on this alternative is at most $\alpha$, so the intersection's power is at most $\alpha$ as well. This rules out even finer partitions or better event optimization within this class. It does not limit tests using several jointly calibrated events per price or real-valued observations.

## Exact numerical comparisons

All tests use level 0.05. [The full table](validation.csv) records all combinations of eight laws and three sample sizes. The binary design uses the success-at-20-or-25 event throughout. Its separated alternative has a reference success at 20 with probability 0.95 and otherwise a full miss. The three-interval and 64-interval designs both target the $z=0.25$ law. Each column is a separate procedure. No combined test is proposed.

| Law | Starts | Binary event | Three intervals | 64 intervals |
|---|---:|---:|---:|---:|
| Binary boundary, feasible | 256 | 0.035778 | 0 | 0 |
| Binary separated | 256 | 0.981151 | 0 | 0 |
| Mixed, $z=0$, feasible | 256 | 0 | $2.14\times10^{-24}$ | $5.27\times10^{-24}$ |
| Mixed, $z=0.12$ | 256 | 0 | $1.16\times10^{-9}$ | $1.58\times10^{-9}$ |
| Mixed, $z=0.25$ | 64 | 0 | 0.435641 | 0.673946 |
| Mixed, $z=0.25$ | 256 | 0 | 0.990788 | 0.999872 |

These are rejection probabilities, hence false exclusions under feasibility and power otherwise. The [earlier refined betting test](../../diagnostics/inference/validation.csv) had 0.698531 power on the separated binary alternative at 256 starts. For $z=0.25$ it rejected in 1,024 of 1,024 simulations, and for $z=0.12$ in 29 of 1,024. Those two Monte Carlo estimates have different precision from the exact enumerations here. The event tests use specific design knowledge and can fail entirely on a different law.

For the mixed laws, combine the two late hits. If $f,e,w$ count full misses, early hits and warned misses, rejection is exactly $f+e\le n-k_1$, $f\le n-k_2$ and $f+w\le n-k_3$. [The validator](validate.py) sums the multinomial probabilities over this region with integer numerators and denominator $100^n$. It sums exact binomial masses for the binary laws. Reported probabilities are rounded only at export. There is no random seed. The regression suite also enumerates all ordered paths for a four-start example.

## Reproduce offline

Run from the repository root in the existing NumPy and SciPy environment. Only the synthetic law definitions and support routines are imported. No data files are opened. The validation command emits the contents of [validation.csv](validation.csv) to standard output.

~~~sh
export PYTHONPATH=extensions:src
../curvature-collab/.venv/bin/python -B -m unittest discover -s frontiers/theory -v
../curvature-collab/.venv/bin/python -B -m frontiers.theory.validate
../curvature-collab/.venv/bin/python -B -m frontiers.theory.validate --witnesses
../curvature-collab/.venv/bin/python -B -m frontiers.theory.validate --certificates
~~~

The optional witness output orders columns as $E,L_1,L_2,W,M$, corresponding to bits 0 through 4 of the event mask. The certificate output lists rational endpoints, multipliers and verified caps for every interval.

## Precedents

Optimization of event probabilities subject to moment constraints is established methodology. See [Bertsimas and Popescu, *Optimal Inequalities in Probability Theory*](https://doi.org/10.1137/S1052623401399903). Rejection by intersecting component rejections follows [Berger and Hsu on intersection–union tests](https://www.public.asu.edu/~rlberge1/papers/statsci96.pdf). The restart and oracle antecedents are documented in [the inference note](../../diagnostics/inference/README.md). Our narrow results concern this paid restart support, exact endpoint certification and the two finite separation examples. They do not establish priority over the literature or efficacy on real training distributions.
