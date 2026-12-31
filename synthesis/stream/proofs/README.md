# Mechanized checks for the inspection game

[SecondLook.lean](SecondLook.lean) checks the shadow bound, its equality conditions and the local construction of a matching policy. The inspection proofs use arbitrary finite lists and exact rational scalars. The bidding and deadline arguments work over a general linearly ordered commutative ring. They do not depend on any benchmark traces.

## Reproduce

Use Lean 4.24.0 with its bundled standard library. From this directory run

```sh
lean --version
lean --trust=0 -DwarningAsError=true SecondLook.lean
```

If you use elan, select the same version with `lean +leanprover/lean4:v4.24.0`. There is no Mathlib dependency. A successful run exits with status zero and prints 25 dependency reports. The only dependencies reported by `#print axioms` are Lean's standard `propext`, `Classical.choice` and `Quot.sound`. The file declares no extra axioms and has no admitted proofs.

## What the checker establishes

### From adaptive inspection to a coupling

In [MATROID.md](../../sequential/MATROID.md), let the columns be any nonempty family of exact miss sets and the rows be its distinct one-deletion sets. In Lean these are the enumerations in `Panel`. The assumptions `coverage` and `deletion` require each column to have one edge per miss and each edge to remove precisely its label. An edge is checked by permutation, so the order of a set's elements is immaterial. For the tight bound use each distinct row exactly once.

A fixed seed selects a finite binary decision tree. A leaf labels the exact placement, which is possible because a valid certificate on a placement with exactly $K$ hits reveals all its hits. The formal condition `correct` asks for that label on each listed column. Savings count only unprobed misses. These are all the savings when exactly $K$ hits must be physically witnessed and items are inspected at most once. The games motivating those two interpretations supply the certificate semantics.

* `replay` proves by tree induction that turning a skipped miss into a hit leaves the output unchanged. The proof does not assume queries occur in a fixed order.
* `Panel.charge` checks the inverse-price product cancellation and identifies the unique possible paying column of each row. `Panel.row` and `Panel.column` account for the actual skipped prices. `Panel.transferRow` and `Panel.transferCol` lift both statements to finite mixtures of trees.
* `Panel.shadow` proves $z\le V/U$ for every guaranteed saving $z$, where $U$ is the sum of the upper product weights and $V$ the sum of the lower product weights. On the full layers these are $A_r$ and $A_{r-1}$. Here `Panel.V` names a mass, distinct from the paper's notation for the game value.
* `Panel.optimalCoupling` proves that at equality the normalized transfer is nonnegative, supported on deletions, has both required marginal laws and has total mass one. `Panel.optimalMarginals` derives $s_i\le p_i$ for each item. This necessity argument works at a single price vector.

### Local sufficiency and inheritance

* `Marginal.minors` proves the algebra of inheritance for **all** positive rational weights on one item. If the cross-multiplied comparison holds for every such weight, both its constant and quadratic coefficients are nonnegative. These are the deletion and contraction inequalities whenever the associated layer masses are positive. The proof constructs rational test points and uses no limits. `Marginal.freeExtension` proves the sign equivalence for the mixture defining the added element's correlation.
* `Laminar.propagate` checks the double-sum argument from [HIERARCHY.md](../../sequential/HIERARCHY.md). Given the child-size likelihood-ratio inequalities and monotone conditional inclusion, the parent inclusion probability cannot decrease.
* `Equalizer.splitRatios`, `gapNN` and `rankSum` check the child identities, gap sign and rank sum. `Equalizer.oneStep` constructs one normalized distribution before the adversary's bits are supplied. In an ordinary state ($0<p_i<1$), it uses a point mass for a zero gap or inverse gaps otherwise. It gives the parent value on every exact placement and at least that value on every surplus placement for the stated child values. `Equalizer.guarantee` transfers the explicit surplus term $(r-|D|)/W$ to arbitrary child guarantees in the positive-gap case.
* For [UNIVERSAL.md](../../sequential/UNIVERSAL.md), `Universal.logConvex` proves strict shifted log-convexity from the three consecutive coefficient identities and the nonnegative variance term. `Universal.cumulative` and `Universal.insertion` check the ordering of successive cumulative probabilities, their range and equality of the two insertion savings.

### Multiple shared slots and bidding

The first two sections of [SHARED.md](../SHARED.md) have separate checks.

* Given the scalar root $t=z/q$ and the group marginals, `Shared.compensation` proves that the last-group probabilities sum to one, the suffix terms $R/p_i$ compensate for the losses on **every** list of $q$ deficient groups, and $z\le\delta$ with equality precisely if no negative term is clipped. `Shared.balanced` checks the proposed unclipped root. `Shared.exceptional` checks the mixing probability and equality of the two guarantees in the nontrivial one-exception case. These proofs take the preceding group cost formulas as inputs. They do not derive the suffix costs from the inspection process or prove existence of a root.
* `Bidding.potential` proves $V(x)-V(y)\le yQ(x)$ in all three regions from the displayed branch equations for $Q,V$, the relation $2\eta=1-b^2$ and the cutoff inequalities. `Bidding.adversary` telescopes this over every finite increasing bid list ending in one to show $\sum_i x_i Q(x_{i-1})\ge b+\eta$ with $x_0=0$. These statements are generic in the ordered ring. They require no rounding of the cutoff or the square root. The construction of a survival distribution, integration, passage to randomized lists, optimal ratio and snapshot reduction remain outside this check.

### Chained deadlines in Theorem 3

The checks start with the bid lists and stage charges in [Section 3](../SHARED.md#3-chaining-snapshot-deadlines). They derive finite bounds without computing either threshold as a floating-point number.

* `Deadlines.uniformStage` telescopes the uniform-prior charges for any finite ordered list ending at one. Each step from $x$ to $y$ has slack $x(1-y)\ge0$. `Deadlines.finiteBound` takes conditional mean charges of at least one in each stage's own units and applies the reach probabilities and scales. In particular, if $2p^2=1$, $r=1-p$ and $A=1-p+(p^2+r^2)/2$, then `Deadlines.remainder` gives the exact discrepancy between the two expressions in the ratio bound

$$
2p(AS_m+p^m+\varepsilon)-(S_m+p^m)
=(2p-1)r^m+2p\varepsilon.
$$

* `Deadlines.stage` verifies that at least one available deterministic branch pays the proposed next surplus. `Deadlines.geometricIncrements` proves $u(h_{j+2}-h_{j+1})=(1+u)(h_{j+1}-h_j)$. With $c=1-u^2-u^3>0$, `Deadlines.growth` proves $h_m\ge-u$ and $u h_m+u^2\ge mc$. The predicate `attainable` encodes stopping or taking the prescribed activation and continuing. `Deadlines.positivePath` proves existence of a positive-surplus path for **every** list of $m$ penultimate bids when $mc>u^2$, given the recurrence, scale relation and initial value.

The formalization assumes the reduction from snapshots to stage charges. It leaves the calendar construction, disjointness of purchases, probabilistic conditioning and integration, comparator bound, and passage to the asymptotic competitive ratios to the paper.

## Scope

The formal results are conditional lemmas. Instantiating the enumerations from a matroid, proving extension and minor closure, relating coefficients to child masses, handling loops and coloops, and composing the one-step policy recursively remain mathematical arguments in the paper. So do log-concavity of sibling convolutions, the polynomial-root argument, the pathwise insertion construction, and the paving and single-slot applications. The inspection development treats finite rational policies and prices. It does not prove the real-valued extension, establish priority over prior work, audit the Python implementation or validate any timing claim.
