# Hard validation schedules can arise during simple gradient descent

**Why this matters.** Arbitrary binary histories may look too unconstrained to describe model training. The [hardness construction](HARDNESS.md) survives even if every compatible history must come from a shared, strongly convex objective, a common fixed step size and a single validation example. The difficult part here is choosing the shared times to check for success. Computing any individual training trajectory is easy.

## Proposed theorem

Use the explicit consecutive grid $0,\ldots,H$ and unit update and check prices. The schedule checks both endpoints if still running and stops each path at its first observed positive score. Let $B$ include every distinct dense first hit and both endpoints. Assume at least one hit. Consider two problems.

1. **Complete data.** Given the initial vectors, is B optimal over fixed schedules?
2. **Partial data.** Given first hits and individual post-hit misses, is B optimal over fixed schedules for every compatible choice of initial vectors?

For the quadratic family below, both problems are coNP-complete for total work per detection, and for total work alone. The initial vectors in the partial problem may vary independently across rows. The only observations there are binary. The objective, validation functional and learning rate are known. Nothing is hidden in the complete problem.

The dimension is eight and the condition number is less than eight. The step size and objective may depend on $H$ but are identical across rows and graph instances with that horizon. Initial vectors have Euclidean norm at most one. They lie on a rational grid with polynomial denominator and the validation score can be required to stay at least an inverse polynomial away from zero at the integer grid times from 0 through $H$. The scores converge to zero outside this finite-horizon statement. This is an exact arithmetic construction.

## A common objective and a fixed classifier

Put $r=H/(H+1)$ and $j=1,\ldots,8$. Define

$$
f(\theta)=\tfrac12\sum_j \alpha_j\theta_j^2,\qquad
\alpha_j=(H+1)(1-r^j)=\sum_{b=0}^{j-1}r^b,\qquad
\eta=1/(H+1).
$$

This is weighted least squares on coordinate features with zero targets. The smallest Hessian eigenvalue is one and the largest is strictly below eight. Each gradient step multiplies coordinate $j$ by $r^j\in(0,1)$. Training loss strictly decreases from every nonzero initialization.

Use one held-out positive example with feature vector $(1,\ldots,1)/4$. A check succeeds when its score is positive. The threshold is zero. For $x_t=r^t$ the score at step $t$ equals

$$
s_t=\tfrac14\sum_{j=1}^8 \theta_j(0)\,x_t^j.
$$

A decreasing training loss thus permits several validation sign changes. No gradients or updates depend on the observations.

## Realizing every binary row with at most seven changes

Let $F$ consist of times where the prescribed sign changes from time $t$ to $t+1$. Let $\sigma$ be the first sign in $\{-1,+1\}$. Use the coefficients of $x^1,\ldots,x^8$ in

$$
P(x)=\frac{\sigma x}{128}\prod_{t\in F}\left(x-\frac{x_t+x_{t+1}}2\right)
$$

as the initialization, padding with zeros. The points $x_t$ decrease strictly. The sign at time zero is $\sigma$ and exactly one root lies in each change gap. The score is $P(x_t)/4$. All roots are at most one, so the coefficient one-norm is at most $2^{|F|}/128\le1$.

For $H\ge1$, $x_H=(1+1/H)^{-H}>1/3$. Adjacent points differ by $x_t/(H+1)$. Every evaluation point is at least $1/[6(H+1)]$ from every midpoint root. Thus the absolute score at each grid time is at least

$$
\gamma_H=\frac{1}{1536[6(H+1)]^7}.
$$

The exact products have polynomial bit length. To bound the input denominators more tightly, truncate each coefficient toward zero to a multiple of $1/D$ for $D=6144[6(H+1)]^7$. This preserves the norm bound. Coordinate errors contract under the updates. The score error is at most $8/(4D)=\gamma_H/2$, so the signs survive and the margin is at least $\gamma_H/2$. Require initial coordinates on this grid and scores with this latter margin in the two decision problems.

**Dimension check.** For positive contraction factors, a homogeneous linear score is a sum of at most $d$ distinct real exponentials in time after equal bases are combined. A nonzero such sum has at most $d-1$ distinct real zeros. Divide by one exponential and apply Rolle's theorem to the derivative, which has one fewer term, starting from a single nonzero term. Seven sign changes therefore need at least eight modes in this class. This only shows sharpness for realizing all such traces. Hardness in dimensions below eight remains open.

## Reduction and verification

Use [Vertex Cover](https://link.springer.com/chapter/10.1007/978-1-4684-2001-2_9) on a simple graph with at least one edge. In [the Set Cover construction](HARDNESS.md), use the edges as the universe and the incident edges of each vertex as one set. The incidence choices cover the universe exactly when the selected vertices cover the graph. Each element belongs to exactly two sets.

An early path can be positive only at its first hit, two possible later vertex times, and possibly the horizon. Each of the first three positions contributes at most two sign changes. A final positive at the horizon contributes at most one. A terminal filler has just one change. **Every** binary completion in the reduction therefore admits the same quadratic and validation rule with suitable independent initial vectors. For example, a first hit at 1, nonconsecutive late times for vertices 1 and 3, and a final hit at the horizon can realize all seven changes.

For partial data this realizes exactly the admissible binary family used by the reduction. The optimistic completion is attainable, so its strict improvement criterion is unchanged. For complete data explicitly supply rounded vectors realizing the optimistic table. All rows hit by the horizon on that table under every schedule. The same reduction and polynomial bounds apply, with the number of training starts and the horizon growing with graph size.

In the partial problem a strict rival plus the initial vectors witness a negative answer. Integers encoding the vectors have $O(\log(H+1))$ bits per coordinate. In the complete problem the rival alone suffices. Simulating $H$ updates exactly uses rational numbers of polynomial bit length, since each step multiplies by $r^j$. Check the input restrictions, observed cells, first hits and strict comparison by exact arithmetic. The grid is explicit, so this takes polynomial time. These arguments establish membership of the complements in NP and complete the reductions.

## Prior work and limits

The sign interpolation is classical. [Alon, Frankl and Rödl, §2](https://www.math.tau.ac.il/~nogaa/PDFS/Publications2/Geometrical%20realization%20of%20set%20systems%20and%20probabilistic%20communication%20complexity.pdf#page=2) place polynomial roots at sign changes. [Alon, Moran and Yehudayoff, Lemma 18](https://proceedings.mlr.press/v49/alon16.pdf#page=25) give the sign-rank bound. [Chauvin](https://proceedings.neurips.cc/paper/1990/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf#page=5) already analyzes generalization dynamics in linear networks. [Ranjan and Stellato, Theorem 4.1](https://arxiv.org/pdf/2403.03331#page=15) prove hardness for a different optimization performance verification problem.

The candidate contribution combines low-transition incidence traces, a shared quadratic with bounded condition number, an explicit margin and verification of this particular first-hit schedule. Searches for sign-change representations, validation dynamics and optimization verification found no exact equivalent. Priority remains open.

The construction is adversarial. Its initial points encode graph incidences, the score margin can be small, and the validation set is a single example. The two problems charge a fixed price per check even when trajectories could be reconstructed analytically. These results do not imply difficulty for typical trained networks, any specific hardware speedup or hardness for one trajectory in isolation.

## Follow-up on finite precision

[Claude’s review](REVIEW.md) identified the horizon qualification above. [The numerical stress test](PRECISION.md) found binary64 sign errors and gives a fixed-point implementation with a proof of sign preservation using logarithmically many bits per evolving coordinate.

## Reproduction

[Exact initializer and GD](realize.py) · [Sign and reduction checks](test_realize.py)

The tests compare exact and truncated initializations, verify all 256 length-eight sign strings against direct rational updates and test two vertex-cover instances at horizon 193. Each of their early paths is checked under all eight assignments to its three free cells. The two examples have different cover answers while sharing the same quadratic. These are constructive proof checks, separate from the machine learning timing study.
