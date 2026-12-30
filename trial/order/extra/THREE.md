# Three qualifying visits with at least half as many slots as times

This completes the high-risk range left open by [Result 2](../CHRONOLOGY.md). The assumptions and the loss are the same. There are exactly three qualifying visits, all prefix weights are one, assignments are independent of the potential trajectory and the slot permutations, and the adversary chooses its triple before seeing the assignment. We work in the unrestricted binary model at the attainable single-checkpoint rejection probability $p$. These are proofs proposed for independent review. They do not establish priority or training-speed improvements.

[Exact formulas and dual distributions](three.py) · [Exhaustive checks](test_three.py)

## The answer

Assume $B<T\le 2B$, $0<p<1$ and $p(T-3)>1$. Write

$$
n=T-2,\quad M=T-B,\quad \lambda=1+1/p,\quad D=(n+3)\lambda-n+1.
$$

Then $2<\lambda<n$ and $T\ge5$. The minimax expected number of missed qualifying visits before detection is

$$
p+p^2+p^3+p^2(1-p)V.
$$

- When $\lambda\le n-1$ or $2M=T$, the value is $V=M(\lambda+2)/\binom T2$. A uniform balanced shuffle is optimal.
- When $n-1<\lambda<n$ and $2M<T$, the value is $V=2M\lambda(\lambda+1)/(nD)$. A uniform balanced shuffle is strictly suboptimal. An optimal distribution below uses balanced counts but avoids pairing the last two times.

A balanced list here consists of $M$ disjoint equal-slot pairs, with every other time in its own slot. Uniformly shuffling the list gives a uniform matching of size $M$.

## Normalize the game

For a triple $i<j<k$, let $I_{ij}$ indicate equal slots and $I_{ijk}$ indicate a common slot. Subtract the baseline $p+p^2+p^3$ and divide by $p^2(1-p)$. The normalized loss is

$$
\lambda I_{ij}+I_{ik}+I_{jk}+(\lambda-3)I_{ijk}.
$$

For an adversarial law on triples, call the expected coefficient on each pair its **price**, so the prices sum to $\lambda+2$. Any matching incurs no triple term. In the uniform matching each pair has probability $M/\binom T2$, giving the first upper bound.

**Lower-bound device.** If all prices are at least $w$, every deterministic assignment costs at least $Mw$ in expectation against that law. To see this, a nonempty slot containing $s$ times has total internal pair price $W\ge w\binom s2$. The probability that all three chosen times lie in the slot is at most $W/(\lambda+2)$, since each such triple contributes $\lambda+2$ to those prices. If $s\ge3$ and $\lambda<3$, the negative triple term therefore leaves at least

$$
W\left(1-\frac{3-\lambda}{\lambda+2}\right)
=W\frac{2\lambda-1}{\lambda+2}\ge w(s-1).
$$

The last inequality follows from $\lambda>2$ and $s\ge3$. If $s\le2$ or $\lambda\ge3$, the same lower bound follows from pair prices alone. Sum over at most $B$ nonempty slots. This deals with all assignments, including ones with unused slots or many repeats.

## A regular price distribution when λ ≤ n − 1

Put $h=\lambda+2$ and $m=\lceil h\rceil$. We have $5\le m$ and $m+1\le T$. It suffices to price every pair equally on $m+1$ labels. Choose a uniform $(m+1)$-subset of all times and embed the labels in increasing order. Every pair is included equally often, and its conditional price is the same regardless of its ranks in the subset. The resulting price is $(\lambda+2)/\binom T2$.

First construct a law on labels $1,\ldots,m$ with equal weighted degrees, where a label's degree sums its incident pair prices. Put $a=h/m$.

1. With probability $1-a$, choose maximum $m-1$ and a uniform pair from the first $m-2$ labels.
2. With probability $a$, choose maximum $m$. Include $m-1$ in its pair with conditional probability $2(2a-1)/((\lambda+1)a)$. Choose the remaining one or two labels uniformly from the first $m-2$.

The conditional probability is in $[0,1]$ because $a>(m-1)/m$ and $\lambda>2$. Label $m$ has degree $2a$. Label $m-1$ has degree $2(1-a)+2(2a-1)=2a$. The rest are symmetric and the total degree is $2h$, so all degrees equal $2a$.

Each internal price $e_{ij}$ is at most $a$. The pair of the last two labels occurs only with maximum $m$, and then has coefficient one. Any other pair belongs to a family of at least two equally priced pairs incident to a common vertex, by symmetry of the first $m-2\ge3$ labels.

Now set $\beta=1-h/(m+1)$ and $w=2a/(m+1)$. Use the preceding law with probability $\beta$. For every internal pair add the triple $(i,j,m+1)$ with **unconditional** mass

$$
\frac{w-\beta e_{ij}}{\lambda}.
$$

This is nonnegative since $\beta<2/(m+1)$. Each internal pair now has price $w$. Each new pair $(i,m+1)$ also has price $w$, since $((m-1)w-2a\beta)/\lambda=w$. Summing these new prices and dividing by two gives total added mass $mw/2=1-\beta$. This proves the required regular price construction, including noninteger $h$.

## The narrow range n − 1 < λ < n

Call the first $n$ labels X, the penultimate label Y and the last Z. We use triple types XXY, XXZ and XYZ, sampling the X labels uniformly without replacement. For respective type probabilities $(a,b,c)$, the pair prices on XX, XY, XZ and YZ are

$$
\frac{\lambda(a+b)}{\binom n2},\qquad
\frac{2a+\lambda c}{n},\qquad
\frac{2b+c}{n},\qquad c .
$$

### Some times are unpaired, 2M < T

Choose probabilities

$$
(a,b,c)=\frac1D\big(\lambda(n-\lambda),\ \lambda^2-\lambda+n-1,\ 2(2\lambda-n+1)\big).
$$

The first three prices equal $w=2\lambda(\lambda+1)/(nD)$. The last exceeds $w$ by $2(n-\lambda)(\lambda-n+1)/(nD)>0$. The lower-bound device gives $V\ge Mw$.

For the matching upper bound, forbid YZ. Let $H$ be the number of pairs joining an X label to Y or Z. Use the two integers bracketing $4M\lambda/D$, mixing them to have exactly that mean, or use the mean itself when integral. Conditional on $H$, choose uniformly among matchings with that many cross pairs.

Such a matching exists exactly for integers $\max(0,2M-n)\le H\le\min(2,M)$. Indeed, choose $H$ of the two final labels, match to distinct X labels, then match $M-H$ disjoint pairs among remaining X labels. For the proposed mean, $D>4\lambda$ and $D>2M\lambda$ by $2M\le n+1$ and $\lambda>n-1$. The lower endpoint is positive only at $2M=n+1$, where $4M\lambda>D$. Thus both rounding choices are feasible.

By symmetry the pair probabilities on XX, XY, XZ and YZ are respectively

$$
x=\frac{2M(\lambda-1)}{nD},\quad
y=\frac{2M\lambda}{nD},\quad y,\quad 0.
$$

A triple containing one final label costs $\lambda x+2y=Mw$. A triple with both final labels costs $(\lambda+1)y=Mw$. A triple entirely in X costs $(\lambda+2)x<Mw$. This proves optimality. The ordinary uniform matching places positive mass on the more expensive YZ edge under the lower-bound law, proving strict suboptimality.

### All times are paired, 2M = T

Here $T$ is even, $n\ge4$ and $\lambda>3$. Choose

$$
(a,b,c)=\frac1{2(n+1)}(n-\lambda,\ n-2+\lambda,\ 4).
$$

Pair prices now equal the sums of endpoint weights, with weight $u=\lambda/(n(n+1))$ on each X and $v=1/(n+1)$ on Y and Z. Every perfect matching costs exactly the sum of all weights, $(\lambda+2)/(n+1)=M(\lambda+2)/\binom T2$.

For any assignment a slot of size $s$ contributes $(s-1)$ times its total vertex weight to pair prices. Compared with counting each weight once, a singleton loses at most $v$ and a slot of size $s\ge3$ gains at least $(s-2)su\ge(s-2)v$. There are at most $\sum_{s\ge3}(s-2)$ singletons, summing over slots, because $T=2B$. The triple term is nonnegative. Thus no deterministic assignment beats the matching cost against this adversary, proving the remaining lower bound.

## Independent checks and scope

Run `python -B -m unittest -q test_three` and `python -B three.py` from this directory. The tests check exact lower and upper values by enumerating assignments up to label permutation and testing every qualifying triple for several rational probabilities at $T=5,6,7,8$. The closed-form value does not need enumeration.

The high-risk branch has $p>1/(T-3)$. At $T=16$ it is outside the illustrative 1% budget. The table concerns a theoretical family, distinct from empirical evidence. The assignment formulas describe a worst-case optimization over unrestricted correctness vectors. A smaller actual screening risk, finite memory overhead, correlated slot generation and observed changes of batch behavior each require separate scrutiny.
