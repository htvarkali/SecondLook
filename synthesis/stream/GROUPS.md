# Solving the group game

[The recurrence](LEVELS.md#an-exact-recurrence-when-each-full-quota-is-one) gives the physical inspection value when every full quota is one. For larger quotas the game gives a lower bound on that value. Its columns and placement constraints grow exponentially, so [the solver](group8.py) is intended for small synthetic instances.

## A three-level example with a strict gap

Take $q=2$ and six groups, each requiring one hit at full quota. Four triples have unit location prices, one pair has prices $3/2,3/2$, and the singleton costs three. Thus all $B_i=3$ and the guarantees $\ell_i$ are $1,1,1,1,3/4,0$. The optimal expected saving in the worst case is **$87/20$**, strictly below the all-bases deletion ratio $131/30$.

To see the upper bound, take every exact placement where the singleton is sound. Each of the ten possible deficient pairs has group weight $1/9$ and its shadow consists of two singletons. Across the family there are five distinct shadow indices, each with weight $1/3$. Each nonsingleton index appears in four pairs. The [deletion formula](LEVELS.md#the-best-deletion-bound-with-any-number-of-levels) therefore gives

$$
\frac{19}{4} + \frac{5/3}{10/9} - \frac{4}{10}\frac{19}{4}
=\frac{87}{20}.
$$

Allowing all fifteen pairs replaces the second term by $(6/3)/(15/9)$ and the factor $4/10$ by $5/15$, increasing the ratio by $1/60$.

**A matching policy.** Query the singleton first. Randomly permute the triples. Put the pair after them with probability $1/5$ if the singleton was sound, or $2/15$ if it was deficient. Otherwise put the pair before them. Stop at four sound groups. In each queried group seek one hit with the [within-group order](SHARED.md#1-several-shared-miss-slots).

With two deficient groups, the only unqueried triples are the trailing deficient ones. When there are $s$ sound triples the expected length of this suffix, if the search can stop at their last sound result, is $(4-s)/(s+1)$ by symmetry of the gaps. If the pair is sound and placed last, every triple must be queried. The table adds the private rewards, three per unqueried triple and three for a deficient pair placed last.

| Singleton | Pair | Pair before triples | Pair after triples | Mean |
|---|---|---:|---:|---:|
| Sound | Sound | 19/4 | 11/4 | 87/20 |
| Sound | Deficient | 15/4 | 27/4 | 87/20 |
| Deficient | Sound | 9/2 | 15/4 | 22/5 |
| Deficient | Deficient | 4 | 7 | 22/5 |

For fewer deficiencies, extend to two without changing the singleton's status. Coupling the same order coins in both cases, the actual search reaches four sound groups at least as early. Making a queried group sound improves its reward, and any newly unqueried group earns three. Extra physical hits can only shorten a within-group search. This proves the lower bound with surplus hits as well.

## Reproduce

From this directory use Python with SciPy from [the repository requirements](../../requirements.txt). The rational example and probability checks also run without SciPy. The solver tests explicitly skip if it is absent.

```sh
python3 -B -m unittest -v test_group8.py
python3 -B - <<'PY'
from group8 import solve
game = solve([3]*6, [1]*4 + [.75, 0], q=2)
print(len(game.by_placement), round(game.saving, 8), round(game.upper, 8))
PY
```

Expected output is `22 4.35 4.35`. The arguments are the effective prices $B_i=1/a_i$, the private guarantees $\ell_i$ and the shared count $q$. The returned policy maps pairs of frozen sets of queried sound and deficient indices to distributions over unqueried indices. An optimal policy can differ from the one above.

## Numerical checks

The sparse program substitutes incoming query weights for state reach probabilities. A query contributes to each feasible child because reach is conditional on a fixed placement. The solver checks HiGHS status, nonnegativity, flow and payoff constraints. It normalizes the action weights, using a uniform distribution at zero flow. It then replays the policy for every placement with at most $q$ deficiencies, checks terminal mass one and reports the minimum replayed saving.

The negated payoff marginals yield an adversary distribution. A separate backward recursion computes the best response to that prior. Each terminal value is its reward times the compatible prior mass. An internal node takes the maximum over queries of the sum of the two answer values, omitting impossible answers. This gives an upper bound **for the reduced game**. The program checks agreement within $10^{-8}$ times the largest effective price. These are floating-point checks. The rational proof above and the [direct enumeration of physical shadows and policy coins](test_group8.py) establish the example independently.
