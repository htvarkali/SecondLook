# When should only the last checkpoint reuse a validation order?

Consider $T=B+1$ checkpoint times, $3\le q\le T$ qualifying times, and $0<p<1$. Use the chronological objective from [the literature note](ORDER_PRIOR.md). All $B$ cached orders are independent, the screen is common, and the qualifying set $Q$ is fixed independently of the realized assignment. For fixed weights $w_j\ge0$ the loss for assignment $A$ is $L_Q(A)=\sum_{j=1}^q w_jp^{D_j}$, with $D_j$ distinct slots among the first $j$ qualifying times. The adversary may repeat identical predictions at the threshold, attaining this envelope at every prefix.

**Proposition.** Give the first $B$ times distinct slots and let time $T$ reuse a uniformly chosen slot. This schedule minimizes $\max_Q \mathbb E_A L_Q(A)$ over all randomized schedules **if and only if**

$$
(q-2)w_{q-1}\ \ge\ p(T-q)w_q.
$$

When the condition holds, the value is

$$
L_0 + K\frac{q-1}{B},\qquad L_0=\sum_{j=1}^q w_jp^j,\qquad K=(1-p)p^{q-1}w_q.
$$

## Proof

If $w_q=0$ the proposed schedule attains the universal lower bound $L_0$ since a repeated slot can affect only the final qualifying prefix. The condition also holds. Assume henceforth that $w_q>0$.

Every deterministic schedule contains a repeated pair. Keep one such pair, assigning the remaining $B-1$ times distinct slots different from that pair. This refines the original partition of times by slot. No prefix loses distinct slots, so expected loss cannot increase for any $Q$. It suffices to optimize distributions on single pairs.

If both endpoints of the repeated pair qualify and the second has rank $r$ in $Q$, the excess loss over $L_0$ is

$$
\sum_{j=r}^q w_j(p^{j-1}-p^j).
$$

Otherwise it is zero. In particular the cost at rank $q$ is $K$ and the cost at rank $q-1$ is $cK$ with $c=1+w_{q-1}/(pw_q)$. The proposed schedule incurs expected excess $K(q-1)/B$ whenever $T$ qualifies, and zero otherwise.

**Sufficiency.** Average over $Q$ consisting of $T$ and a uniform $(q-1)$-subset of the first $B$ times. A fixed pair ending at $T$ gives average excess $K(q-1)/B$. Any pair inside the first $B$ qualifies jointly with probability $(q-1)(q-2)/(B(B-1))$. Its later endpoint then has rank at most $q-1$, so average excess is at least

$$
K\frac{q-1}{B}\frac{c(q-2)}{B-1}.
$$

If $c(q-2)\ge B-1$, equivalently the displayed condition, every pair and hence every mixture incurs at least the proposed worst loss on average. Some fixed $Q$ costs at least this much.

**Necessity.** Suppose $c(q-2)<B-1$, so $q\le B$. Choose $i$ uniformly from $1,\ldots,B-1$. Use the pair $(i,B)$ with probability $\lambda=1/(1+c(q-2))$, and $(i,T)$ otherwise. The following entries give expected excess in units of $K$.

| Which of the last two times qualify? | Expected excess divided by $K$ |
|---|---:|
| Neither | $0$ |
| Only $B$ | $\lambda(q-1)/(B-1)$ |
| Only $T$ | $(1-\lambda)(q-1)/(B-1)$ |
| Both | $(1-\lambda+\lambda c)(q-2)/(B-1)$ |

When both qualify, $B$ has rank $q-1$ and $T$ rank $q$. The last two entries agree because $1-\lambda=\lambda c(q-2)$. They dominate the other entries since $\lambda\le1/2$. The assumption gives $\lambda>1/B$, so the largest entry is strictly below $(q-1)/B$. This proves necessity.

## When the second schedule is itself optimal

Assume $q\ge4$, $w_q>0$ and the first condition fails. Write

$$
s=q-1,\quad m=B-1,\quad d=c+\frac{w_{q-2}}{p^2w_q},
\quad r=s\lambda=\frac{s}{1+c(s-1)}.
$$

Thus $c(s-1)<m$, $0<r\le1$ and $\lambda<1/2$. The excess from a repeated pair whose second endpoint has rank $q-2$ is $dK$.

**Proposition.** The schedule that mixes the last two possible endpoints as above attains the minimax value $L_0+K(s-r)/m$ if and only if

$$
(s-1)(c-1)+(s-2)d/c\ \ge\ m-1.
$$

**Sufficiency.** Always include $T$ in $Q$. Include $B$ with probability $r$. Choose the remaining qualifying times uniformly among the first $m$. In units of $K$, the expected excess for a pair $(i,T)$ with $i\le m$ is $(s-r)/m$. For $(i,B)$ it is $cr(s-1)/m=(s-r)/m$. For $(B,T)$ it is $r\ge(s-r)/m$ since $\lambda>1/B$.

For any pair within the first $m$ times, the second endpoint has rank at most $q-1$ if only $T$ is included, and at most $q-2$ if both $B,T$ are included. Counting inclusion probabilities gives the lower bound

$$
\frac{c(1-r)s(s-1)+dr(s-1)(s-2)}{m(m-1)}
= \frac{s-r}{m}\,
\frac{(s-1)(c-1)+(s-2)d/c}{m-1}.
$$

Under the stated condition all pairs therefore meet the schedule's worst excess. This proves optimality.

**Necessity.** Suppose the schedule is optimal. By the finite minimax theorem an adversary distribution exists under which every pair costs at least $(s-r)/m$ in excess units. Every pair used by this schedule must cost exactly that much, and every $Q$ in the adversary's support must attain the schedule's worst loss. The table above and $\lambda<1/2$ imply that $T$ must be present.

For every $i\le m$, equality for $(i,T)$ gives $\Pr(i\in Q)=(s-r)/m$, and equality for $(i,B)$ gives $\Pr(i,B\in Q)=(s-r)/(cm)$. Summing these equations gives $\Pr(B\in Q)=r$ and fixes the same inclusion marginals as in the sufficiency construction. No exchangeability assumption is needed.

Now average the excess of pairs $(i,m)$ over $i<m$. When $m$ qualifies, exactly $s-1$ earlier times qualify if $B$ is absent, and $s-2$ if $B$ is present. The rank of $m$ is exactly $q-1$ or $q-2$, respectively. The average is therefore exactly the displayed lower bound, using only the two known probabilities $\Pr(m\in Q,B\notin Q)$ and $\Pr(m,B\in Q)$. Every pair must meet $(s-r)/m$, forcing the inequality.

With unit weights, $B=10$, $T=11$, $q=4$ and $p=1/3$, we have $m=9$, $s=3$, $c=4$ and $d=13$. The first condition fails and the second holds. The exact worst excess drops from $3K/10$ for uniform reuse at the end to $8K/27$ for the mixture. The difference is small even here. The proofs concern missed qualifying opportunities and imply no wall-clock improvement.
