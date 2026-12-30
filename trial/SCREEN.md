# Exact early rejection on a fixed validation panel

[Integer implementation](screen.py) · [Synthetic tests](test_screen.py)

The screen skips the rest of a checkpoint's evaluation when its early performance looks too poor to reach the target. A checkpoint that survives all looks must still pass the full-panel rule. The risk concerns missing the **first** full-panel success on a specified monitoring schedule. It does not bound generalization error, guarantee a faster run, or give simultaneous coverage of the entire validation trajectory.

## One checkpoint

Fix the panel of $n$ images, the model and its binary correctness vector. Use a uniform random permutation of the $n$ positions. At prespecified cumulative sizes $0<t_1<\cdots<t_m<n$, reject the checkpoint if the number of hits seen is at most $c_j$ at any look $j$. The full-panel target is $k$ or more hits. Take $0\le\alpha<1$.

At exactly $k$ hits every binary string of length $n$ with $k$ ones is equally likely. Write $D=\binom nk$. At look $j$, choose the largest integer cutoff, allowing $-1$, for which the number of complete strings rejected so far is at most

$$
\left\lfloor D\alpha j/m \right\rfloor.
$$

Only survivors of earlier looks can add to the count. This spends the remaining cumulative allowance exactly up to the discreteness of the possible cutoffs. It makes no optimality claim about the chosen look sizes or spending rule.

For any vector with more than $k$ hits, change enough ones to zeros to reach exactly $k$, then apply the same random permutation to both vectors. Every prefix count in the original is at least as large. A rejection of the original implies a rejection of the reduced vector. Thus the boundary calculation gives an upper bound of $\alpha$ for every checkpoint meeting the full target.

## Computing the cutoffs without enumerating strings

The following recurrence counts paths by marking one success. Omit prior looks whose cutoff is $-1$. Use index $0$ for $(t_0,c_0)=(0,0)$ and retain the original spending index when computing the budget. Effective cutoffs are nondecreasing because every surviving path has more than the preceding cutoff at the next look.

Let $A_{ij}(h)$ count strings between times $t_i$ and $t_j$ that start at absolute count $c_i$, end at absolute count $h$ and exceed every cutoff strictly between $i$ and $j$. Neither endpoint is tested in this definition. At the current look $j$, raising its cutoff to $h$ from $h-1$ newly rejects exactly

$$
A_{0j}(h)\binom{n-t_j}{k-h}
$$

complete strings. A binomial coefficient is zero outside its support. At the first $h$ that would exceed the cumulative budget, set $c_j=h-1$. The full count of all strings is larger than the budget, so this search always terminates.

For each retained prior pair $i<\ell$, store $w_{i\ell}=(c_\ell+1-c_i)A_{i\ell}(c_\ell+1)$. Those counts were evaluated at the first excluded $h$ for look $\ell$. To increment $h$ at the current look, use

$$
(h+1-c_i)A_{ij}(h+1)
=(t_j-t_i-h+c_i)A_{ij}(h)
+\sum_{i<\ell<j} w_{i\ell}A_{\ell j}(h).
$$

**Proof.** The left side counts admissible strings ending at $h+1$ with a marked one in the segment. Flip that bit to zero. If the resulting path remains admissible, the inverse operation can mark any of its $t_j-t_i-h+c_i$ zeros. This gives the first term.

Otherwise let $\ell$ be the *last* intervening look violated after the flip. Its original count must have been $c_\ell+1$, with the marked bit at or before $t_\ell$. The original prefix and its mark have $w_{i\ell}$ choices. The suffix after the flip starts at $c_\ell$ and survives every later intervening look, giving $A_{\ell j}(h)$ choices. Conversely, each such prefix, mark and suffix determines one admissible original string, since restoring the one increases all subsequent counts. This is a disjoint exhaustive partition. Therefore every division by $h+1-c_i$ in the recurrence is exact.

Initialize the scan at the most recent retained cutoff, or zero if none exists. Only the suffix from the most recent retained time contributes one all-zero string there. For any earlier start the intervening last cutoff would have to be strictly exceeded. Advance in ascending order of $i$ so the sum still uses the counts at $h$. Successive suffix binomial coefficients use their adjacent-term ratio, beginning at one when the support is first entered.

Across all looks the scan visits at most $k+2m$ heights counting repeats, by telescoping the nondecreasing cutoffs. The recurrence uses $O((k+m)m^2)$ integer arithmetic operations and $O(m^2)$ stored integers, plus binomial initialization and output conversion. These are arithmetic counts. The largest path counts can have order $n$ bits. Setup time must be included when comparing policies.

## The first-hit guarantee

Condition on the complete potential training trajectory, full-panel correctness vectors, target and comparison schedule. Assume these objects are independent of the random screening permutation. Training must proceed identically whenever evaluation continues. In particular, the membership and order of an evaluation batch cannot change the binary correctness of its individual examples. A single independent permutation may be reused across checkpoints under these assumptions.

Let $T$ be the first success time on the reference schedule or $\infty$ if it never succeeds. Let $\widehat T$ be the screened time, with the same convention. Use the same scheduled checks and verify survivors against the same full target. Before $T$, every checkpoint either fails the screen or fails full verification. Consequently no earlier stop is possible and the procedure necessarily reaches a finite $T$. The event $\widehat T\ne T$ is exactly rejection at this one fixed first success. Its conditional probability is at most $\alpha$. If there is no success the two outcomes always agree. This argument allows target losses after a first success and does not need a union bound over training checkpoints. It does not control all false rejections or compare different schedules.

If updates stop by $H$, the conditional expected extra update count is at most $\alpha(H-T)$ on a path with finite $T$, counting a failed run through $H$. On paths with no success the extra count is zero. Validation work, permutation setup, synchronization, predictive stability and the success denominator must still be checked separately. Adaptive changes to training or the reference schedule using the screen can invalidate the conditioning argument.

## Checks and scope

The tests compare all 8,785 combinations of panel sizes 2–8, admissible targets, nonempty look sets and five risk budgets with full string enumeration. Larger cases compare a separate per-draw Pascal recurrence, single-look hypergeometric sums and two fixed-size examples. Integer counts are decimal strings in the output. The probability field is rounded for display only.

This is a derivation for the particular implementation. It does not establish priority over sequential sampling, group-sequential boundaries or existing path-counting methods.
