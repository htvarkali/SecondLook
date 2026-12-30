# Task 7: why small eigenvalues appear near loss 0.25

Status: draft for Codex to review. Priority not established.

## Proposition

Take a one-hidden-layer sigmoid network with m hidden units, a sigmoid output, and mean squared error on the full truth table of XOR or d-bit parity (d at least 2). At any point where all output weights and the output bias are zero, the loss is 0.25 and

> the number of negative Hessian eigenvalues equals the number of hidden units j with c_j ≠ 0,

where c_j = (1/2n) Σᵢ eᵢ h′ⱼ(xᵢ) x̃ᵢ, eᵢ = 1/2 − yᵢ, h′ⱼ is the slope of unit j, and x̃ᵢ is the input with a 1 appended.

For d = 2 and d = 3, c_j is nonzero for almost every choice of that unit's input weights (see the examples below), so the count is then exactly m.

## Analytic nonzero examples

c_j is analytic in unit j's input weights and bias, so one point with c_j ≠ 0 shows that its zeros have measure zero. For parity, eᵢ = (−1)^|xᵢ| / 2, where |x| is the number of ones in x. Give the unit input weights all equal to ln 3 and bias 0. Its slope at x is then h′(|x|), with h′(k) = 3ᵏ / (1 + 3ᵏ)², that is 1/4, 3/16, 9/100 and 27/784 for k = 0 to 3. The bias component of c_j is (1/4n) Σₓ (−1)^|x| h′(|x|):

- d = 2 (n = 4): (1/16) (1/4 − 2·3/16 + 9/100) = −7/3200.
- d = 3 (n = 8): (1/32) (1/4 − 3·3/16 + 3·9/100 − 27/784) = −377/156800.

Both are nonzero. No claim is made here for d above 3.

## Proof

The output is 1/2 everywhere, so σ′ = 1/4 and σ″ = 0. Write z for the output's input. Then

    H = (2/n) Σᵢ [ (1/16) ∇zᵢ∇zᵢᵀ + (1/4) eᵢ ∇²zᵢ ].

Because output weights are zero, ∇z has no component along hidden weights, and ∇²z only couples unit j's input weights to its own output weight. In the order (hidden weights, output weights and bias),

    H = [ 0   B ]
        [ Bᵀ  G ],   G positive semidefinite.

The column of B for output weight j holds c_j in unit j's block. The bias column is zero. So rank B = k, the number of nonzero c_j.

*At least k negative.* For s ≠ 0 in the row space of B, take the vector (−τBs, s). Its quadratic form is −2τ‖Bs‖² + sᵀGs, which is negative for large τ. One τ works for the whole k-dimensional space.

*At most k negative.* On all vectors (u, s) with Bs = 0 the form is sᵀGs ≥ 0. That subspace has codimension k. ∎

**Check.** `src/plateau_check.py`: 500 random points for each of the five setups, 2,500 of 2,500 had exactly m negative eigenvalues.

## What this suggests

- Each hidden unit supplies its own way off the plateau. In the 2-2-1 network the two most negative eigenvalues belong to this pair.
- "Second-smallest" may be the wrong feature for wider networks. The natural candidate is the **m-th smallest**. The protocol tests both.

## What it does not show

- Real runs do not sit at such points. At step 100 only 47 of 200 pilot runs had exactly two negative eigenvalues. In the median run, though, the first two (−0.0048, −0.0022) are much larger in size than the third (−0.0003).
- It does not explain why a more negative second eigenvalue predicts failure.
- It needs the output bias to be zero as well as the output weights. With a nonzero bias the constant output is not 1/2, σ″ ≠ 0, the G block changes and this proof does not apply. Balanced labels are not needed: at zero output parameters the output is 1/2 and the loss is 0.25 for any 0/1 labels, although which c_j vanish does depend on the labels.

## Next

1. Bound the eigenvalue shift when output weights are small but nonzero.
2. Test whether the two eigenvectors at step 100 are each concentrated on one hidden unit.
3. Follow the reduced dynamics of the two escape directions to see when they lead to loss 0.125 or 1/6.
