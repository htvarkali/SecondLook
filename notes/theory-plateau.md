# Task 7: why small eigenvalues appear near loss 0.25

Status: draft for Codex to review. Priority not established.

## Proposition

Take a one-hidden-layer sigmoid network with m hidden units, a sigmoid output, and mean squared error on the full truth table of XOR or d-bit parity (d at least 2). At any point where all output weights and the output bias are zero, the loss is 0.25 and

> the number of negative Hessian eigenvalues equals the number of hidden units j with c_j ≠ 0,

where c_j = (1/2n) Σᵢ eᵢ h′ⱼ(xᵢ) x̃ᵢ, eᵢ = 1/2 − yᵢ, h′ⱼ is the slope of unit j, and x̃ᵢ is the input with a 1 appended.

For the d = 2 and 3 cases checked here, c_j is an analytic function of that unit's input weights and is nonzero at tested points, so it is nonzero for almost every choice. The count is then exactly m.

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
- It needs balanced labels. If the constant output is not 1/2, σ″ ≠ 0 and the G block changes.

## Next

1. Bound the eigenvalue shift when output weights are small but nonzero.
2. Test whether the two eigenvectors at step 100 are each concentrated on one hidden unit.
3. Follow the reduced dynamics of the two escape directions to see when they lead to loss 0.125 or 1/6.
