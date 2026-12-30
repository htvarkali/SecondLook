# What can a training log tell us about a perturbation?

**Working proof for independent review.** Priority is unverified. The restriction on what the observer sees is essential. In particular, the trainer may possess the entire dataset, and in many small problems even a single full gradient reveals every residual. The result concerns information retained in a log.

## 1. The object of interest

At a checkpoint θ, compare continuing with taking one step of length ε along either sign of a unit vector v and then doing h ordinary updates. Write Φ for those h full-batch gradient descent updates and J(a) = L(Φ(θ + av)). Define

    Δeven(ε) = [J(ε) + J(−ε)] / 2 − J(0)
    Δodd(ε)  = [J(ε) − J(−ε)] / 2.

The first is the expected change if the sign is random. The two actual changes are Δeven ± Δodd. A policy choosing the better immediate sign can have very different results from the random-sign policy. A policy using the better *future* sign is an oracle. A continuous change in loss does not imply that a run crosses a specified success threshold.

For sufficiently smooth losses, Δeven = ε² C/2 + O(ε⁴), where C = J″(0). With no updates, C = vᵀHv. After updates, curvature also depends on how the training path bends.

For the unperturbed trajectory θₜ and fixed step sizes ηₜ, let Aₜ = I − ηₜHₜ. Start p₀ = v, q₀ = 0. Twice differentiating the update gives

    pₜ₊₁ = Aₜ pₜ
    qₜ₊₁ = Aₜ qₜ − ηₜ ∇³Lₜ[pₜ,pₜ]
    J′(0) = gₕᵀpₕ
    C = pₕᵀHₕpₕ + gₕᵀqₕ.

The last term can reverse the sign. This formula follows from the chain rule. Its role here is to identify a missing quantity. In a retrospective calculation, the required unperturbed trajectory is already known. A prospective diagnostic cannot read future states for free.

## 2. Exact range of possible effects under square loss

**Setting.** The model is a known smooth vector of predictions f(θ) on a fixed set of inputs. Only a real target vector y is unknown. Write ⟨a,b⟩ = aᵀb/n and use the induced norm. The objective is L = ‖f−y‖²/2. Sections 2 and 3 use half the mean squared error. The XOR replay uses full MSE, so matching its updates under this convention would require doubling the learning rate. The observer sees the parameters, scalar loss, full parameter gradient and Hessian at each point of a deterministic GD trajectory, even the unperturbed continuation up to the chosen horizon. Include any earlier checkpoints as additional constraints. No auxiliary labels, per-example losses or off-trajectory queries are supplied.

**Claim.** For any fixed vector v, the largest and smallest possible values of C consistent with those measurements can be obtained from an orthogonal projection.

Write f₀ for the predictions at the intervention and r = y−f₀. Let S be the span, in example space, of all vectors listed below, taking derivatives at the observed parameters.

- Each change fₜ−f₀.
- Each parameter derivative ∂ᵢfₜ.
- Each second derivative ∂ᵢⱼfₜ.

**Proof.** The initial loss fixes ‖r‖. Expanding the other losses fixes ⟨r,fₜ−f₀⟩. Each gradient component is ⟨fₜ−f₀−r,∂ᵢfₜ⟩. Each Hessian entry equals

    ⟨∂ᵢfₜ,∂ⱼfₜ⟩ + ⟨fₜ−f₀−r,∂ᵢⱼfₜ⟩.

These identities determine r∥, the projection onto S. All and only compatible residuals have the form r∥ + z with z perpendicular to S and ‖z‖ = R = sqrt(2L₀ − ‖r∥‖²). Conversely these choices reproduce all observed quantities, including the same deterministic iterates.

Define bₕ = gₕ and bₜ = Aₜᵀ bₜ₊₁. Expanding the q recursion gives

    C = pₕᵀHₕpₕ − Σₜ ηₜ ∇³Lₜ[bₜ₊₁,pₜ,pₜ].

Only the residual contracted with the third derivative of f changes with z. Consequently

    C(v) = c(v) + ⟨z,w(v)⟩
    w(v) = Σₜ ηₜ D³fₜ[bₜ₊₁,pₜ,pₜ].

Compute c with residual r∥ alone. Its loss level may differ from the recorded value, but all gradients, Hessians and iterates agree. Cauchy–Schwarz gives the sharp endpoints

    c(v) ± R ‖projection of w(v) onto S⊥‖.

The extremes are attained by aligning z with the projected vector or its negative. A zero projection or zero radius gives a unique value. With one remaining dimension and nonzero uncertainty, only the two endpoints occur. With at least two, every intermediate value occurs. With bounded or discrete labels these are outer bounds unless the extremizers are feasible. The same argument applies to differences between actions using w(v) − w(u).

**Decision consequence.** For a finite menu of symmetric actions, add an abstention with c = 0, w = 0. Suppose each action uses the same sufficiently small radius and compare the leading curvature coefficients. The exact worst-case regret of a deterministic choice j over the compatible real targets is

    max over k of [cⱼ − cₖ + R ‖projection of (wⱼ−wₖ) onto S⊥‖].

This follows by interchanging two maxima. Minimize this quantity over j. The result concerns coefficients of a local expansion. Finite radii need remainder control.

**A direct check against overclaiming.** On all 200 XOR starts at step 100 the four-by-nine prediction Jacobian has numerical rank four. The smallest fourth singular value observed was about 0.000215. Under the full-information assumptions above the gradient already identifies the residual. Thus this particular ambiguity cannot explain the XOR behavior by itself. An observed sign reversal on XOR instead shows a limitation of the local or linearized approximation. The archived predictor uses far less information than the full gradient and Hessian.

## 3. A concrete sigmoid example with bounded labels

**Claim.** For any finite number of earlier steps, there exist two soft-label regression tasks on the same positive inputs and the same two trainable parameters. They have the same parameter path, losses, gradients and complete Hessians through the decision and one unperturbed update after it. A small split of two identical hidden units lowers immediate loss for both tasks. After one GD update its effect has opposite signs. The claim is existential and permits the dataset size to grow with the history.

Use fₛ(x) = σ(sx) and F(s,u) = (fₛ₊ᵤ + fₛ₋ᵤ)/2, where σ is the logistic sigmoid. The readout is fixed. GD acts in (s,u) coordinates. On u = 0 write

    g(s) = ⟨fₛ − y,f′ₛ⟩
    K(s) = ⟨fₛ − y,f″ₛ⟩
    Lᵤ = Lₛᵤ = 0,    Lᵤᵤ = K(s),    Lₛₛ = ‖f′ₛ‖² + K(s).

Exchange symmetry keeps GD on this line. A split u = ε followed by one update has endpoint curvature

    C = K(s₁) [1 − η K(s₀)]² − η g(s₁) K′(s₀),    s₁ = s₀ − η g(s₀).

This follows by differentiating both coordinates of the update at ε = 0. Both signs of the split give the same loss here.

**Construction.** Set η = 1, s₀ = 1. With T earlier updates there are m = T+2 observed nodes including the decision and endpoint. Choose n = 3m+1 positive inputs so the vectors f₁ and its derivatives through order 3m are independent. Such a choice exists because, as functions of x > 0, the order-zero function tends to 1 and the remaining derivatives have leading terms proportional to xʲ exp(−x) with distinct j. These functions are linearly independent, so evaluation at some n distinct points gives full rank.

Choose y₀ = f₁ − r with r in the span of f′₁ and f″₁ so that g(1) = δ and K(1) = k. Invert their two-by-two Gram matrix. For small δ and k the labels lie inside (0,1). At δ = k = 0 put M = ‖f′₁‖² and A = ⟨f′₁,f″₁⟩. We have 0 < M < 1 since xσ′(x) ≤ x exp(−x), and A < 0. The first-order expansion is

    g(1−δ) = (1−M)δ + o(‖(δ,k)‖)
    K(1−δ) = k − Aδ + o(‖(δ,k)‖)
    C = k − (2−M)Aδ + o(‖(δ,k)‖).

Since ∂C/∂k = 1 at the origin, the implicit function theorem gives k(δ) < 0 making C = 0 for small positive δ. The scalar update map has positive derivative near 1 and a local inverse. Iterating the inverse a fixed T times supplies distinct earlier nodes near 1. Indeed the map is increasing there, the decision moves strictly downward, and each preceding inverse iterate must be larger.

For these m nodes take the span of fₛ, f′ₛ and f″ₛ. The extra vector f‴₁ is independent of this span for sufficiently small positive δ. To see this, form vector-valued Hermite divided differences with each node repeated three times and 1 repeated once more. For distinct nodes the change of basis to the derivative data is invertible. As the nodes merge at 1 the divided differences converge to the independent derivatives at 1 divided by their factorials.

Choose a unit vector z perpendicular to the span with ⟨z,f‴₁⟩ nonzero. Since y₀ lies in the span, y₊ = y₀ + αz and y₋ = y₀ − αz have equal norms. Small α keeps both inside (0,1). All observed losses, gradients and full Hessians agree for these targets. K′(1) changes by ∓α⟨z,f‴₁⟩. Since g(1−δ) is nonzero, the endpoint coefficients have opposite signs, while both immediate coefficients equal the negative k(δ). Smoothness and evenness ensure the signs persist at sufficiently small finite radii.

**Numerical check.** The separate nine-input example in [witness.py](../../src/curvature/witness.py) uses η = 20 and no earlier prefix. At 90-digit precision the two tasks match to better than 10⁻⁶⁰ on the reported baseline quantities. Both immediate coefficients are about −0.0205323. The delayed coefficients are about ±1.517 × 10⁻⁶. At radius 0.001 both immediate loss changes are about −10⁻⁸ and the endpoint differences have opposite signs on the order of 10⁻¹². The program checks actual perturbed updates separately from the derivative formula.

**Limits.** The effect can shrink very rapidly with history length. The intentionally balanced construction does not provide a constant lower bound, a result about arbitrary natural starts, or a practical algorithm. The targets differ. A trainer who can inspect labels or run off-path checks is outside this restricted observation model.
