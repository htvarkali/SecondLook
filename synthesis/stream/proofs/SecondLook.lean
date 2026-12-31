import Std

/-!
# Finite certificates for SecondLook
Lean 4.24.0, standard library only. Inspection uses exact rationals. Bidding uses ordered rings.
Lists give arbitrary finite enumerations. A policy is a finite mixture of binary
inspection trees. True denotes a miss. See README.md for theorem boundaries.
-/

namespace SecondLook

variable {I B D Ω : Type}

def total (xs : List I) (f : I → Rat) : Rat :=
  match xs with
  | [] => 0
  | i :: is => f i + total is f

section Sums

theorem congrTotal {xs : List I} {f g : I → Rat} (e : ∀ i ∈ xs, f i = g i) :
    total xs f = total xs g := by
  induction xs with
  | nil => rfl
  | cons i is ih =>
    rw [total, total, e i (by simp), ih (fun j hj => e j (by simp [hj]))]

theorem sumZero {xs : List I} {f : I → Rat} (e : ∀ i ∈ xs, f i = 0) :
    total xs f = 0 := by
  induction xs with
  | nil => rfl
  | cons i is ih =>
    rw [total, e i (by simp), ih (fun j hj => e j (by simp [hj])), Rat.zero_add]

theorem sumMono {xs : List I} {f g : I → Rat} (e : ∀ i ∈ xs, f i ≤ g i) :
    total xs f ≤ total xs g := by
  induction xs with
  | nil => exact Rat.le_refl
  | cons i is ih =>
    have a := e i (by simp)
    have b := ih (fun j hj => e j (by simp [hj]))
    rw [total, total]
    grind

theorem sumNN {xs : List I} {f : I → Rat} (e : ∀ i ∈ xs, 0 ≤ f i) :
    0 ≤ total xs f := by
  induction xs with
  | nil => exact Rat.le_refl
  | cons i is ih =>
    exact Rat.add_nonneg (e i (by simp)) (ih (fun j hj => e j (by simp [hj])))

theorem sumStrict {xs : List I} {f : I → Rat} (n : xs ≠ [])
    (e : ∀ i ∈ xs, 0 < f i) : 0 < total xs f := by
  cases xs with
  | nil => contradiction
  | cons i is =>
    have a := e i (by simp)
    have b := sumNN (xs := is) (f := f) (fun j hj => Rat.le_of_lt (e j (by simp [hj])))
    rw [total]
    grind

theorem saturated {xs : List I} {f g : I → Rat} (e : ∀ i ∈ xs, f i ≤ g i)
    (h : total xs g ≤ total xs f) : ∀ i ∈ xs, f i = g i := by
  induction xs with
  | nil => simp
  | cons i is ih =>
    have a := e i (by simp)
    have t : ∀ j ∈ is, f j ≤ g j := fun j hj => e j (by simp [hj])
    have b := sumMono t
    rw [total, total] at h
    intro j hj
    rcases List.mem_cons.mp hj with rfl | hv
    · grind
    · exact ih t (by grind) j hv

theorem sumAdd (xs : List I) (f g : I → Rat) :
    total xs (fun i => f i + g i) = total xs f + total xs g := by
  induction xs with
  | nil => simp only [total]; grind
  | cons i is ih => simp only [total, ih]; grind

theorem sumSub (xs : List I) (f g : I → Rat) :
    total xs (fun i => f i - g i) = total xs f - total xs g := by
  induction xs with
  | nil => simp only [total]; grind
  | cons i is ih => simp only [total, ih]; grind

theorem scale (xs : List I) (c : Rat) (f : I → Rat) :
    total xs (fun i => c * f i) = c * total xs f := by
  induction xs with
  | nil => simp [total]
  | cons i is ih => simp only [total, ih, Rat.mul_add]

theorem swap (xs : List I) (ys : List D) (f : I → D → Rat) :
    total xs (fun i => total ys (f i)) = total ys (fun j => total xs (fun i => f i j)) := by
  induction xs with
  | nil => simp only [total]; exact (sumZero (by simp)).symm
  | cons i is ih => simp only [total, ih]; rw [sumAdd]

theorem single (xs : List I) (nd : xs.Nodup) (x : I) (c : Rat) (hc : 0 ≤ c)
    (f : I → Rat) (cap : ∀ i ∈ xs, f i ≤ c) (off : ∀ i ∈ xs, i ≠ x → f i = 0) :
    total xs f ≤ c := by
  induction xs with
  | nil => exact hc
  | cons i is ih =>
    obtain ⟨hn, ht⟩ := List.nodup_cons.mp nd
    rw [total]
    by_cases e : i = x
    · have z := sumZero (xs := is) (f := f) (fun j hj =>
        off j (by simp [hj]) (by intro he; apply hn; rw [e, ← he]; exact hj))
      rw [z, Rat.add_zero]
      exact cap i (by simp)
    · rw [off i (by simp) e, Rat.zero_add]
      exact ih ht (fun j hj => cap j (by simp [hj])) (fun j hj => off j (by simp [hj]))

end Sums

/-- A fixed-coin decision tree. The leaf label encodes the complement of the
observed certificate. A query goes left on a hit, right on a miss. -/
inductive Tree (I B : Type) where
  | done : B → Tree I B
  | ask : I → Tree I B → Tree I B → Tree I B

section Inspection
variable [DecidableEq I]

def run (xs : List I) : Tree I B → B
  | .done b => b
  | .ask i l r => if i ∈ xs then run xs r else run xs l

def skipped (xs : List I) (j : I) : Tree I B → Bool
  | .done _ => true
  | .ask i l r => if i = j then false else
      if i ∈ xs then skipped xs j r else skipped xs j l

/-- Changing a skipped miss into a hit preserves the leaf, even for adaptive trees. -/
theorem replay {xs ys : List I} {i : I} (edge : xs.Perm (i :: ys)) (t : Tree I B)
    (h : skipped xs i t = true) : run ys t = run xs t := by
  induction t with
  | done => rfl
  | ask j l r il ir =>
    have ne : j ≠ i := by intro e; simp [skipped, e] at h
    have m : j ∈ xs ↔ j ∈ ys := edge.mem_iff.trans (by simp [ne])
    simp only [skipped, if_neg ne] at h
    simp only [run, m]
    by_cases y : j ∈ ys
    · rw [if_pos (m.mpr y)] at h
      rw [if_pos y, if_pos y, ir h]
    · rw [if_neg (fun z => y (m.mp z))] at h
      rw [if_neg y, if_neg y, il h]
end Inspection

/-- The edge matrix has one entry per dropped miss in each column. -/
structure Panel (I B D : Type) where
  bases : List B
  lower : List D
  upperSet : B → List I
  lowerSet : D → List I
  edge : D → B → Option I
  distinct : bases.Nodup
  coverage : ∀ b ∈ bases, (lower.filterMap (fun d => edge d b)).Perm (upperSet b)
  deletion : ∀ d ∈ lower, ∀ b ∈ bases, ∀ i, edge d b = some i →
    (upperSet b).Perm (i :: lowerSet d)
  price : I → Rat
  positive : ∀ i, 0 < price i

def mass (price : I → Rat) : List I → Rat
  | [] => 1
  | i :: is => (price i)⁻¹ * mass price is

theorem massPos (price : I → Rat) (hp : ∀ i, 0 < price i) (xs : List I) :
    0 < mass price xs := by
  induction xs with
  | nil => change (0 : Rat) < 1; decide
  | cons i is ih => exact Rat.mul_pos (Rat.inv_pos.mpr (hp i)) ih

theorem permMass {xs ys : List I} (e : xs.Perm ys) (price : I → Rat) :
    mass price xs = mass price ys := by
  induction e with
  | nil => rfl
  | cons i _ ih => simp only [mass, ih]
  | swap => simp only [mass]; grind
  | trans _ _ a b => exact a.trans b

theorem permSum {xs ys : List I} (e : xs.Perm ys) (f : I → Rat) :
    total xs f = total ys f := by
  induction e with
  | nil => rfl
  | cons i _ ih => simp only [total, ih]
  | swap => simp only [total]; grind
  | trans _ _ a b => exact a.trans b

namespace Panel

variable (P : Panel I B D)

def u (b : B) := mass P.price (P.upperSet b)
def v (d : D) := mass P.price (P.lowerSet d)
def U := total P.bases P.u
def V := total P.lower P.v

theorem up (b : B) : 0 < P.u b := massPos _ P.positive _
theorem vp (d : D) : 0 < P.v d := massPos _ P.positive _
variable [DecidableEq I]

/-- Price of one uninspected miss. The certificate condition makes this
the only kind of uninspected item on an exact placement. -/
def saved (t : Tree I B) (b : B) (i : I) : Rat :=
  if skipped (P.upperSet b) i t then P.price i else 0

def pay (t : Tree I B) (d : D) (b : B) : Rat :=
  match P.edge d b with
  | none => 0
  | some i => P.u b * P.saved t b i

def correct (t : Tree I B) := ∀ b ∈ P.bases, run (P.upperSet b) t = b

theorem payNN (t : Tree I B) (d : D) (b : B) : 0 ≤ P.pay t d b := by
  unfold pay
  cases P.edge d b with
  | none => exact Rat.le_refl
  | some i =>
    apply Rat.mul_nonneg (Rat.le_of_lt (P.up b))
    unfold saved
    split
    · exact Rat.le_of_lt (P.positive i)
    · exact Rat.le_refl

theorem charge (t : Tree I B) (ok : P.correct t) (d : D) (hd : d ∈ P.lower)
    (b : B) (hb : b ∈ P.bases) :
    P.pay t d b = 0 ∨ (P.pay t d b = P.v d ∧ run (P.lowerSet d) t = b) := by
  unfold pay
  cases e : P.edge d b with
  | none => exact Or.inl rfl
  | some i =>
    have del := P.deletion d hd b hb i e
    simp only [saved]
    by_cases h : skipped (P.upperSet b) i t = true
    · rw [if_pos h]
      refine Or.inr ⟨?_, (replay del t h).trans (ok b hb)⟩
      have hp := P.positive i
      have inv := Rat.inv_mul_cancel (P.price i) (by grind)
      unfold u v
      rw [permMass del, mass]
      grind
    · rw [if_neg h, Rat.mul_zero]
      exact Or.inl rfl

theorem row (t : Tree I B) (ok : P.correct t) (d : D) (hd : d ∈ P.lower) :
    total P.bases (P.pay t d) ≤ P.v d := by
  have nn := Rat.le_of_lt (P.vp d)
  apply single _ P.distinct (run (P.lowerSet d) t) _ nn
  · intro b hb
    rcases P.charge t ok d hd b hb with z | ⟨e, _⟩
    · rw [z]; exact nn
    · rw [e]; exact Rat.le_refl
  · intro b hb ne
    exact (P.charge t ok d hd b hb).resolve_right (fun e => ne e.2.symm)

theorem column (t : Tree I B) (b : B) (hb : b ∈ P.bases) :
    total P.lower (fun d => P.pay t d b) = P.u b * total (P.upperSet b) (P.saved t b) := by
  rw [← permSum (P.coverage b hb)]
  generalize P.lower = ds
  induction ds with
  | nil => simp only [total, List.filterMap_nil, Rat.mul_zero]
  | cons d ds ih =>
    rw [total, ih, List.filterMap_cons]
    unfold pay
    cases P.edge d b <;> simp only [total, Rat.zero_add, Rat.mul_add]

/-- Each seed fixes all random choices before inspection begins. -/
structure Policy (Ω : Type) where
  seeds : List Ω
  prob : Ω → Rat
  nonneg : ∀ k ∈ seeds, 0 ≤ prob k
  norm : total seeds prob = 1
  tree : Ω → Tree I B
  valid : ∀ k ∈ seeds, P.correct (tree k)

variable (A : P.Policy Ω)

def transfer (d : D) (b : B) :=
  total A.seeds (fun k => A.prob k * P.pay (A.tree k) d b)

def saving (b : B) :=
  total A.seeds (fun k => A.prob k * total (P.upperSet b) (P.saved (A.tree k) b))

theorem transferNN (d : D) (b : B) : 0 ≤ P.transfer A d b :=
  sumNN (fun k hk => Rat.mul_nonneg (A.nonneg k hk) (P.payNN _ d b))

theorem transferRow (d : D) (hd : d ∈ P.lower) :
    total P.bases (P.transfer A d) ≤ P.v d := by
  unfold transfer
  rw [swap]
  have e : total A.seeds (fun k => P.v d * A.prob k) = P.v d := by
    rw [scale, A.norm, Rat.mul_one]
  apply Rat.le_trans (b := total A.seeds (fun k => P.v d * A.prob k))
  · apply sumMono
    intro k hk
    rw [scale, Rat.mul_comm (P.v d)]
    exact Rat.mul_le_mul_of_nonneg_left (P.row _ (A.valid k hk) d hd) (A.nonneg k hk)
  · rw [e]; exact Rat.le_refl

theorem transferCol (b : B) (hb : b ∈ P.bases) :
    total P.lower (fun d => P.transfer A d b) = P.u b * P.saving A b := by
  unfold transfer saving
  rw [swap, ← scale]
  apply congrTotal
  intro k _
  rw [scale, P.column _ b hb]
  grind

/-- Unnormalized column demand under a guaranteed saving. -/
theorem demand (z : Rat) (h : ∀ b ∈ P.bases, z ≤ P.saving A b) (b : B) (hb : b ∈ P.bases) :
    z * P.u b ≤ total P.lower (fun d => P.transfer A d b) := by
  rw [P.transferCol A b hb, Rat.mul_comm z]
  exact Rat.mul_le_mul_of_nonneg_left (h b hb) (Rat.le_of_lt (P.up b))

omit [DecidableEq I] in
theorem upperPos (nb : P.bases ≠ []) : 0 < P.U := sumStrict nb (fun b _ => P.up b)
omit [DecidableEq I] in
theorem lowerPos (nd : P.lower ≠ []) : 0 < P.V := sumStrict nd (fun d _ => P.vp d)

/-- Any guaranteed saving on the listed bases is bounded by shadow mass / base mass. -/
theorem shadow (nb : P.bases ≠ []) (z : Rat) (h : ∀ b ∈ P.bases, z ≤ P.saving A b) :
    z ≤ P.V / P.U := by
  have hp := P.upperPos nb
  apply Rat.le_of_mul_le_mul_right _ hp
  rw [Rat.div_mul_cancel (by grind)]
  change z * total P.bases P.u ≤ total P.lower P.v
  rw [← scale]
  apply Rat.le_trans (sumMono (P.demand A z h))
  rw [← swap]
  exact sumMono (P.transferRow A)

def joint (d : D) (b : B) := P.V⁻¹ * P.transfer A d b

def upperLaw (b : B) := P.U⁻¹ * P.u b
def lowerLaw (d : D) := P.V⁻¹ * P.v d

structure Coupling (J : D → B → Rat) : Prop where
  nn : ∀ d ∈ P.lower, ∀ b ∈ P.bases, 0 ≤ J d b
  support : ∀ d ∈ P.lower, ∀ b ∈ P.bases, J d b ≠ 0 → ∃ i, (P.upperSet b).Perm (i :: P.lowerSet d)
  rows : ∀ d ∈ P.lower, total P.bases (J d) = P.lowerLaw d
  cols : ∀ b ∈ P.bases, total P.lower (fun d => J d b) = P.upperLaw b
  norm : total P.lower (fun d => total P.bases (J d)) = 1

/-- At the shadow bound, all row and column inequalities saturate. -/
theorem optimalCoupling (nb : P.bases ≠ []) (nd : P.lower ≠ [])
    (h : ∀ b ∈ P.bases, P.V / P.U ≤ P.saving A b) : P.Coupling (P.joint A) := by
  have hp := P.upperPos nb
  have hq := P.lowerPos nd
  have inv := Rat.inv_mul_cancel P.V (by grind)
  have low := sumMono (P.demand A _ h)
  rw [scale, ← swap] at low
  change P.V / P.U * P.U ≤ _ at low
  rw [Rat.div_mul_cancel (by grind)] at low
  have high := sumMono (P.transferRow A)
  have rows := saturated (P.transferRow A) low
  have cols := saturated (P.demand A _ h) (by
    rw [← swap, scale]
    change _ ≤ P.V / P.U * P.U
    rw [Rat.div_mul_cancel (by grind)]
    exact high)
  have r : ∀ d ∈ P.lower, total P.bases (P.joint A d) = P.lowerLaw d := by
    intro d hd
    unfold joint lowerLaw
    rw [scale, rows d hd]
  refine ⟨?_, ?_, r, ?_, ?_⟩
  · intro d _ b _
    exact Rat.mul_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr hq)) (P.transferNN A d b)
  · intro d hd b hb ne
    cases e : P.edge d b with
    | some i => exact ⟨i, P.deletion d hd b hb i e⟩
    | none =>
      exfalso
      apply ne
      have z : P.transfer A d b = 0 := sumZero (by intros; simp [pay, e])
      rw [joint, z, Rat.mul_zero]
  · intro b hb
    unfold joint upperLaw
    rw [scale, ← cols b hb, Rat.div_def]
    grind
  · rw [congrTotal r]
    unfold lowerLaw
    rw [scale]
    exact inv

/-- Any deletion-supported coupling forces every inclusion marginal to be monotone. -/
theorem marginals {J : D → B → Rat} (c : P.Coupling J) (i : I) :
    total P.lower (fun d => if i ∈ P.lowerSet d then P.lowerLaw d else 0) ≤
    total P.bases (fun b => if i ∈ P.upperSet b then P.upperLaw b else 0) := by
  let l (d : D) (b : B) := if i ∈ P.lowerSet d then J d b else 0
  let u (d : D) (b : B) := if i ∈ P.upperSet b then J d b else 0
  have rowL : ∀ d ∈ P.lower, (if i ∈ P.lowerSet d then P.lowerLaw d else 0) =
      total P.bases (l d) := by
    intro d hd
    by_cases e : i ∈ P.lowerSet d
    · simp only [l, if_pos e, c.rows d hd]
    · simp only [l, if_neg e]
      exact (sumZero (by simp)).symm
  have colU : ∀ b ∈ P.bases, (if i ∈ P.upperSet b then P.upperLaw b else 0) =
      total P.lower (fun d => u d b) := by
    intro b hb
    by_cases e : i ∈ P.upperSet b
    · simp only [u, if_pos e, c.cols b hb]
    · simp only [u, if_neg e]
      exact (sumZero (by simp)).symm
  rw [congrTotal rowL, congrTotal colU, ← swap P.lower P.bases u]
  apply sumMono
  intro d hd
  apply sumMono
  intro b hb
  by_cases z : J d b = 0
  · simp only [l, u, z, ite_self]; exact Rat.le_refl
  obtain ⟨k, del⟩ := c.support d hd b hb z
  have mem : i ∈ P.lowerSet d → i ∈ P.upperSet b :=
    fun e => del.mem_iff.mpr (List.mem_cons.mpr (Or.inr e))
  have nn := c.nn d hd b hb
  unfold l u
  split <;> split <;> grind

theorem optimalMarginals (nb : P.bases ≠ []) (nd : P.lower ≠ [])
    (h : ∀ b ∈ P.bases, P.V / P.U ≤ P.saving A b) (i : I) :
    total P.lower (fun d => if i ∈ P.lowerSet d then P.lowerLaw d else 0) ≤
    total P.bases (fun b => if i ∈ P.upperSet b then P.upperLaw b else 0) :=
  P.marginals (P.optimalCoupling A nb nd h) i

end Panel

namespace Marginal

/-- Clearing denominators in two ratios with affine coefficients gives a quadratic.
This rational argument replaces the two limits at zero and infinity. -/
theorem endpoint {a b c : Rat} (h : ∀ t : Rat, 0 < t → 0 ≤ a + b*t + c*t*t) : 0 ≤ a := by
  by_cases ha : 0 ≤ a
  · exact ha
  let B : Rat := if 0 ≤ b then b else 0
  let C : Rat := if 0 ≤ c then c else 0
  have hb : b ≤ B ∧ 0 ≤ B := by unfold B; split <;> grind
  have hc : c ≤ C ∧ 0 ≤ C := by unfold C; split <;> grind
  let d := 1 - a + B + C
  have hp : 0 < d := by unfold d; grind
  let t := -a / d
  have t0 : 0 < t := Rat.mul_pos (by grind) (Rat.inv_pos.mpr hp)
  have t1 : t < 1 := by
    apply (Rat.div_lt_iff hp).mpr
    unfold d
    grind
  have td : t*d = -a := Rat.div_mul_cancel (by grind)
  have bt := Rat.mul_le_mul_of_nonneg_right hb.1 (Rat.le_of_lt t0)
  have ctt := Rat.mul_le_mul_of_nonneg_right hc.1 (Rat.mul_nonneg (Rat.le_of_lt t0) (Rat.le_of_lt t0))
  have tt := Rat.mul_le_mul_of_nonneg_left (Rat.le_of_lt t1) (Rat.le_of_lt t0)
  have ct := Rat.mul_le_mul_of_nonneg_left tt hc.2
  have neg := Rat.mul_pos t0 (show 0 < 1 - a by grind)
  have pos := h t t0
  rw [← Rat.mul_assoc, ← Rat.mul_assoc] at ctt
  rw [Rat.mul_one, ← Rat.mul_assoc] at ct
  have e : a + B*t + C*t = -(t*(1-a)) := by unfold d at td; grind
  grind

theorem endpoints {a b c : Rat} (h : ∀ t : Rat, 0 < t → 0 ≤ a + b*t + c*t*t) :
    0 ≤ a ∧ 0 ≤ c := by
  refine ⟨endpoint h, endpoint (b := b) (c := a) ?_⟩
  intro t ht
  have inv := Rat.inv_mul_cancel t (by grind)
  have p := Rat.mul_nonneg (h t⁻¹ (Rat.inv_pos.mpr ht)) (Rat.le_of_lt (Rat.mul_pos ht ht))
  have e : (a + b*t⁻¹ + c*t⁻¹*t⁻¹)*(t*t) = c + b*t + a*t*t := by grind
  rw [← e]
  exact p

/-- Marginal domination for every positive weight of one distinguished item
forces the cross-multiplied deletion and contraction inequalities. Capitals
are layer masses, lowercase the parts also containing a second item. -/
theorem minors {U V W X u v w x : Rat}
    (h : ∀ t : Rat, 0 < t → (w + t*x)*(U + t*V) ≤ (u + t*v)*(W + t*X)) :
    w*U ≤ u*W ∧ x*V ≤ v*X := by
  have e : ∀ t : Rat, 0 < t →
      0 ≤ (u*W - w*U) + (u*X + v*W - w*V - x*U)*t + (v*X - x*V)*t*t := by
    intro t ht
    have a := h t ht
    have eq : (u*W - w*U) + (u*X + v*W - w*V - x*U)*t + (v*X - x*V)*t*t =
      (u + t*v)*(W + t*X) - (w + t*x)*(U + t*V) := by grind
    rw [eq]
    grind
  have r := endpoints e
  grind

/-- With q = Pr(f), the joint probability of membership of f and i is q*s,
and the marginal of i is the mixture of the two layer marginals. -/
theorem freeExtension (q p s : Rat) (hq : 0 < q) (hq1 : q < 1) :
    q*s ≤ q*((1-q)*p + q*s) ↔ s ≤ p := by
  have pos := Rat.mul_pos hq (show 0 < 1-q by grind)
  have diff : q*((1-q)*p + q*s) - q*s = q*(1-q)*p - q*(1-q)*s := by grind
  constructor
  · intro h
    apply Rat.le_of_mul_le_mul_left _ pos
    grind
  · intro h
    have r := Rat.mul_le_mul_of_nonneg_left h (Rat.le_of_lt pos)
    grind

end Marginal

namespace Laminar

def pairSum (xs : List I) (f : I → I → Rat) :=
  total xs (fun i => total xs (f i))

theorem factors (xs : List I) (f g : I → Rat) :
    pairSum xs (fun i j => f i * g j) = total xs f * total xs g := by
  unfold pairSum
  have e : ∀ i ∈ xs, total xs (fun j => f i * g j) = total xs g * f i := by
    intro i _
    rw [scale, Rat.mul_comm]
  rw [congrTotal e, scale, Rat.mul_comm]

theorem pairSub (xs : List I) (f g : I → I → Rat) :
    pairSum xs (fun i j => f i j - g i j) = pairSum xs f - pairSum xs g := by
  unfold pairSum
  simp only [sumSub]

theorem pairAdd (xs : List I) (f g : I → I → Rat) :
    pairSum xs (fun i j => f i j + g i j) = pairSum xs f + pairSum xs g := by
  unfold pairSum
  simp only [sumAdd]

/-- The likelihood-ratio step propagating child inclusion to its parent.
No positivity on the common support is required: the cross-product inequalities
also cover the endpoints where a child size has zero probability. -/
theorem propagate (sizes : List Nat) (l u h : Nat → Rat)
    (ln : total sizes l = 1) (un : total sizes u = 1)
    (lr : ∀ a ∈ sizes, ∀ b ∈ sizes, b < a → u b * l a ≤ u a * l b)
    (mono : ∀ a ∈ sizes, ∀ b ∈ sizes, b < a → h b ≤ h a) :
    total sizes (fun a => l a * h a) ≤ total sizes (fun a => u a * h a) := by
  have nn : 0 ≤ pairSum sizes (fun a b =>
      ((u a * h a) * l b + l a * (u b * h b)) -
      (u a * (l b * h b) + (l a * h a) * u b)) := by
    apply sumNN
    intro a ha
    apply sumNN
    intro b hb
    rcases Nat.lt_trichotomy a b with e | e | e
    · have c := lr b hb a ha e
      have d := mono b hb a ha e
      have v := Rat.mul_nonneg (show 0 ≤ u b * l a - u a * l b by grind)
        (show 0 ≤ h b - h a by grind)
      have eq : (u b * l a - u a * l b) * (h b - h a) =
          ((u a * h a) * l b + l a * (u b * h b)) -
          (u a * (l b * h b) + (l a * h a) * u b) := by grind
      rw [eq] at v
      exact v
    · subst a
      grind
    · have c := lr a ha b hb e
      have d := mono a ha b hb e
      have v := Rat.mul_nonneg (show 0 ≤ u a * l b - u b * l a by grind)
        (show 0 ≤ h a - h b by grind)
      have eq : (u a * l b - u b * l a) * (h a - h b) =
          ((u a * h a) * l b + l a * (u b * h b)) -
          (u a * (l b * h b) + (l a * h a) * u b) := by grind
      rw [eq] at v
      exact v
  rw [pairSub, pairAdd, pairAdd, factors, factors, factors, factors, ln, un,
      Rat.mul_one, Rat.one_mul, Rat.mul_one, Rat.one_mul] at nn
  grind

end Laminar

namespace Equalizer

def hit (H p s : Rat) := H * (1 - s) / (1 - p)
def miss (H p s : Rat) := H * s / p
def gap (H p s : Rat) := hit H p s - miss H p s

theorem splitRatios {H p s : Rat} (p0 : 0 < p) (p1 : p < 1) :
    hit H p s = H + p * gap H p s ∧
    p * (1-p) * gap H p s = H * (p-s) := by
  have a : hit H p s * (1-p) = H * (1-s) := Rat.div_mul_cancel (by grind)
  have b : miss H p s * p = H * s := Rat.div_mul_cancel (by grind)
  unfold gap
  constructor
  · grind
  · calc
      _ = p * (hit H p s * (1-p)) - (1-p) * (miss H p s * p) := by grind
      _ = _ := by rw [a, b]; grind

theorem gapNN {H p s : Rat} (hp : 0 ≤ H) (p0 : 0 < p) (p1 : p < 1) (mon : s ≤ p) :
    0 ≤ gap H p s := by
  have t := Rat.mul_pos p0 (show 0 < 1-p by grind)
  apply Rat.le_of_mul_le_mul_left _ t
  rw [Rat.mul_zero, (splitRatios p0 p1).2]
  exact Rat.mul_nonneg hp (by grind)

theorem flat {H p s : Rat} (p0 : 0 < p) (p1 : p < 1) (z : gap H p s = 0) :
    hit H p s = H ∧ miss H p s = H := by
  have a := (splitRatios (H := H) (s := s) p0 p1).1
  rw [z, Rat.mul_zero, Rat.add_zero] at a
  unfold gap at z
  grind

/-- The selected child value on a fixed placement. -/
def child (H p s : Rat) (bit : Bool) := if bit then miss H p s else hit H p s

def bitValue (bit : Bool) : Rat := if bit then 1 else 0

theorem childFormula {H p s : Rat} (p0 : 0 < p) (p1 : p < 1) (bit : Bool) :
    child H p s bit = H + (p - bitValue bit) * gap H p s := by
  have a := (splitRatios (H := H) (s := s) p0 p1).1
  unfold gap at *
  cases bit <;> simp only [child, bitValue, Bool.false_eq_true, ↓reduceIte] <;> grind

def W (xs : List I) (H : Rat) (p s : I → Rat) :=
  total xs (fun i => (gap H (p i) (s i))⁻¹)

def probability (xs : List I) (H : Rat) (p s : I → Rat) (i : I) :=
  (W xs H p s)⁻¹ * (gap H (p i) (s i))⁻¹

variable (xs : List I) (H : Rat) (p s : I → Rat)

theorem wPos (n : xs ≠ []) (g : ∀ i ∈ xs, 0 < gap H (p i) (s i)) :
    0 < W xs H p s :=
  sumStrict n (fun i hi => Rat.inv_pos.mpr (g i hi))

theorem probPos (n : xs ≠ []) (g : ∀ i ∈ xs, 0 < gap H (p i) (s i)) :
    ∀ i ∈ xs, 0 < probability xs H p s i :=
  fun i hi => Rat.mul_pos (Rat.inv_pos.mpr (wPos xs H p s n g)) (Rat.inv_pos.mpr (g i hi))

theorem probNorm (n : xs ≠ []) (g : ∀ i ∈ xs, 0 < gap H (p i) (s i)) :
    total xs (probability xs H p s) = 1 := by
  have w := wPos xs H p s n g
  unfold probability
  rw [scale]
  exact Rat.inv_mul_cancel (W xs H p s) (by grind)

/-- Pointwise equalization for a fixed adversary. No independence of the bits is used. -/
theorem expectation (n : xs ≠ []) (p0 : ∀ i ∈ xs, 0 < p i) (p1 : ∀ i ∈ xs, p i < 1)
    (g : ∀ i ∈ xs, 0 < gap H (p i) (s i)) (bits : I → Bool) :
    total xs (fun i => probability xs H p s i * child H (p i) (s i) (bits i)) =
    H + (W xs H p s)⁻¹ * (total xs p - total xs (fun i => bitValue (bits i))) := by
  have e : ∀ i ∈ xs, probability xs H p s i * child H (p i) (s i) (bits i) =
      H * probability xs H p s i + (W xs H p s)⁻¹ * (p i - bitValue (bits i)) := by
    intro i hi
    have t := g i hi
    have inv := Rat.inv_mul_cancel (gap H (p i) (s i)) (by grind)
    rw [childFormula (p0 i hi) (p1 i hi)]
    unfold probability
    grind
  rw [congrTotal e, sumAdd, scale, scale, sumSub, probNorm xs H p s n g, Rat.mul_one]

theorem guarantee (n : xs ≠ []) (p0 : ∀ i ∈ xs, 0 < p i) (p1 : ∀ i ∈ xs, p i < 1)
    (g : ∀ i ∈ xs, 0 < gap H (p i) (s i)) (bits : I → Bool)
    (r : Rat) (rank : total xs p = r) (feasible : total xs (fun i => bitValue (bits i)) ≤ r)
    (residual : I → Rat) (inductionHyp : ∀ i ∈ xs, child H (p i) (s i) (bits i) ≤ residual i) :
    H + (W xs H p s)⁻¹ * (r - total xs (fun i => bitValue (bits i))) ≤
    total xs (fun i => probability xs H p s i * residual i) ∧
    H ≤ total xs (fun i => probability xs H p s i * residual i) := by
  have e := expectation xs H p s n p0 p1 g bits
  rw [rank] at e
  have first : H + (W xs H p s)⁻¹ * (r - total xs (fun i => bitValue (bits i))) ≤
      total xs (fun i => probability xs H p s i * residual i) := by
    rw [← e]
    exact sumMono (fun i hi => Rat.mul_le_mul_of_nonneg_left (inductionHyp i hi)
      (Rat.le_of_lt (probPos xs H p s n g i hi)))
  have extra := Rat.mul_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr (wPos xs H p s n g)))
    (show 0 ≤ r - total xs (fun i => bitValue (bits i)) by grind)
  exact ⟨first, Rat.le_trans (by grind) first⟩


/-- Summing the inclusion marginals recovers the rank if every upper placement
has the same number of misses. -/
theorem rankSum {B : Type} (bs : List B) (law : B → Rat) (bits : B → I → Bool)
    (r : Rat) (norm : total bs law = 1)
    (exactSize : ∀ b ∈ bs, total xs (fun i => bitValue (bits b i)) = r) :
    total xs (fun i => total bs (fun b => law b * bitValue (bits b i))) = r := by
  rw [swap]
  have e : ∀ b ∈ bs, total xs (fun i => law b * bitValue (bits b i)) = r * law b := by
    intro b hb
    rw [scale, exactSize b hb, Rat.mul_comm]
  rw [congrTotal e, scale, norm, Rat.mul_one]

variable [DecidableEq I]

theorem pointMass (nd : xs.Nodup) (j : I) (hj : j ∈ xs) (f : I → Rat) :
    total xs (fun i => if i = j then f i else 0) = f j := by
  induction xs with
  | nil => simp at hj
  | cons i is ih =>
    obtain ⟨ne, ht⟩ := List.nodup_cons.mp nd
    rw [total]
    by_cases e : i = j
    · have z : total is (fun k => if k = j then f k else 0) = 0 := by
        apply sumZero
        intro k hk
        rw [if_neg (by intro h; apply ne; rw [e, ← h]; exact hk)]
      rw [z, if_pos e, Rat.add_zero, e]
    · rw [if_neg e, Rat.zero_add]
      exact ih ht ((List.mem_cons.mp hj).resolve_left (fun h => e h.symm))

/-- One distribution works for all fixed feasible placements. When a gap vanishes
we use a point mass, otherwise the distribution is the normalized inverse gap. -/
theorem oneStep (n : xs ≠ []) (nd : xs.Nodup) (hH : 0 ≤ H)
    (p0 : ∀ i ∈ xs, 0 < p i) (p1 : ∀ i ∈ xs, p i < 1) (mon : ∀ i ∈ xs, s i ≤ p i)
    (r : Rat) (rank : total xs p = r) :
    ∃ q : I → Rat, (∀ i ∈ xs, 0 ≤ q i) ∧ total xs q = 1 ∧
      ∀ bits : I → Bool, total xs (fun i => bitValue (bits i)) ≤ r →
        H ≤ total xs (fun i => q i * child H (p i) (s i) (bits i)) ∧
        (total xs (fun i => bitValue (bits i)) = r →
          total xs (fun i => q i * child H (p i) (s i) (bits i)) = H) := by
  by_cases z : ∃ i ∈ xs, gap H (p i) (s i) = 0
  · obtain ⟨j, hj, hz⟩ := z
    refine ⟨fun i => if i = j then 1 else 0, ?_, ?_, ?_⟩
    · intro i _
      change (0 : Rat) ≤ if i = j then 1 else 0
      split <;> decide
    · exact pointMass xs nd j hj (fun _ => 1)
    · intro bits _
      have e := flat (p0 j hj) (p1 j hj) hz
      have ev : total xs (fun i => (if i = j then 1 else 0) * child H (p i) (s i) (bits i)) = H := by
        have eq : ∀ i ∈ xs, (if i = j then 1 else 0) * child H (p i) (s i) (bits i) =
            (if i = j then child H (p i) (s i) (bits i) else 0) := by
          intro i _
          split <;> simp
        rw [congrTotal eq, pointMass xs nd j hj (fun i => child H (p i) (s i) (bits i))]
        unfold child
        split
        · exact e.2
        · exact e.1
      rw [ev]
      exact ⟨Rat.le_refl, fun _ => rfl⟩
  · have g : ∀ i ∈ xs, 0 < gap H (p i) (s i) := by
      intro i hi
      have nn := gapNN hH (p0 i hi) (p1 i hi) (mon i hi)
      have ne : gap H (p i) (s i) ≠ 0 := fun h => z ⟨i, hi, h⟩
      grind
    refine ⟨probability xs H p s, fun i hi => Rat.le_of_lt (probPos xs H p s n g i hi),
      probNorm xs H p s n g, ?_⟩
    intro bits feasible
    rw [expectation xs H p s n p0 p1 g, rank]
    have extra := Rat.mul_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr (wPos xs H p s n g)))
      (show 0 ≤ r - total xs (fun i => bitValue (bits i)) by grind)
    constructor
    · grind
    · intro exactSize
      rw [exactSize]
      grind

end Equalizer

namespace Universal

/-- Shifted log-convexity from the three coefficient identities.
In the derivative argument, w = 2v/(a-b) is the nonnegative variance term. -/
theorem logConvex (s a b c w A B C : Rat)
    (hs : 0 < s) (ha : b < a) (hb : 0 ≤ b) (hc : b ≤ c) (hw : 0 ≤ w)
    (first : A*s = a) (second : B*(s+1) = a-b) (third : C*(s+2) = a-2*b+w) :
    B < A ∧ (c+B)*(c+B) < (c+A)*(c+C) := by
  have s1 : 0 < s+1 := by grind
  have s2 : 0 < s+2 := by grind
  have m : 0 < a + s*b := by
    have t := Rat.mul_nonneg (Rat.le_of_lt hs) hb
    grind
  have d : 0 ≤ c-b := by grind
  have pos := Rat.mul_pos hs s2
  have sq := Rat.mul_pos s1 s1
  have D := Rat.mul_pos pos sq
  constructor
  · apply (Rat.mul_lt_mul_right (Rat.mul_pos hs s1)).mp
    have eq : A*(s*(s+1)) - B*(s*(s+1)) = a+s*b := by
      calc
        _ = (A*s)*(s+1) - (B*(s+1))*s := by grind
        _ = _ := by rw [first, second]; grind
    grind
  · have pa := Rat.mul_nonneg (Rat.le_of_lt hs) (Rat.le_trans hb hc)
    have z := Rat.mul_nonneg (show 0 ≤ c*s+a by rw [Rat.mul_comm]; grind) hw
    have z' := Rat.mul_nonneg z (Rat.le_of_lt sq)
    have k := Rat.mul_nonneg d (Rat.le_of_lt s1)
    have t := Rat.mul_pos m (show 0 < (a+s*b)+2*((c-b)*(s+1)) by grind)
    have eq : ((c+A)*(c+C)-(c+B)*(c+B)) * (s*(s+2)*((s+1)*(s+1))) =
        (a+s*b)*((a+s*b)+2*((c-b)*(s+1))) + ((c*s+a)*w)*((s+1)*(s+1)) := by
      calc
        _ = (c*s+A*s)*(c*(s+2)+C*(s+2))*((s+1)*(s+1)) -
            (c*(s+1)+B*(s+1))*(c*(s+1)+B*(s+1))*(s*(s+2)) := by grind
        _ = _ := by rw [first, second, third]; grind
    have p := (Rat.mul_pos_iff_of_pos_right (a := (c+A)*(c+C)-(c+B)*(c+B)) D).mp
      (by rw [eq]; grind)
    grind

theorem insertion (c prev curr : Rat) (hp : 0 < c + prev) (hc : 0 < c + curr)
    (decr : curr ≤ prev) :
    let p := (c + curr)/(c + prev)
    0 < p ∧ p ≤ 1 ∧ c + curr - c*p = p*prev := by
  have e : (c+curr)/(c+prev)*(c+prev) = c+curr := Rat.div_mul_cancel (by grind)
  refine ⟨Rat.mul_pos hc (Rat.inv_pos.mpr hp), ?_, ?_⟩
  · apply Rat.le_of_mul_le_mul_right _ hp
    rw [e, Rat.one_mul]
    grind
  · grind

theorem cumulative (c prev curr next : Rat) (hp : 0 < c + prev) (hc : 0 < c + curr)
    (logConv : (c+curr)*(c+curr) ≤ (c+prev)*(c+next)) :
    (c+curr)/(c+prev) ≤ (c+next)/(c+curr) := by
  apply Rat.le_of_mul_le_mul_right _ (Rat.mul_pos hp hc)
  rw [← Rat.mul_assoc, Rat.div_mul_cancel (by grind)]
  rw [Rat.mul_comm (c+prev) (c+curr), ← Rat.mul_assoc, Rat.div_mul_cancel (by grind),
    Rat.mul_comm (c+next)]
  exact logConv

end Universal

namespace Shared

def clip (z : Rat) : Rat := if 0 ≤ z then z else 0

theorem clipped (z : Rat) : 0 ≤ clip z ∧ z ≤ clip z := by
  unfold clip
  split <;> grind

def chooseLast (p l : I → Rat) (R t : Rat) (i : I) := R⁻¹ * (p i * clip (l i + t))

/-- Last-group rule for multiple slots, written with t = z/q.
Each exact placement supplies a list deficient of q distinct groups. The
inequality remains true as algebra even with repeated labels. -/
theorem compensation (groups : List I) (p l : I → Rat) (R q t : Rat)
    (rp : 0 < R) (pp : ∀ i ∈ groups, 0 < p i) (normal : total groups p = q)
    (root : total groups (fun i => p i * clip (l i + t)) = R) :
    let π := chooseLast p l R t
    let δ := R - total groups (fun i => p i * l i)
    (∀ i ∈ groups, 0 ≤ π i) ∧ total groups π = 1 ∧
    t*q ≤ δ ∧ (t*q = δ ↔ ∀ i ∈ groups, 0 ≤ l i + t) ∧
    ∀ deficient : List I, (∀ i ∈ deficient, i ∈ groups) →
      total deficient (fun _ => 1) = q →
      total deficient l + t*q ≤ total deficient (fun i => π i * (R / p i)) := by
  have eq : total groups (fun i => p i * (l i + t)) =
      total groups (fun i => p i * l i) + t*q := by
    have a : ∀ i ∈ groups, p i * (l i + t) = p i * l i + t * p i := by intros; grind
    rw [congrTotal a, sumAdd, scale, normal]
  have dom : ∀ i ∈ groups, p i * (l i + t) ≤ p i * clip (l i + t) :=
    fun i hi => Rat.mul_le_mul_of_nonneg_left (clipped _).2 (Rat.le_of_lt (pp i hi))
  have below := sumMono dom
  have inv := Rat.inv_mul_cancel R (by grind)
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro i hi
    exact Rat.mul_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr rp))
      (Rat.mul_nonneg (Rat.le_of_lt (pp i hi)) (clipped _).1)
  · unfold chooseLast
    rw [scale, root, inv]
  · grind
  · constructor
    · intro h i hi
      have sat := saturated dom (by grind) i hi
      exact Rat.le_of_mul_le_mul_left
        (show p i * 0 ≤ p i * (l i + t) by
          rw [sat]
          exact Rat.mul_le_mul_of_nonneg_left (clipped _).1 (Rat.le_of_lt (pp i hi)))
        (pp i hi)
    · intro h
      have same : ∀ i ∈ groups, p i * clip (l i + t) = p i * (l i + t) := by
        intro i hi
        rw [clip, if_pos (h i hi)]
      rw [congrTotal same, eq] at root
      grind
  · intro deficient valid len
    have c : total deficient (fun _ => t) = t*q := by
      have a := scale deficient t (fun _ => 1)
      simp only [Rat.mul_one, len] at a
      exact a
    rw [← c, ← sumAdd]
    apply sumMono
    intro i hi
    have pos := pp i (valid i hi)
    have invP := Rat.mul_inv_cancel (p i) (by grind)
    have pay : chooseLast p l R t i * (R / p i) = clip (l i + t) := by
      unfold chooseLast
      rw [Rat.div_def]
      grind
    rw [pay]
    exact (clipped _).2

/-- If the unclipped solution is feasible it also solves the clipped equation. -/
theorem balanced (groups : List I) (p l : I → Rat) (R q t : Rat)
    (normal : total groups p = q) (balance : ∀ i ∈ groups, 0 ≤ l i + t)
    (target : t*q = R - total groups (fun i => p i * l i)) :
    total groups (fun i => p i * clip (l i + t)) = R := by
  have e : ∀ i ∈ groups, p i * clip (l i + t) = p i * l i + t * p i := by
    intro i hi
    rw [clip, if_pos (balance i hi)]
    grind
  rw [congrTotal e, sumAdd, scale, normal]
  grind

/-- In the nontrivial exceptional-group case, mixing a first position and a
last position equalizes the two lower guarantees. A denotes 1/a_j. -/
theorem exceptional (R A D₀ D₁ : Rat) (rp : 0 < R) (ap : 0 < A)
    (order : D₁ < D₀) (bound : D₀-D₁ ≤ R+A) :
    let θ := (D₀-D₁)/(R+A)
    let p := R/(R+A)
    let δ := (1-p)*D₀+p*D₁
    0 < θ ∧ θ ≤ 1 ∧ (1-θ)*D₀+θ*(D₀-R) = δ ∧ (1-θ)*D₁+θ*(D₁+A) = δ := by
  have pos : 0 < R+A := by grind
  have ht : (D₀-D₁)/(R+A)*(R+A) = D₀-D₁ := Rat.div_mul_cancel (by grind)
  have eq : (D₀-D₁)/(R+A)*R = R/(R+A)*(D₀-D₁) := by
    rw [Rat.div_def, Rat.div_def]
    grind
  dsimp only
  refine ⟨Rat.mul_pos (by grind) (Rat.inv_pos.mpr pos), ?_, ?_, ?_⟩
  · apply Rat.le_of_mul_le_mul_right _ pos
    rw [ht, Rat.one_mul]
    exact bound
  · grind
  · grind

end Shared

namespace Bidding

open Lean.Grind
variable {R : Type} [CommRing R] [LE R] [LT R] [Std.IsLinearOrder R]
  [Std.LawfulOrderLT R] [OrderedRing R]

/-- Doubled identities use no division. The square-root branch is specified
by its polynomial equation. R may be any linearly ordered commutative ring
with values satisfying these hypotheses. -/
structure Data (b η : R) (V Q : R → R) : Prop where
  bp : 0 < b
  b1 : b ≤ 1
  cut : η ≤ b
  eta : 2*η = 1-b*b
  left : ∀ x, 0 ≤ x → x ≤ b → V x = b+η-x
  right : ∀ x, b ≤ x → x ≤ 1 → 2*V x = (1-x)*(2*b+(1-x))
  low : ∀ x, 0 ≤ x → x ≤ η → ∃ w, w*w = b*b+2*x ∧ Q x = 1+b-w
  high : ∀ x, η ≤ x → x ≤ 1 → Q x = V x

variable {b η : R} {V Q : R → R}

theorem short (h : Data b η V Q) (x : R) (x0 : 0 ≤ x) (xb : x ≤ b) :
    0 ≤ b*Q x-b+x := by
  by_cases low : x ≤ η
  · obtain ⟨w, sq, e⟩ := h.low x x0 low
    have cert : 2*(b*Q x-b+x) = (w-b)^2 := by rw [e]; grind
    have v := OrderedRing.sq_nonneg (a := w-b)
    rw [← cert] at v
    grind
  · have diff := OrderedRing.mul_nonneg (show 0 ≤ 1-b by have := h.b1; grind)
      (show 0 ≤ x-η by grind)
    have sq := OrderedRing.sq_nonneg (a := 1-b)
    have e := h.eta
    have cert : 2*(b*Q x-b+x) = 2*((1-b)*(x-η))+(1-b)^2 := by
      rw [h.high x (by grind) (by have := h.b1; grind), h.left x x0 xb]
      grind
    grind

theorem boundRight (h : Data b η V Q) (x : R) (x0 : 0 ≤ x) (x1 : x ≤ 1)
    (xe : η ≤ x) : V x ≤ b := by
  by_cases xb : x ≤ b
  · rw [h.left x x0 xb]; grind
  · have cut := h.cut
    have bp := h.bp
    have v := h.right x (by grind) x1
    have e := h.eta
    have diff := OrderedRing.mul_nonneg (show 0 ≤ x-b by grind)
      (show 0 ≤ 2+b-x by grind)
    have cert : 2*(b-V x) = 2*(b-η)+(x-b)*(2+b-x) := by grind
    grind

/-- The dual inequality for every ordered pair of consecutive bids. -/
theorem potential (h : Data b η V Q) (x y : R)
    (x0 : 0 ≤ x) (xy : x ≤ y) (y1 : y ≤ 1) :
    V x - V y ≤ y*Q x := by
  have bp := h.bp
  by_cases yb : y ≤ b
  · have t := short h x x0 (by grind)
    have l := OrderedRing.mul_nonneg (show 0 ≤ b-y by grind) x0
    have r := OrderedRing.mul_nonneg (show 0 ≤ y by grind) t
    have cert : b*(V x-V y-y*Q x) = -((b-y)*x+y*(b*Q x-b+x)) := by
      rw [h.left x x0 (by grind), h.left y (by grind) yb]
      grind
    by_cases diff : 0 < V x-V y-y*Q x
    · have := OrderedRing.mul_pos bp diff
      grind
    · grind
  · have v := h.right y (by grind) y1
    by_cases xe : x ≤ η
    · obtain ⟨w, sq, e⟩ := h.low x x0 xe
      have eta := h.eta
      have cut := h.cut
      have cert : 2*(V y + y*Q x - V x) = (y-w)^2 := by
        rw [e, h.left x x0 (by grind)]
        grind
      have tmp := OrderedRing.sq_nonneg (a := y-w)
      rw [← cert] at tmp
      grind
    · have g := boundRight h x x0 (by grind) (by grind)
      have cert : 2*(V y + y*Q x - V x) = 2*((1-y)*(b-V x))+(1-y)^2 := by
        rw [h.high x (by grind) (by grind)]
        grind
      have t := OrderedRing.mul_nonneg (show 0 ≤ 1-y by grind) (show 0 ≤ b-V x by grind)
      have := OrderedRing.sq_nonneg (a := 1-y)
      grind

def chain (x : R) : List R → Prop
  | [] => x = 1
  | y :: ys => x ≤ y ∧ y ≤ 1 ∧ chain y ys

def cost (Q : R → R) (x : R) : List R → R
  | [] => 0
  | y :: ys => y*Q x + cost Q y ys

theorem telescope (h : Data b η V Q) (xs : List R) (x : R)
    (x0 : 0 ≤ x) (valid : chain x xs) : V x ≤ cost Q x xs := by
  induction xs generalizing x with
  | nil =>
    change x = 1 at valid
    rw [valid, cost]
    have z := h.right 1 h.b1 (by grind)
    grind
  | cons y ys ih =>
    obtain ⟨xy, y1, later⟩ := valid
    have one := potential h x y x0 xy y1
    have rest := ih y (by grind) later
    rw [cost]
    grind

theorem adversary (h : Data b η V Q) (xs : List R) (valid : chain 0 xs) :
    b+η ≤ cost Q 0 xs := by
  have bp := h.bp
  have a := telescope h xs 0 (by grind) valid
  rw [h.left 0 (by grind) (by grind)] at a
  grind

end Bidding

namespace Deadlines

open Lean.Grind
variable {R : Type} [CommRing R] [LE R] [LT R] [Std.IsLinearOrder R]
  [Std.LawfulOrderLT R] [OrderedRing R]

/-- The conditional uniform prior charges every bid y with weight 1-x,
where x is its predecessor. This argument allows equality of successive bids. -/
theorem uniformTail (xs : List R) (x : R) (x0 : 0 ≤ x) (valid : Bidding.chain x xs) :
    1-x ≤ Bidding.cost (fun t => 1-t) x xs := by
  induction xs generalizing x with
  | nil =>
    change x = 1 at valid
    rw [valid, Bidding.cost]
    grind
  | cons y ys ih =>
    obtain ⟨xy, y1, later⟩ := valid
    have rest := ih y (by grind) later
    have gap := OrderedRing.mul_nonneg x0 (show 0 ≤ 1-y by grind)
    have diff : y*(1-x) - (y-x) = x*(1-y) := by grind
    rw [Bidding.cost]
    grind

theorem uniformStage (xs : List R) (valid : Bidding.chain 0 xs) (a : R) (a0 : 0 ≤ a) :
    a ≤ a * Bidding.cost (fun t => 1-t) 0 xs := by
  have tail := uniformTail xs 0 (by grind) valid
  have v := OrderedRing.mul_le_mul_of_nonneg_left tail a0
  grind

/-- S_m with the previous stage weights rescaled by r at each extension. -/
def series (p r : R) : Nat → R
  | 0 => 0
  | n+1 => r * series p r n + p^n

omit [LE R] [LT R] [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R] in
theorem geometric (p r : R) (m : Nat) :
    (p-r)*series p r m = p^m-r^m := by
  induction m with
  | zero => rw [series]; grind
  | succ n ih =>
    rw [series]
    have ep : p^(n+1) = p^n*p := Semiring.pow_succ p n
    have er : r^(n+1) = r^n*r := Semiring.pow_succ r n
    rw [ep, er]
    calc
      _ = r*((p-r)*series p r n)+(p-r)*p^n := by grind
      _ = _ := by rw [ih]; grind

omit [LE R] [LT R] [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R] in
/-- Exact finite remainder of the ratio-of-means bound at 2p² = 1.
Here 2p is the target ratio, A the conditional comparator coefficient,
and ε the additive discretization error. No limiting argument is used. -/
theorem remainder (p r A ε : R) (m : Nat) (cut : r = 1-p) (root : 2*p*p = 1)
    (mean : 2*A = 2*(1-p)+p*p+r*r) :
    2*p*(A*series p r m+p^m+ε) - (series p r m+p^m) =
    (2*p-1)*r^m + 2*p*ε := by
  have eq : 2*p*A-1 = -(2*p-1)*(p-r) := by
    have k : 2*p*A = p*(2*A) := by grind
    rw [k, mean, cut]
    grind
  calc
    _ = (2*p*A-1)*series p r m + (2*p-1)*p^m + 2*p*ε := by grind
    _ = -(2*p-1)*((p-r)*series p r m) + (2*p-1)*p^m + 2*p*ε := by rw [eq]; grind
    _ = _ := by rw [geometric]; grind

/-- Weight each normalized stage mean by its reach probability and scale.
The terminal charge is included separately in finiteBound. -/
def weighted (p r : R) (c : Nat → R) : Nat → R
  | 0 => 0
  | n+1 => r * weighted p r c n + p^n * c n

theorem weightedBound (p r : R) (c : Nat → R) (m : Nat) (p0 : 0 ≤ p) (r0 : 0 ≤ r)
    (conditional : ∀ i < m, 1 ≤ c i) : series p r m ≤ weighted p r c m := by
  have powers : ∀ n : Nat, 0 ≤ p^n := by
    intro n
    induction n with
    | zero => grind
    | succ n ih =>
      rw [Semiring.pow_succ]
      exact OrderedRing.mul_nonneg ih p0
  induction m with
  | zero => rw [series, weighted]; grind
  | succ n ih =>
    have prefixPart := OrderedRing.mul_le_mul_of_nonneg_left
      (ih (fun i hi => conditional i (Nat.lt_succ_of_lt hi))) r0
    have last := OrderedRing.mul_le_mul_of_nonneg_left
      (conditional n (Nat.lt_succ_self n)) (powers n)
    rw [series, weighted]
    grind

theorem finiteBound (p r A ε : R) (c : Nat → R) (m : Nat) (p0 : 0 ≤ p) (r0 : 0 ≤ r)
    (conditional : ∀ i < m, 1 ≤ c i)
    (cut : r = 1-p) (root : 2*p*p = 1) (mean : 2*A = 2*(1-p)+p*p+r*r) :
    2*p*(A*series p r m+p^m+ε) ≤
      weighted p r c m + p^m + ((2*p-1)*r^m + 2*p*ε) := by
  have bounds := weightedBound p r c m p0 r0 conditional
  have identity := remainder p r A ε m cut root mean
  grind

/-- Clearing denominators, with λ = 1+u and r λ² = u, the recursion is
λ (r h') = 1-u²+h. At least one available branch pays r h'. -/
theorem stage (u r h next y : R) (up : 0 < u) (scale : r*(1+u)*(1+u) = u)
    (floor : -u ≤ h) (step : (1+u)*(r*next) = 1-u*u+h) :
    (r ≤ y → r*next ≤ y-u ∨ r*next ≤ 1-u*y+h) ∧
    (y < r → r*next ≤ 1-(1+u)*r+h) := by
  constructor
  · intro _
    by_cases e : r*next ≤ y-u
    · exact Or.inl e
    · have strict := OrderedRing.mul_lt_mul_of_pos_left
        (show y-u < r*next by grind) up
      have a : u*(y-u) = u*y-u*u := by grind
      have b : (1+u)*(r*next) = r*next+u*(r*next) := by grind
      exact Or.inr (by grind)
  · intro _
    have pos := OrderedRing.mul_nonneg (show 0 ≤ u by grind) (show 0 ≤ h+u by grind)
    have eq : (1+u)*(1-(1+u)*r+h-r*next) = u*(h+u) := by
      calc
        _ = (1+u)+(1+u)*h-r*(1+u)*(1+u)-(1+u)*(r*next) := by grind
        _ = _ := by rw [scale, step]; grind
    by_cases neg : 1-(1+u)*r+h < r*next
    · have v := OrderedRing.mul_pos (show 0 < 1+u by grind)
        (show 0 < -(1-(1+u)*r+h-r*next) by grind)
      have a : (1+u)*(-(1-(1+u)*r+h-r*next)) = -((1+u)*(1-(1+u)*r+h-r*next)) := by grind
      grind
    · grind

def accumulated (c : R) : Nat → R
  | 0 => 0
  | n+1 => accumulated c n + c

omit [LE R] [LT R] [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R] in
/-- The increment identity holds before taking any limit. -/
theorem increment (u r h next : R) (scale : r*(1+u)*(1+u) = u)
    (step : (1+u)*(r*next) = 1-u*u+h) :
    u*(next-h) = (1-u*u-u*u*u)+(h+u) := by
  calc
    _ = (r*(1+u)*(1+u))*next-u*h := by rw [scale]; grind
    _ = (1+u)*((1+u)*(r*next))-u*h := by grind
    _ = _ := by rw [step]; grind

omit [LE R] [LT R] [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R] in
theorem geometricIncrements (u r : R) (h : Nat → R) (scale : r*(1+u)*(1+u) = u)
    (step : ∀ n, (1+u)*(r*h (n+1)) = 1-u*u+h n) (n : Nat) :
    u*(h (n+2)-h (n+1)) = (1+u)*(h (n+1)-h n) := by
  rw [increment _ _ _ _ scale (step (n+1))]
  have e := increment _ _ _ _ scale (step n)
  calc
    _ = u*(h (n+1)-h n)+(h (n+1)-h n) := by rw [e]; grind
    _ = _ := by grind

/-- Uniformly positive increments give a finite sufficient horizon without
assuming completeness or any Archimedean axiom on the ordered ring. -/
theorem growth (u r : R) (h : Nat → R) (up : 0 < u) (below : 0 < 1-u*u-u*u*u)
    (scale : r*(1+u)*(1+u) = u) (base : h 0 = -u)
    (step : ∀ n, (1+u)*(r*h (n+1)) = 1-u*u+h n) (m : Nat) :
    -u ≤ h m ∧ accumulated (1-u*u-u*u*u) m ≤ u*h m+u*u := by
  induction m with
  | zero => rw [base, accumulated]; grind
  | succ n ih =>
    have inc := increment _ _ _ _ scale (step n)
    have a : u*(h (n+1)-h n) = u*h (n+1)-u*h n := by grind
    have monotone : h n ≤ h (n+1) := by
      by_cases bad : h (n+1) < h n
      · have t := OrderedRing.mul_lt_mul_of_pos_left bad up
        grind
      · grind
    rw [accumulated]
    grind

theorem positive (u r : R) (h : Nat → R) (up : 0 < u) (below : 0 < 1-u*u-u*u*u)
    (scale : r*(1+u)*(1+u) = u) (base : h 0 = -u)
    (step : ∀ n, (1+u)*(r*h (n+1)) = 1-u*u+h n) (m : Nat)
    (horizon : u*u < accumulated (1-u*u-u*u*u) m) : 0 < h m := by
  have v := growth u r h up below scale base step m
  by_cases bad : h m ≤ 0
  · have t := OrderedRing.mul_le_mul_of_nonneg_left bad (show 0 ≤ u by grind)
    grind
  · grind

/-- A path certificate in the abstract stage game. Each list entry is the
penultimate bid on the current reference, followed by the references reached
under the prescribed activation choices. An inactive branch ends the path. -/
def attainable (u r : R) : List R → R → Prop
  | [], z => z ≤ -u
  | y :: ys, z =>
    (r ≤ y ∧ r*z ≤ y-u) ∨
    ∃ h, attainable u r ys h ∧
      ((r ≤ y ∧ r*z ≤ 1-u*y+h) ∨ (y < r ∧ r*z ≤ 1-(1+u)*r+h))

theorem inductionPath (u r : R) (h : Nat → R) (up : 0 < u) (below : 0 < 1-u*u-u*u*u)
    (scale : r*(1+u)*(1+u) = u) (base : h 0 = -u)
    (step : ∀ n, (1+u)*(r*h (n+1)) = 1-u*u+h n) (ys : List R) :
    attainable u r ys (h ys.length) := by
  induction ys with
  | nil => rw [attainable, List.length_nil, base]; grind
  | cons y ys ih =>
    have floor := (growth u r h up below scale base step ys.length).1
    have branch := stage u r (h ys.length) (h (ys.length+1)) y up scale floor (step ys.length)
    rw [attainable, List.length_cons]
    by_cases high : r ≤ y
    · rcases branch.1 high with stop | active
      · exact Or.inl ⟨high, stop⟩
      · exact Or.inr ⟨_, ih, Or.inl ⟨high, active⟩⟩
    · have low : y < r := by grind
      exact Or.inr ⟨_, ih, Or.inr ⟨low, branch.2 low⟩⟩

theorem positivePath (u r : R) (h : Nat → R) (up : 0 < u) (below : 0 < 1-u*u-u*u*u)
    (scale : r*(1+u)*(1+u) = u) (base : h 0 = -u)
    (step : ∀ n, (1+u)*(r*h (n+1)) = 1-u*u+h n) (ys : List R)
    (horizon : u*u < accumulated (1-u*u-u*u*u) ys.length) :
    ∃ z, 0 < z ∧ attainable u r ys z :=
  ⟨h ys.length, positive u r h up below scale base step ys.length horizon,
    inductionPath u r h up below scale base step ys⟩

end Deadlines

#print axioms Panel.shadow
#print axioms Panel.optimalCoupling
#print axioms Panel.optimalMarginals
#print axioms Marginal.minors
#print axioms Marginal.freeExtension
#print axioms Laminar.propagate
#print axioms Equalizer.gapNN
#print axioms Equalizer.rankSum
#print axioms Equalizer.oneStep
#print axioms Equalizer.guarantee
#print axioms Universal.logConvex
#print axioms Universal.insertion
#print axioms Universal.cumulative

#print axioms Shared.compensation
#print axioms Shared.balanced
#print axioms Shared.exceptional
#print axioms Bidding.potential
#print axioms Bidding.adversary

#print axioms Deadlines.uniformStage
#print axioms Deadlines.remainder
#print axioms Deadlines.finiteBound
#print axioms Deadlines.stage
#print axioms Deadlines.geometricIncrements
#print axioms Deadlines.growth
#print axioms Deadlines.positivePath

end SecondLook
