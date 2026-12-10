import Mathlib
import Carried.Alpha

/-!
# The certified interleaving chain of one layer

The formal counterpart of the chain recorded per state in
the origin repository (TabularTopology) pipeline (module docstring, "CERTIFIED INTERLEAVING"), with
`κ' = min(κ_l, 1)` and `s0 = 2 r_l`:

  `Čech(Y, r) ⊆ Čech(PY, r)`,  `A_l = Alpha(PY, r) ⊆ Čech(PY, r) ⊆ Rips(PY, 2r)
     ⊆ Rips(Y, 2r/κ') ⊆ Čech(Y, √2 r/κ')`.

* `cech_push` — a 1-Lipschitz map sends Čech simplices to Čech simplices of the same radius.
* `rips_pull` — **the secant certificate**: if `κ·|y_u − y_v| ≤ |P y_u − P y_v|` on every pair at
  distance `≥ s0` (`SecantBound`, what `secant_projection.certify` computes exactly over the
  vertices), `0 < κ ≤ 1` and `s0 ≤ 2r`, then `Rips(PY, 2r) ⊆ Rips(Y, 2r/κ)`.
* `jung` — **Jung's theorem, dimension-free form, PROVED**: in a real inner product space a finite
  set of diameter `≤ D` lies in a closed ball of radius `D/√2` (Jung 1901; the dimension-free
  constant `1/√2` is the `n → ∞` limit of `√(n/(2(n+1)))`). Proof: the weights `w` maximising the
  variance `Σ wᵢ‖pᵢ − c_w‖²` over the standard simplex give a centre `c_w` with
  `‖p_j − c_w‖² ≤ φ(w) ≤ D²/2`.
* `rips_sub_cech` — `Rips(Y, 2a) ⊆ Čech(Y, √2·a)`.
* `interleaving_chain`, `edge_bound` — the composed chain, and its corollary checked at runtime
  today ("every edge of `A_l` has original length `≤ 2 r_l / κ'`").
-/

namespace Carried

open Metric

section Complexes

variable {ι E F : Type*} [PseudoMetricSpace E] [PseudoMetricSpace F]

/-- The (ambient) Čech complex: the closed `r`-balls of the vertices have a common point. -/
def cech (p : ι → E) (r : ℝ) (σ : Finset ι) : Prop := ∃ y : E, ∀ v ∈ σ, dist y (p v) ≤ r

/-- The Vietoris–Rips complex at scale `s` (pairwise distances `≤ s`). -/
def rips (p : ι → E) (s : ℝ) (σ : Finset ι) : Prop :=
  ∀ u ∈ σ, ∀ v ∈ σ, dist (p u) (p v) ≤ s

variable {p : ι → E} {r : ℝ} {σ : Finset ι}

theorem alpha_sub_cech : alphaMem p r σ → cech p r σ :=
  fun ⟨y, hy⟩ => ⟨y, fun v hv => (hy v hv).1⟩

theorem cech_sub_rips : cech p r σ → rips p (2 * r) σ := by
  rintro ⟨y, hy⟩ u hu v hv
  have := dist_triangle (p u) y (p v)
  rw [dist_comm (p u) y] at this
  linarith [hy u hu, hy v hv]

theorem cech_push {P : E → F} (hP : LipschitzWith 1 P) : cech p r σ → cech (P ∘ p) r σ := by
  rintro ⟨y, hy⟩
  refine ⟨P y, fun v hv => ?_⟩
  have := hP.dist_le_mul y (p v)
  simp only [NNReal.coe_one, one_mul] at this
  exact this.trans (hy v hv)

/-- **Hypothesis-free form of the secant certificate**: `κ` bounds the contraction of `P` on all
vertex pairs at distance `≥ s0` (computed exactly over the vertices by `secant_scan`). -/
def SecantBound (Y : ι → E) (P : E → F) (κ s0 : ℝ) : Prop :=
  ∀ u v : ι, s0 ≤ dist (Y u) (Y v) → κ * dist (Y u) (Y v) ≤ dist (P (Y u)) (P (Y v))

theorem rips_pull {Y : ι → E} {P : E → F} {κ s0 : ℝ} (hκ : 0 < κ) (hκ1 : κ ≤ 1)
    (hs0 : s0 ≤ 2 * r) (hsec : SecantBound Y P κ s0) :
    rips (P ∘ Y) (2 * r) σ → rips Y (2 * r / κ) σ := by
  intro h u hu v hv
  have hP := h u hu v hv
  simp only [Function.comp] at hP
  rw [le_div_iff₀ hκ]
  by_cases hd : s0 ≤ dist (Y u) (Y v)
  · have := hsec u v hd
    linarith [mul_comm κ (dist (Y u) (Y v))]
  · push Not at hd
    have h0 : 0 ≤ dist (Y u) (Y v) := dist_nonneg
    nlinarith

/-- The model instance: the identity projection with `κ = 1` satisfies the secant bound at every
`s0` (the hypothesis is not vacuous). -/
theorem secantBound_id (Y : ι → E) (s0 : ℝ) : SecantBound Y id 1 s0 :=
  fun _ _ _ => by simp

end Complexes

/-! ## Jung's theorem (dimension-free), proved -/

section Jung

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The weighted centre `Σ wᵢ pᵢ`. -/
def cen (p : ι → E) (w : ι → ℝ) : E := ∑ i, w i • p i

/-- The weighted variance `Σ wᵢ‖pᵢ‖² − ‖c_w‖²`. -/
def phi (p : ι → E) (w : ι → ℝ) : ℝ := ∑ i, w i * ‖p i‖ ^ 2 - ‖cen p w‖ ^ 2

/-- The probability simplex. -/
def simplexSet (ι : Type*) [Fintype ι] : Set (ι → ℝ) := {w | (∀ i, 0 ≤ w i) ∧ ∑ i, w i = 1}

omit [DecidableEq ι] in
/-- **The variance identity**: `Σ wᵢ‖pᵢ − q‖² = φ(w) + ‖c_w − q‖²` for weights summing to 1. -/
theorem var_identity (p : ι → E) (w : ι → ℝ) (hw : ∑ i, w i = 1) (q : E) :
    ∑ i, w i * ‖p i - q‖ ^ 2 = phi p w + ‖cen p w - q‖ ^ 2 := by
  have h1 : ∀ i, w i * ‖p i - q‖ ^ 2 =
      w i * ‖p i‖ ^ 2 - 2 * (w i * inner ℝ (p i) q) + w i * ‖q‖ ^ 2 := by
    intro i; rw [norm_sub_sq_real]; ring
  have h2 : ∑ i, w i * inner ℝ (p i) q = inner ℝ (cen p w) q := by
    simp [cen, sum_inner, real_inner_smul_left]
  rw [Finset.sum_congr rfl (fun i _ => h1 i), Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.mul_sum, ← Finset.sum_mul, hw, h2, phi, norm_sub_sq_real]
  ring

omit [DecidableEq ι] in
theorem isCompact_simplexSet : IsCompact (simplexSet ι) := by
  have hc : IsClosed (simplexSet ι) := by
    have : simplexSet ι = {w : ι → ℝ | ∀ i, 0 ≤ w i} ∩ {w | ∑ i, w i = 1} := rfl
    rw [this]
    apply IsClosed.inter
    · simp only [Set.ofPred_forall]
      exact isClosed_iInter fun i => isClosed_le continuous_const (continuous_apply i)
    · exact isClosed_eq (by fun_prop) continuous_const
  refine IsCompact.of_isClosed_subset (isCompact_Icc (a := (0 : ι → ℝ)) (b := 1)) hc ?_
  intro w hw
  refine ⟨fun i => hw.1 i, fun i => ?_⟩
  have := Finset.single_le_sum (fun j _ => hw.1 j) (Finset.mem_univ i)
  simpa [hw.2] using this

/-- The vertex `j` of the simplex. -/
def ind (j : ι) : ι → ℝ := fun i => if i = j then 1 else 0

theorem sum_single_mul (j : ι) (f : ι → ℝ) : ∑ i, ind j i * f i = f j := by
  simp [ind, ite_mul, Finset.sum_ite_eq']

theorem sum_single_smul (j : ι) (p : ι → E) : ∑ i, ind j i • p i = p j := by
  simp [ind, ite_smul, Finset.sum_ite_eq']

/-- **Jung's theorem, dimension-free form.** A nonempty finite family of diameter `≤ D` in a real
inner product space lies in a closed ball of radius `D / √2`. -/
theorem jung [Nonempty ι] (p : ι → E) (D : ℝ) (h : ∀ i j, dist (p i) (p j) ≤ D) :
    ∃ c : E, ∀ i, dist (p i) c ≤ D / Real.sqrt 2 := by
  obtain ⟨i0⟩ := ‹Nonempty ι›
  have hD : 0 ≤ D := by have := h i0 i0; rwa [dist_self] at this
  -- the maximiser of the variance over the simplex
  have hcont : Continuous (phi p) := by unfold phi cen; fun_prop
  obtain ⟨w, hwS, hmax⟩ := isCompact_simplexSet.exists_isMaxOn
    ⟨ind i0, fun i => by by_cases h : i = i0 <;> simp [ind, h],
      by simpa using sum_single_mul i0 (fun _ => (1 : ℝ))⟩ hcont.continuousOn
  set c := cen p w with hc
  have hw1 : ∑ i, w i = 1 := hwS.2
  have phi_eq : phi p w = ∑ i, w i * ‖p i - c‖ ^ 2 := by
    rw [var_identity p w hw1 c, hc, sub_self, norm_zero]; ring
  have phi_nn : 0 ≤ phi p w := by
    rw [phi_eq]; exact Finset.sum_nonneg fun i _ => mul_nonneg (hwS.1 i) (sq_nonneg _)
  -- (1) every point is within √φ of c
  have near : ∀ j, ‖p j - c‖ ^ 2 ≤ phi p w := by
    intro j
    set a := ‖p j - c‖ ^ 2 with ha
    have key : ∀ t : ℝ, 0 < t → t ≤ 1 → a - phi p w ≤ t * a := by
      intro t ht0 ht1
      set μ : ι → ℝ := fun i => (1 - t) * w i + t * ind j i with hμ
      have hμS : μ ∈ simplexSet ι := by
        refine ⟨fun i => ?_, ?_⟩
        · have : 0 ≤ ind j i := by
            by_cases h : i = j <;> simp [ind, h]
          have := hwS.1 i
          simp only [hμ]; nlinarith
        · simp only [hμ, Finset.sum_add_distrib, ← Finset.mul_sum, hw1]
          have : ∑ i, ind j i = 1 := by
            simpa using sum_single_mul j (fun _ => (1 : ℝ))
          rw [this]; ring
      have hμ1 : ∑ i, μ i = 1 := hμS.2
      have hle : phi p μ ≤ phi p w := hmax hμS
      have hcen : cen p μ - c = t • (p j - c) := by
        simp only [cen, hμ, add_smul, mul_smul, Finset.sum_add_distrib, ← Finset.smul_sum,
          sum_single_smul, hc]
        rw [smul_sub, sub_smul, one_smul]; abel
      have hid := var_identity p μ hμ1 c
      rw [hcen, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs] at hid
      have hsum : ∑ i, μ i * ‖p i - c‖ ^ 2 = (1 - t) * phi p w + t * a := by
        simp only [hμ, add_mul, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
        rw [← phi_eq, sum_single_mul j (fun i => ‖p i - c‖ ^ 2)]
      have : t * (a - phi p w) ≤ t * (t * a) := by nlinarith
      exact le_of_mul_le_mul_left this ht0
    by_contra hcon
    push Not at hcon
    set δ := a - phi p w with hδ
    have hδ0 : 0 < δ := by linarith
    have ha0 : 0 ≤ a := sq_nonneg _
    set t := δ / (2 * (a + 1)) with ht
    have ht0 : 0 < t := by positivity
    have ht1 : t ≤ 1 := by rw [ht, div_le_one (by positivity)]; linarith
    have h1 := key t ht0 ht1
    have h2 : t * a < δ := by
      rw [ht, div_mul_eq_mul_div, div_lt_iff₀ (by positivity)]; nlinarith
    linarith
  -- (2) 2 φ ≤ D²
  have hrow : ∀ k, ∑ i, w i * ‖p i - p k‖ ^ 2 ≤ D ^ 2 := by
    intro k
    calc ∑ i, w i * ‖p i - p k‖ ^ 2 ≤ ∑ i, w i * D ^ 2 := by
          refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hwS.1 i)
          rw [← dist_eq_norm]; exact pow_le_pow_left₀ dist_nonneg (h i k) 2
      _ = D ^ 2 := by rw [← Finset.sum_mul, hw1, one_mul]
  have hdouble : ∑ k, w k * ∑ i, w i * ‖p i - p k‖ ^ 2 = 2 * phi p w := by
    have : ∀ k, w k * ∑ i, w i * ‖p i - p k‖ ^ 2 = w k * phi p w + w k * ‖p k - c‖ ^ 2 := by
      intro k; rw [var_identity p w hw1 (p k), ← hc, norm_sub_rev]; ring
    rw [Finset.sum_congr rfl (fun k _ => this k), Finset.sum_add_distrib, ← Finset.sum_mul, hw1,
      ← phi_eq]; ring
  have hphi : 2 * phi p w ≤ D ^ 2 := by
    rw [← hdouble]
    calc ∑ k, w k * ∑ i, w i * ‖p i - p k‖ ^ 2 ≤ ∑ k, w k * D ^ 2 :=
          Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hrow k) (hwS.1 k)
      _ = D ^ 2 := by rw [← Finset.sum_mul, hw1, one_mul]
  refine ⟨c, fun j => ?_⟩
  rw [dist_eq_norm]
  have hs : (D / Real.sqrt 2) ^ 2 = D ^ 2 / 2 := by
    rw [div_pow, Real.sq_sqrt (by norm_num)]
  refine (sq_le_sq₀ (norm_nonneg _) (by positivity)).1 ?_
  rw [hs]; linarith [near j]

end Jung

section Chain

variable {ι E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [PseudoMetricSpace F]

theorem two_mul_div_sqrt_two (a : ℝ) : 2 * a / Real.sqrt 2 = Real.sqrt 2 * a := by
  have h2 : Real.sqrt 2 ≠ 0 := by positivity
  rw [div_eq_iff h2, mul_comm (Real.sqrt 2) a, mul_assoc,
    Real.mul_self_sqrt (show (0 : ℝ) ≤ 2 by norm_num)]
  ring

/-- **`Rips(Y, 2a) ⊆ Čech(Y, √2·a)`** (Jung). -/
theorem rips_sub_cech {p : ι → E} {a : ℝ} {σ : Finset ι} (h : rips p (2 * a) σ) :
    cech p (Real.sqrt 2 * a) σ := by
  classical
  rcases σ.eq_empty_or_nonempty with rfl | ⟨v0, hv0⟩
  · exact ⟨0, by simp⟩
  · have : Nonempty σ := ⟨⟨v0, hv0⟩⟩
    obtain ⟨c, hc⟩ := jung (fun i : σ => p i) (2 * a) (fun i j => h i i.2 j j.2)
    refine ⟨c, fun v hv => ?_⟩
    rw [dist_comm, ← two_mul_div_sqrt_two]
    exact hc ⟨v, hv⟩

/-- **The composed chain of one layer.** `Y` the class's rows in the original state, `P` the
1-Lipschitz reduction, `κ` the secant certificate at `s0 ≤ 2r` (`κ' = min(κ, 1)` in the code).
For every simplex `σ`:
* `Čech(Y, r) ⊆ Čech(PY, r)`;
* `Alpha(PY, r) ⊆ Čech(PY, r) ⊆ Rips(PY, 2r) ⊆ Rips(Y, 2r/κ) ⊆ Čech(Y, √2·r/κ)`. -/
theorem interleaving_chain {Y : ι → E} {P : E → F} (hP : LipschitzWith 1 P) {r κ s0 : ℝ}
    (hκ : 0 < κ) (hκ1 : κ ≤ 1) (hs0 : s0 ≤ 2 * r) (hsec : SecantBound Y P κ s0)
    (σ : Finset ι) :
    (cech Y r σ → cech (P ∘ Y) r σ) ∧
    (alphaMem (P ∘ Y) r σ → cech (P ∘ Y) r σ) ∧
    (cech (P ∘ Y) r σ → rips (P ∘ Y) (2 * r) σ) ∧
    (rips (P ∘ Y) (2 * r) σ → rips Y (2 * r / κ) σ) ∧
    (rips Y (2 * r / κ) σ → cech Y (Real.sqrt 2 * (r / κ)) σ) := by
  refine ⟨cech_push hP, alpha_sub_cech, cech_sub_rips, rips_pull hκ hκ1 hs0 hsec, fun h => ?_⟩
  apply rips_sub_cech
  rwa [mul_div_assoc] at h

/-- The end-to-end inclusion `Alpha(PY, r) ⊆ Čech(Y, √2·r/κ)`. -/
theorem alpha_sub_cech_original {Y : ι → E} {P : E → F} {r κ s0 : ℝ}
    (hκ : 0 < κ) (hκ1 : κ ≤ 1) (hs0 : s0 ≤ 2 * r) (hsec : SecantBound Y P κ s0)
    {σ : Finset ι} (h : alphaMem (P ∘ Y) r σ) : cech Y (Real.sqrt 2 * (r / κ)) σ := by
  have h1 := rips_pull hκ hκ1 hs0 hsec (cech_sub_rips (alpha_sub_cech h))
  apply rips_sub_cech
  rwa [mul_div_assoc] at h1

omit [InnerProductSpace ℝ E] in
/-- **The per-edge bound** checked today on every edge of `A_l`: an edge of `Alpha(PY, r)` has
original length `≤ 2r/κ`. -/
theorem edge_bound {Y : ι → E} {P : E → F} {r κ s0 : ℝ}
    (hκ : 0 < κ) (hκ1 : κ ≤ 1) (hs0 : s0 ≤ 2 * r) (hsec : SecantBound Y P κ s0)
    {σ : Finset ι} (h : alphaMem (P ∘ Y) r σ) {u v : ι} (hu : u ∈ σ) (hv : v ∈ σ) :
    dist (Y u) (Y v) ≤ 2 * r / κ :=
  rips_pull hκ hκ1 hs0 hsec (cech_sub_rips (alpha_sub_cech h)) u hu v hv

end Chain

end Carried
