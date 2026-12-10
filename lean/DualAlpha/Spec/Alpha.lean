import Mathlib
import DualAlpha.Spec.Delta

/-!
# The alpha complex as a membership predicate: face-closed and `2r`-local

The formal counterpart of the membership test of `src/dualalpha/alpha.py` (the dual QP
without Delaunay) as the docstring of `alpha_complex_delta` states it.

`alphaMem p r σ` — **the alpha complex** (Edelsbrunner): the restricted Voronoi regions
`B̄(p v, r) ∩ Vor(p v)` of the vertices `v ∈ σ` have a common point `y`. Nothing is assumed: this
is a definition, in any (pseudo)metric space.

* `alphaMem_face` — face closed; `alphaMem_local` — two vertices of a member are within `2r`;
  `alphaMem_mono` — monotone in `r` (the alpha *filtration*; justifies `prior=` reuse).
* `alphaMem_iff_qp` — the QP form used by the code: with `x ∈ σ` (the code takes the smallest
  vertex), `σ` is a member iff some `y` has `d(y, x) ≤ r`, is equidistant from all of `σ`, and is
  at least as close to `x` as to every point (`qpFeasible … Set.univ`).
* `qp_restrict_2r` — **"LEMMA (2r neighbours suffice)"**: the constraints of points farther than
  `2r` from `x` can be dropped (any constraint set `Z` containing the `2r`-ball of `x` decides the
  same membership; the Čech graph has an outward rounding margin, so it contains it).
* `qp_restrict_link` (Euclidean) — **`_solve_dimension_link`**: with `τ ⊆ σ` a member containing
  `x`, the constraints can be restricted to the `j` with `τ ∪ {j}` a member (`link_subset_common`:
  the code's common-alpha-neighbour set contains them); `qp_restrict_alpha` — the case `τ = {x}`,
  **`_restrict_to_alpha_edges`**. Proved with the "first violated constraint along the segment"
  argument of the docstrings.
* `delta_alpha_exact` — the delta procedure of `DualAlpha.Spec.Delta`, run with an oracle that decides
  `alphaMem` and a candidate graph containing every pair within `2r`, yields exactly the alpha
  complex in every dimension.
* `Certificates`: an exact acceptance check (a witness point) and an exact rejection check (a
  Lagrangian dual certificate, weak duality) — both only use `+, ·, ≤` of squared norms and inner
  products, so over rational data they are decidable in exact arithmetic.
-/

namespace DualAlpha.Spec

open Metric

section MetricPart

variable {ι E : Type*} [PseudoMetricSpace E]

/-- **The alpha complex** `Alpha(p, r)`: `σ` is a member iff some point `y` is within `r` of
every `p v`, `v ∈ σ`, and lies in the Voronoi region of each of them. -/
def alphaMem (p : ι → E) (r : ℝ) (σ : Finset ι) : Prop :=
  ∃ y : E, ∀ v ∈ σ, dist y (p v) ≤ r ∧ ∀ z : ι, dist y (p v) ≤ dist y (p z)

variable {p : ι → E} {r : ℝ}

theorem alphaMem_face {σ τ : Finset ι} (h : τ ⊆ σ) : alphaMem p r σ → alphaMem p r τ :=
  fun ⟨y, hy⟩ => ⟨y, fun v hv => hy v (h hv)⟩

/-- **Locality**: two vertices of a member are within `2r`. -/
theorem alphaMem_local {σ : Finset ι} (h : alphaMem p r σ) {u v : ι} (hu : u ∈ σ) (hv : v ∈ σ) :
    dist (p u) (p v) ≤ 2 * r := by
  obtain ⟨y, hy⟩ := h
  have h1 := (hy u hu).1
  have h2 := (hy v hv).1
  have := dist_triangle (p u) y (p v)
  rw [dist_comm (p u) y] at this
  linarith

/-- **Monotone in `r`** (a filtration). -/
theorem alphaMem_mono {r' : ℝ} (hr : r ≤ r') {σ : Finset ι} :
    alphaMem p r σ → alphaMem p r' σ :=
  fun ⟨y, hy⟩ => ⟨y, fun v hv => ⟨(hy v hv).1.trans hr, (hy v hv).2⟩⟩

/-- The feasibility form of the code's QP for the vertex `x`, with the Voronoi constraints of the
points in `Z` only. -/
def qpFeasible (p : ι → E) (r : ℝ) (x : ι) (σ : Finset ι) (Z : Set ι) : Prop :=
  ∃ y : E, dist y (p x) ≤ r ∧ (∀ v ∈ σ, dist y (p v) = dist y (p x)) ∧
    ∀ z ∈ Z, dist y (p x) ≤ dist y (p z)

/-- The QP with all constraints is the alpha membership. -/
theorem alphaMem_iff_qp {x : ι} {σ : Finset ι} (hx : x ∈ σ) :
    alphaMem p r σ ↔ qpFeasible p r x σ Set.univ := by
  constructor
  · rintro ⟨y, hy⟩
    refine ⟨y, (hy x hx).1, fun v hv => le_antisymm ((hy v hv).2 x) ((hy x hx).2 v), ?_⟩
    exact fun z _ => (hy x hx).2 z
  · rintro ⟨y, hr, heq, hz⟩
    exact ⟨y, fun v hv => ⟨(heq v hv).symm ▸ hr, fun z => (heq v hv).symm ▸ hz z trivial⟩⟩

/-- Dropping constraints keeps feasibility. -/
theorem qp_anti {x : ι} {σ : Finset ι} {Z Z' : Set ι} (h : Z ⊆ Z') :
    qpFeasible p r x σ Z' → qpFeasible p r x σ Z :=
  fun ⟨y, h1, h2, h3⟩ => ⟨y, h1, h2, fun z hz => h3 z (h hz)⟩

/-- **LEMMA (2r neighbours suffice).** Any constraint set containing every point within `2r` of
`x` decides the same membership as all constraints. -/
theorem qp_restrict_2r {x : ι} {σ : Finset ι} {Z : Set ι}
    (hZ : {z | dist (p z) (p x) ≤ 2 * r} ⊆ Z) :
    qpFeasible p r x σ Z ↔ qpFeasible p r x σ Set.univ := by
  refine ⟨?_, qp_anti (Set.subset_univ Z)⟩
  rintro ⟨y, hr, heq, hz⟩
  refine ⟨y, hr, heq, fun z _ => ?_⟩
  by_cases hzZ : z ∈ Z
  · exact hz z hzZ
  · have hfar : 2 * r < dist (p z) (p x) := by
      by_contra hc; exact hzZ (hZ (not_lt.1 hc))
    have := dist_triangle (p z) y (p x)
    rw [dist_comm (p z) y] at this
    linarith

end MetricPart

/-! ## The alpha-neighbour restriction (`_restrict_to_alpha_edges`), Euclidean -/

section Euclid

variable {ι E : Type*} [Fintype ι] [DecidableEq ι] [NormedAddCommGroup E] [InnerProductSpace ℝ E]

omit [Fintype ι] [DecidableEq ι] in
/-- `‖(Q + t d) − P‖² = ‖Q − P‖² + t · 2⟨Q − P, d⟩ + t² ‖d‖²`. -/
theorem norm_sq_along (P Q d : E) (t : ℝ) :
    ‖(Q + t • d) - P‖ ^ 2 = ‖Q - P‖ ^ 2 + t * (2 * inner ℝ (Q - P) d) + t ^ 2 * ‖d‖ ^ 2 := by
  rw [show (Q + t • d) - P = (Q - P) + t • d by abel, norm_add_sq_real, real_inner_smul_right,
    norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
  ring

omit [Fintype ι] [DecidableEq ι] [InnerProductSpace ℝ E] in
theorem dist_le_iff_sq {a b c d : E} : dist a b ≤ dist c d ↔ dist a b ^ 2 ≤ dist c d ^ 2 :=
  (sq_le_sq₀ dist_nonneg dist_nonneg).symm

/-- **The link restriction** (`_solve_dimension_link`, and `_restrict_to_alpha_edges` for
`τ = {x}`): if `τ ⊆ σ` is a member containing `x`, the Voronoi constraints of the QP of `σ` may be
restricted to any `Z` containing the `j` with `τ ∪ {j}` a member — the same membership. Proof:
the "first violated constraint along the segment" from a witness of `τ` to a feasible point of
the restricted QP (the constraint functions are affine along a segment). -/
theorem qp_restrict_link {p : ι → E} {r : ℝ} {x : ι} {τ σ : Finset ι} {Z : Set ι}
    (hx : x ∈ τ) (hτσ : τ ⊆ σ) (hτ : alphaMem p r τ)
    (hZ : {j | alphaMem p r (insert j τ)} ⊆ Z) :
    qpFeasible p r x σ Z ↔ qpFeasible p r x σ Set.univ := by
  refine ⟨?_, qp_anti (Set.subset_univ Z)⟩
  rintro ⟨y, hyr, heq, hZy⟩
  refine ⟨y, hyr, heq, fun z' _ => ?_⟩
  by_contra hcon
  push Not at hcon
  obtain ⟨z, hz⟩ := hτ
  have hzr : dist z (p x) ≤ r := (hz x hx).1
  -- the segment from z to y, and the constraint functions along it
  set d : E := y - z with hd
  set w : ℝ → E := fun t => z + t • d with hw
  have hw1 : w 1 = y := by simp [hw, hd]
  set c : ι → ℝ := fun j => ‖z - p x‖ ^ 2 - ‖z - p j‖ ^ 2 with hc
  set e : ι → ℝ := fun j => 2 * inner ℝ (z - p x) d - 2 * inner ℝ (z - p j) d with he
  have hG : ∀ t j, dist (w t) (p x) ^ 2 - dist (w t) (p j) ^ 2 = c j + t * e j := by
    intro t j
    simp only [hw, dist_eq_norm, norm_sq_along, hc, he]; ring
  -- z is in the Voronoi region of x and equidistant from τ
  have c_nonpos : ∀ j, c j ≤ 0 := by
    intro j
    have h := (hz x hx).2 j
    have := hG 0 j
    simp only [zero_mul, add_zero, hw, zero_smul, add_zero] at this
    rw [← this]
    nlinarith [dist_nonneg (x := z) (y := p x), dist_nonneg (x := z) (y := p j)]
  have bad_iff : ∀ j, dist y (p j) < dist y (p x) ↔ 0 < c j + e j := by
    intro j
    rw [← sq_lt_sq₀ dist_nonneg dist_nonneg, ← hw1]
    have := hG 1 j
    rw [one_mul] at this
    constructor <;> intro h <;> linarith
  set Bad := Finset.univ.filter (fun j => 0 < c j + e j) with hBad
  have hzB : z' ∈ Bad := by simp [hBad, (bad_iff z').1 hcon]
  set t : ι → ℝ := fun j => -(c j) / e j with ht
  obtain ⟨j0, hj0, hmin⟩ := Finset.exists_min_image Bad t ⟨z', hzB⟩
  have hj0' : 0 < c j0 + e j0 := (Finset.mem_filter.1 hj0).2
  have he0 : 0 < e j0 := by have := c_nonpos j0; linarith
  set t0 := t j0 with ht0
  have t0_nn : 0 ≤ t0 := div_nonneg (by linarith [c_nonpos j0]) he0.le
  have t0_le : t0 ≤ 1 := by rw [ht0, ht, div_le_one he0]; linarith
  have t0_root : c j0 + t0 * e j0 = 0 := by
    show c j0 + -c j0 / e j0 * e j0 = 0
    rw [div_mul_cancel₀ _ he0.ne']; ring
  have all_ok : ∀ j, c j + t0 * e j ≤ 0 := by
    intro j
    by_cases hj : j ∈ Bad
    · have hej : 0 < e j := by
        have := (Finset.mem_filter.1 hj).2; have := c_nonpos j; linarith
      have h1 : t0 ≤ -c j / e j := hmin j hj
      have h2 : t0 * e j ≤ -c j := (le_div_iff₀ hej).1 h1
      linarith
    · have hj' : c j + e j ≤ 0 := by
        by_contra hcn; exact hj (Finset.mem_filter.2 ⟨Finset.mem_univ j, not_le.1 hcn⟩)
      nlinarith [mul_nonneg (sub_nonneg.2 t0_le) (neg_nonneg.2 (c_nonpos j)),
        mul_nonneg t0_nn (neg_nonneg.2 hj')]
  -- the point w t0 witnesses τ ∪ {j0}
  have w_vor : ∀ j, dist (w t0) (p x) ≤ dist (w t0) (p j) := by
    intro j; rw [dist_le_iff_sq]; linarith [hG t0 j, all_ok j]
  have w_eqd : ∀ u ∈ insert j0 τ, dist (w t0) (p u) = dist (w t0) (p x) := by
    intro u hu
    refine (sq_eq_sq₀ dist_nonneg dist_nonneg).1 ?_
    rcases Finset.mem_insert.1 hu with rfl | hu
    · linarith [hG t0 u, t0_root]
    · -- equidistance is affine: it holds at z (t = 0) and at y (t = 1)
      have h0 : c u = 0 := by
        have h := hG 0 u
        simp only [zero_mul, add_zero, hw, zero_smul] at h
        have := (hz u hu).2 x; have := (hz x hx).2 u
        have : dist z (p u) = dist z (p x) := le_antisymm (by assumption) (by assumption)
        rw [← h, this]; ring
      have h1 : c u + e u = 0 := by
        have h := hG 1 u
        rw [one_mul, hw1, heq u (hτσ hu)] at h
        linarith
      have := hG t0 u
      have : e u = 0 := by linarith
      nlinarith
  have w_r : dist (w t0) (p x) ≤ r := by
    have hsplit : w t0 - p x = (1 - t0) • (z - p x) + t0 • (y - p x) := by
      simp only [hw, hd, smul_sub, sub_smul, one_smul]; abel
    rw [dist_eq_norm, hsplit]
    calc ‖(1 - t0) • (z - p x) + t0 • (y - p x)‖
        ≤ ‖(1 - t0) • (z - p x)‖ + ‖t0 • (y - p x)‖ := norm_add_le _ _
      _ = (1 - t0) * ‖z - p x‖ + t0 * ‖y - p x‖ := by
          rw [norm_smul, norm_smul, Real.norm_of_nonneg (by linarith),
            Real.norm_of_nonneg t0_nn]
      _ ≤ (1 - t0) * r + t0 * r := by
          rw [← dist_eq_norm, ← dist_eq_norm]
          exact add_le_add (mul_le_mul_of_nonneg_left hzr (by linarith))
            (mul_le_mul_of_nonneg_left hyr t0_nn)
      _ = r := by ring
  have hmem : alphaMem p r (insert j0 τ) := by
    refine ⟨w t0, fun v hv => ?_⟩
    rw [w_eqd v hv]
    exact ⟨w_r, w_vor⟩
  have h1 := hZy j0 (hZ hmem)
  have h2 := (bad_iff j0).2 hj0'
  linarith

/-- **The alpha-neighbour restriction** (`_restrict_to_alpha_edges`): the Voronoi constraints of
`x` may be restricted to its alpha neighbours `j` (`{x, j}` an alpha edge), or any superset. -/
theorem qp_restrict_alpha {p : ι → E} {r : ℝ} (hr : 0 ≤ r) {x : ι} {σ : Finset ι} {Z : Set ι}
    (hxσ : x ∈ σ) (hZ : {j | alphaMem p r {x, j}} ⊆ Z) :
    qpFeasible p r x σ Z ↔ qpFeasible p r x σ Set.univ := by
  refine qp_restrict_link (τ := {x}) (Finset.mem_singleton_self x)
    (Finset.singleton_subset_iff.2 hxσ) ⟨p x, fun v hv => ?_⟩ ?_
  · rw [Finset.mem_singleton.1 hv]; exact ⟨by simpa using hr, fun z => by simp⟩
  · intro j hj; apply hZ; simpa [Finset.pair_comm] using hj

/-- The code's link set: the common alpha neighbours of all of `τ`'s vertices contain every `j`
with `τ ∪ {j}` a member (face closure), so `qp_restrict_link` applies to it. -/
theorem link_subset_common {p : ι → E} {r : ℝ} {τ : Finset ι} :
    {j | alphaMem p r (insert j τ)} ⊆ {j | ∀ u ∈ τ, alphaMem p r {u, j}} := by
  intro j hj u hu
  refine alphaMem_face (fun v hv => ?_) hj
  simp only [Finset.mem_insert, Finset.mem_singleton] at hv
  rcases hv with rfl | rfl
  · exact Finset.mem_insert_of_mem hu
  · exact Finset.mem_insert_self _ _

end Euclid

/-! ## The delta procedure with the alpha oracle -/

section DeltaAlpha

variable {N : ℕ} {E : Type*} [PseudoMetricSpace E]

/-- **Implementation assumption** (the only one about the QP): the oracle decides alpha
membership on nonempty simplices. In the code: the float QP's verdicts with their recheck /
exact fallback (`_decide_rows`, `exact_decide`). -/
def OracleCorrect (mem : Finset (Fin N) → Bool) (p : Fin N → E) (r : ℝ) : Prop :=
  ∀ σ : Finset (Fin N), σ.Nonempty → (mem σ = true ↔ alphaMem p r σ)

/-- **Implementation assumption**: the candidate graph contains every pair within `2r`
(`_cech_graph`, outward rounding margin). -/
def NearCovers (near : Fin N → Fin N → Bool) (p : Fin N → E) (r : ℝ) : Prop :=
  ∀ u v : Fin N, u < v → dist (p u) (p v) ≤ 2 * r → near u v = true

variable {mem : Finset (Fin N) → Bool} {near : Fin N → Fin N → Bool} {p : Fin N → E} {r : ℝ}

theorem faceClosed_of_oracle (h : OracleCorrect mem p r) : FaceClosed mem := by
  intro σ τ hτ hsub hσ
  have hσne : σ.Nonempty := hτ.mono hsub
  exact (h τ hτ).2 (alphaMem_face hsub ((h σ hσne).1 hσ))

theorem local_of_oracle (h : OracleCorrect mem p r) (hn : NearCovers near p r) :
    Local mem near := by
  intro σ hσ u hu v hv huv
  exact hn u v huv (alphaMem_local ((h σ ⟨u, hu⟩).1 hσ) hu hv)

/-- **The carried alpha complex is exact.** With a correct oracle and a candidate graph containing
all pairs within `2r`, the delta procedure's level `k` is exactly the set of `k`-simplices of
`Alpha(p, r)`. -/
theorem delta_alpha_exact (h : OracleCorrect mem p r) (hn : NearCovers near p r) (k : ℕ)
    (σ : Finset (Fin N)) :
    σ ∈ level mem near k ↔ σ.card = k + 1 ∧ alphaMem p r σ := by
  rw [level_eq_spec (faceClosed_of_oracle h) (local_of_oracle h hn), mem_spec]
  constructor
  · rintro ⟨hc, hm⟩
    exact ⟨hc, (h σ (Finset.card_pos.1 (by omega))).1 hm⟩
  · rintro ⟨hc, hm⟩
    exact ⟨hc, (h σ (Finset.card_pos.1 (by omega))).2 hm⟩

/-- The same for one delta step with the budget: whenever it returns, for any `prev`, its new
arrays are the alpha complex. -/
theorem deltaStep_alpha_exact (h : OracleCorrect mem p r) (hn : NearCovers near p r)
    {maxDim budget : ℕ} {prev : ℕ → Finset (Finset (Fin N))} {R : ℕ → DeltaRecord N}
    (hR : deltaStep mem near maxDim budget prev = some R) {k : ℕ} (hk : k ≤ maxDim)
    (σ : Finset (Fin N)) :
    σ ∈ (R k).new ↔ σ.card = k + 1 ∧ alphaMem p r σ := by
  rw [deltaStep_new (faceClosed_of_oracle h) (local_of_oracle h hn) hR k]
  simp only [hk, ↓reduceIte]
  rw [← level_eq_spec (faceClosed_of_oracle h) (local_of_oracle h hn)]
  exact delta_alpha_exact h hn k σ

/-- **Non-vacuity**: the two implementation assumptions are satisfiable for every point
configuration (by the classical decision of `alphaMem` and the exact `2r` graph). -/
theorem oracle_assumptions_satisfiable (p : Fin N → E) (r : ℝ) :
    ∃ (mem : Finset (Fin N) → Bool) (near : Fin N → Fin N → Bool),
      OracleCorrect mem p r ∧ NearCovers near p r := by
  classical
  refine ⟨fun σ => decide (alphaMem p r σ), fun u v => decide (dist (p u) (p v) ≤ 2 * r),
    fun σ _ => by simp, fun u v _ h => by simp [h]⟩

end DeltaAlpha

/-! ## Exact certificates for one QP verdict

Over rational data, both checks below are finitely many additions, multiplications and
comparisons of squared norms and inner products — decidable exactly in `ℚ`. -/

section Certificates

variable {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

omit [InnerProductSpace ℝ E] in
/-- **Acceptance certificate**: a point `y` with `‖y − p x‖² ≤ r²`, equidistant (squared) from
all of `σ`, and (squared) at least as close to `x` as to every `z ∈ Z`. -/
theorem qp_of_witness {p : ι → E} {r : ℝ} (hr : 0 ≤ r) {x : ι} {σ : Finset ι} {Z : Set ι} (y : E)
    (h1 : ‖y - p x‖ ^ 2 ≤ r ^ 2)
    (h2 : ∀ v ∈ σ, ‖y - p v‖ ^ 2 = ‖y - p x‖ ^ 2)
    (h3 : ∀ z ∈ Z, ‖y - p x‖ ^ 2 ≤ ‖y - p z‖ ^ 2) :
    qpFeasible p r x σ Z := by
  refine ⟨y, ?_, fun v hv => ?_, fun z hz => ?_⟩
  · rw [dist_eq_norm]; exact (sq_le_sq₀ (norm_nonneg _) hr).1 h1
  · rw [dist_eq_norm, dist_eq_norm]; exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).1 (h2 v hv)
  · rw [dist_eq_norm, dist_eq_norm]; exact (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).1 (h3 z hz)

/-- The constraint of the QP in the variable `e = y − p x`: `‖y − p x‖² ≤ ‖y − p j‖²` iff
`2⟨e, q⟩ ≤ ‖q‖²` with `q = p j − p x`. -/
theorem vor_iff (y P Q : E) :
    ‖y - P‖ ^ 2 ≤ ‖y - Q‖ ^ 2 ↔ 2 * inner ℝ (y - P) (Q - P) ≤ ‖Q - P‖ ^ 2 := by
  have : y - Q = (y - P) - (Q - P) := by abel
  rw [this, norm_sub_sq_real (y - P) (Q - P)]
  constructor <;> intro h <;> linarith

/-- **Rejection certificate (weak duality)**. Multipliers `μ v` (any sign) on equalities `v ∈ A ⊆ σ`
and `λ z ≥ 0` on inequalities `z ∈ B ⊆ Z`; with `q j = p j − p x`,
`u = Σ_A 2 μ_v q_v + Σ_B 2 λ_z q_z` and `K = Σ_A μ_v ‖q_v‖² + Σ_B λ_z ‖q_z‖²`, if
`−‖u‖²/4 − K > r²` then the QP is infeasible: the simplex is rejected. -/
theorem not_qp_of_dual {p : ι → E} {r : ℝ} {x : ι} {σ : Finset ι} {Z : Set ι}
    (A B : Finset ι) (hA : A ⊆ σ) (hB : ∀ z ∈ B, z ∈ Z) (μ lam : ι → ℝ)
    (hlam : ∀ z ∈ B, 0 ≤ lam z)
    (hval : r ^ 2 < -(‖∑ v ∈ A, (2 * μ v) • (p v - p x) + ∑ z ∈ B, (2 * lam z) • (p z - p x)‖ ^ 2)
        / 4 - (∑ v ∈ A, μ v * ‖p v - p x‖ ^ 2 + ∑ z ∈ B, lam z * ‖p z - p x‖ ^ 2)) :
    ¬ qpFeasible p r x σ Z := by
  rintro ⟨y, hyr, heq, hz⟩
  set e := y - p x
  set u := ∑ v ∈ A, (2 * μ v) • (p v - p x) + ∑ z ∈ B, (2 * lam z) • (p z - p x)
  -- each equality term vanishes, each inequality term is ≤ 0
  have eqterm : ∀ v ∈ A, 2 * inner ℝ e (p v - p x) - ‖p v - p x‖ ^ 2 = 0 := by
    intro v hv
    have h := heq v (hA hv)
    rw [dist_eq_norm, dist_eq_norm] at h
    have h4 : y - p v = e - (p v - p x) := by simp only [e]; abel
    have h5 : ‖y - p v‖ ^ 2 = ‖y - p x‖ ^ 2 := by rw [h]
    rw [h4, norm_sub_sq_real] at h5
    linarith
  have inqterm : ∀ z ∈ B, lam z * (2 * inner ℝ e (p z - p x) - ‖p z - p x‖ ^ 2) ≤ 0 := by
    intro z hzB
    have h := hz z (hB z hzB)
    rw [dist_eq_norm, dist_eq_norm] at h
    have h' := (vor_iff y (p x) (p z)).1 ((sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).2 h)
    exact mul_nonpos_of_nonneg_of_nonpos (hlam z hzB) (by linarith)
  -- the Lagrangian identity: ⟨e, u⟩ − K = Σ μ (2⟨e,q⟩ − ‖q‖²) + Σ λ (2⟨e,q⟩ − ‖q‖²)
  have lag : inner ℝ e u - (∑ v ∈ A, μ v * ‖p v - p x‖ ^ 2 + ∑ z ∈ B, lam z * ‖p z - p x‖ ^ 2)
      = ∑ v ∈ A, μ v * (2 * inner ℝ e (p v - p x) - ‖p v - p x‖ ^ 2)
        + ∑ z ∈ B, lam z * (2 * inner ℝ e (p z - p x) - ‖p z - p x‖ ^ 2) := by
    have e1 : inner ℝ e u = ∑ v ∈ A, μ v * (2 * inner ℝ e (p v - p x))
        + ∑ z ∈ B, lam z * (2 * inner ℝ e (p z - p x)) := by
      simp only [u, inner_add_right, inner_sum, real_inner_smul_right]
      congr 1 <;> exact Finset.sum_congr rfl (fun _ _ => by ring)
    rw [e1]; simp only [mul_sub, Finset.sum_sub_distrib]; ring
  have hsumA : ∑ v ∈ A, μ v * (2 * inner ℝ e (p v - p x) - ‖p v - p x‖ ^ 2) = 0 :=
    Finset.sum_eq_zero (fun v hv => by rw [eqterm v hv, mul_zero])
  have hsumB : ∑ z ∈ B, lam z * (2 * inner ℝ e (p z - p x) - ‖p z - p x‖ ^ 2) ≤ 0 :=
    Finset.sum_nonpos inqterm
  -- completing the square: ‖e‖² + ⟨e, u⟩ ≥ −‖u‖²/4
  have sq : 0 ≤ ‖e + (1 / 2 : ℝ) • u‖ ^ 2 := sq_nonneg _
  rw [norm_add_sq_real, real_inner_smul_right, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs] at sq
  have he : ‖e‖ ≤ r := by rw [← dist_eq_norm]; exact hyr
  have hr0 : 0 ≤ r := le_trans (norm_nonneg _) he
  have he2 : ‖e‖ ^ 2 ≤ r ^ 2 := pow_le_pow_left₀ (norm_nonneg _) he 2
  nlinarith [lag, hsumA, hsumB]

end Certificates

end DualAlpha.Spec
