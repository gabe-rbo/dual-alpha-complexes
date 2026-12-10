import Mathlib
import DualAlpha.Spec.Alpha
import DualAlpha.Exec.Cert

/-!
# The certificate checks are sound (`checkAccept_sound`, `checkReject_sound`)

The integer configuration `C` is read as points `C.pt i ∈ ℝ^m` (`EuclideanSpace ℝ (Fin m)`) and
the radius `C.rad = √(r2n / r2d)`. A simplex given as a list of vertex ids is the Finset
`C.toFS s` of the ids `< N` it contains.

* `checkAccept_sound` — a passing acceptance check is a witness: `DualAlpha.Spec.qp_of_witness`.
* `checkReject_sound` — a passing rejection check is a Lagrangian dual certificate:
  `DualAlpha.Spec.not_qp_of_dual` (weak duality), so the simplex is **not** in the alpha complex.
-/

namespace DualAlpha

open DualAlpha.Spec

/-! ## The real configuration -/

/-- A coordinate function as a vector of `ℝ^m`. -/
noncomputable abbrev vec {m : ℕ} (f : Fin m → ℝ) : EuclideanSpace ℝ (Fin m) := WithLp.toLp 2 f

theorem inner_vec {m : ℕ} (f g : Fin m → ℝ) : inner ℝ (vec f) (vec g) = ∑ a, f a * g a := by
  simp only [vec, EuclideanSpace.inner_toLp_toLp, dotProduct, star_trivial]
  exact Finset.sum_congr rfl fun a _ => mul_comm _ _

theorem norm_sq_vec {m : ℕ} (f : Fin m → ℝ) : ‖vec f‖ ^ 2 = ∑ a, f a ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, inner_vec]
  exact Finset.sum_congr rfl fun a _ => (sq _).symm

namespace Cfg

/-- The real point `i` of the configuration. -/
noncomputable def pt (C : Cfg) (i : Fin C.N) : EuclideanSpace ℝ (Fin C.m) :=
  vec fun a => (C.c i a : ℝ)

/-- The radius `r = √(r2n / r2d)`. -/
noncomputable def rad (C : Cfg) : ℝ := Real.sqrt ((C.r2n : ℝ) / C.r2d)

/-- The simplex of a vertex list: the ids `< N` it contains. -/
def toFS (C : Cfg) (s : List ℕ) : Finset (Fin C.N) := Finset.univ.filter (fun i => i.val ∈ s)

@[simp] theorem mem_toFS {C : Cfg} {s : List ℕ} {i : Fin C.N} : i ∈ C.toFS s ↔ i.val ∈ s := by
  simp [toFS]

theorem rad_nonneg (C : Cfg) : 0 ≤ C.rad := Real.sqrt_nonneg _

theorem rad_sq (C : Cfg) (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) :
    C.rad ^ 2 = (C.r2n : ℝ) / C.r2d := by
  rw [rad, Real.sq_sqrt]
  have : (0 : ℝ) < C.r2d := by exact_mod_cast hd
  have : (0 : ℝ) ≤ C.r2n := by exact_mod_cast hn
  positivity

theorem pt_sub (C : Cfg) (i x : Fin C.N) :
    C.pt i - C.pt x = vec (fun a => (C.q x i a : ℝ)) := by
  simp only [pt, vec, q, ← WithLp.toLp_sub]
  congr 1; funext a; push_cast; rfl

end Cfg

/-! ## The integer sums -/

theorem sumTo_eq (f : ℕ → ℤ) (n : ℕ) : sumTo f n = ∑ a ∈ Finset.range n, f a := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumTo, ih, Finset.sum_range_succ]

theorem sumTo_eq_fin (f : ℕ → ℤ) (n : ℕ) : sumTo f n = ∑ a : Fin n, f a := by
  rw [sumTo_eq, Fin.sum_univ_eq_sum_range]

namespace Cfg

variable (C : Cfg)

theorem eArr_getD (x : ℕ) (coef : List (ℕ × ℤ)) {a : ℕ} (ha : a < C.m) :
    (C.eArr x coef).getD a 0 = C.evec x coef a := by
  simp [eArr, Array.getD, ha]

theorem dotE_eq (x : ℕ) (coef : List (ℕ × ℤ)) (j : ℕ) :
    C.dotE x (C.eArr x coef) j = ∑ a : Fin C.m, C.q x j a * C.evec x coef a := by
  rw [dotE, sumTo_eq_fin]
  exact Finset.sum_congr rfl fun a _ => by rw [eArr_getD _ _ _ a.isLt]

theorem normE_eq (x : ℕ) (coef : List (ℕ × ℤ)) :
    C.normE (C.eArr x coef) = ∑ a : Fin C.m, C.evec x coef a * C.evec x coef a := by
  rw [normE, sumTo_eq_fin]
  exact Finset.sum_congr rfl fun a _ => by rw [eArr_getD _ _ _ a.isLt]

theorem sq_eq (x j : ℕ) : C.sq x j = ∑ a : Fin C.m, C.q x j a * C.q x j a := by
  rw [sq, dq, sumTo_eq_fin]

theorem norm_pt_sub_sq (i x : Fin C.N) : ‖C.pt i - C.pt x‖ ^ 2 = (C.sq x i : ℝ) := by
  rw [pt_sub, norm_sq_vec, sq_eq]; push_cast
  exact Finset.sum_congr rfl fun a _ => _root_.sq _

end Cfg

/-! ## Acceptance -/

/-- **A passing acceptance check is a witness** of the QP of `x` with constraint set `Z`
(`DualAlpha.Spec.qp_of_witness`). -/
theorem checkAccept_sound {C : Cfg} (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {s : List ℕ}
    {x : Fin C.N} {Z : List ℕ} {k : Cert} (h : C.checkAccept s x Z k = true) :
    qpFeasible C.pt C.rad x (C.toFS s) {z | z.val ∈ Z} := by
  simp only [Cfg.checkAccept, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    beq_iff_eq] at h
  obtain ⟨⟨⟨hden, heq⟩, hZ⟩, hr⟩ := h
  set D : ℝ := (k.den : ℝ) with hDdef
  have hD : (0 : ℝ) < D := by rw [hDdef]; exact_mod_cast hden
  set E : Fin C.m → ℝ := fun a => (C.evec x k.coef a : ℝ) with hE
  set ev : Fin C.m → ℝ := fun a => E a / D with hev
  -- ⟨q_j, e⟩ and ‖e‖² in terms of the integer data
  have inner_e : ∀ j : Fin C.N, inner ℝ (vec ev) (C.pt j - C.pt x) =
      (C.dotE x (C.eArr x k.coef) j : ℝ) / D := by
    intro j
    rw [Cfg.pt_sub, inner_vec, Cfg.dotE_eq]; push_cast
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun a _ => by simp only [hev, hE]; ring
  have norm_e : ‖vec ev‖ ^ 2 = (C.normE (C.eArr x k.coef) : ℝ) / (D * D) := by
    rw [norm_sq_vec, Cfg.normE_eq]; push_cast
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun a _ => by simp only [hev, hE]; ring
  -- the equidistance / Voronoi form: ‖(p x + e) − p j‖² = ‖e‖² − 2⟨e, q_j⟩ + ‖q_j‖²
  have dist_form : ∀ j : Fin C.N, ‖(C.pt x + vec ev) - C.pt j‖ ^ 2 =
      ‖vec ev‖ ^ 2 - 2 * ((C.dotE x (C.eArr x k.coef) j : ℝ) / D) + (C.sq x j : ℝ) := by
    intro j
    have : (C.pt x + vec ev) - C.pt j = vec ev - (C.pt j - C.pt x) := by abel
    rw [this, norm_sub_sq_real, inner_e, Cfg.norm_pt_sub_sq]
  have base : ‖(C.pt x + vec ev) - C.pt x‖ ^ 2 = ‖vec ev‖ ^ 2 := by rw [add_sub_cancel_left]
  refine qp_of_witness C.rad_nonneg (C.pt x + vec ev) ?_ ?_ ?_
  · rw [base, norm_e, C.rad_sq hd hn]
    have h1 : (C.r2d : ℝ) * C.normE (C.eArr x k.coef) ≤ C.r2n * (D * D) := by
      rw [hDdef]; exact_mod_cast hr
    have hrd : (0 : ℝ) < C.r2d := by exact_mod_cast hd
    rw [div_le_div_iff₀ (by positivity) hrd]
    linarith
  · intro v hv
    have h2 := heq v.val (Cfg.mem_toFS.1 hv)
    have h2' : (2 : ℝ) * C.dotE x (C.eArr x k.coef) v = D * C.sq x v := by
      rw [hDdef]; exact_mod_cast h2
    rw [base, dist_form v]
    have : (2 : ℝ) * ((C.dotE x (C.eArr x k.coef) v : ℝ) / D) = C.sq x v := by
      rw [mul_div_assoc', div_eq_iff hD.ne']; linarith
    linarith
  · intro z hz
    have h3 := hZ z.val hz
    have h3' : (2 : ℝ) * C.dotE x (C.eArr x k.coef) z ≤ D * C.sq x z := by
      rw [hDdef]; exact_mod_cast h3
    rw [base, dist_form z]
    have : (2 : ℝ) * ((C.dotE x (C.eArr x k.coef) z : ℝ) / D) ≤ C.sq x z := by
      rw [mul_div_assoc', div_le_iff₀ hD]; linarith
    linarith

/-! ## Rejection -/

/-- `List.lookup` on a list with distinct keys finds each entry. -/
theorem lookup_of_mem {l : List (ℕ × ℤ)} (hnd : (l.map Prod.fst).Nodup) {p : ℕ × ℤ}
    (hp : p ∈ l) : List.lookup p.1 l = some p.2 := by
  induction l with
  | nil => cases hp
  | cons q l ih =>
    rw [List.map_cons, List.nodup_cons] at hnd
    rcases List.mem_cons.1 hp with rfl | hp
    · simp [List.lookup]
    · have hne : p.1 ≠ q.1 := fun h => hnd.1 (h ▸ List.mem_map_of_mem hp)
      have := ih hnd.2 hp
      have hb : (p.1 == q.1) = false := beq_eq_false_iff_ne.2 hne
      simp only [List.lookup, hb, this]

/-- A sum over the vertices of a coefficient list (distinct keys `< N`) is the list sum. -/
theorem sum_keys {R : Type*} [AddCommMonoid R] {N : ℕ} {l : List (ℕ × ℤ)}
    (hnd : (l.map Prod.fst).Nodup) (hlt : ∀ p ∈ l, p.1 < N) (F : ℕ → ℤ → R) :
    ∑ i ∈ Finset.univ.filter (fun i : Fin N => i.val ∈ l.map Prod.fst),
        F i.val ((List.lookup i.val l).getD 0) = (l.map fun p => F p.1 p.2).sum := by
  set S := Finset.univ.filter (fun i : Fin N => i.val ∈ l.map Prod.fst)
  have hmap : S.map Fin.valEmbedding = (l.map Prod.fst).toFinset := by
    ext j
    simp only [S, Finset.mem_map, Finset.mem_filter, Finset.mem_univ, true_and,
      Fin.valEmbedding_apply, List.mem_toFinset]
    constructor
    · rintro ⟨i, hi, rfl⟩; exact hi
    · intro hj
      obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hj
      exact ⟨⟨p.1, hlt p hp⟩, List.mem_map_of_mem hp, rfl⟩
  have h1 := Finset.sum_map S Fin.valEmbedding (fun j => F j ((List.lookup j l).getD 0))
  simp only [Fin.valEmbedding_apply] at h1
  rw [← h1, hmap, List.sum_toFinset _ hnd, List.map_map]
  congr 1
  apply List.map_congr_left
  intro p hp
  simp [lookup_of_mem hnd hp]

theorem sqsum_cast (C : Cfg) (x : ℕ) (coef : List (ℕ × ℤ)) :
    (((coef.map (fun p => p.2 * C.sq x p.1)).sum : ℤ) : ℝ) =
      (coef.map fun p => (p.2 : ℝ) * C.sq x p.1).sum := by
  rw [Int.cast_list_sum, List.map_map]
  congr 1; apply List.map_congr_left; intro p _; simp

theorem evec_cast (C : Cfg) (x : ℕ) (coef : List (ℕ × ℤ)) (a : ℕ) :
    (C.evec x coef a : ℝ) = (coef.map fun p => (p.2 : ℝ) * C.q x p.1 a).sum := by
  rw [Cfg.evec, Int.cast_list_sum, List.map_map]
  congr 1; apply List.map_congr_left; intro p _; simp

/-- **A passing rejection check is a dual certificate**: the simplex is not in the alpha complex
(`DualAlpha.Spec.not_qp_of_dual`, weak duality, with the QP of `x ∈ σ` over all points). -/
theorem checkReject_sound {C : Cfg} (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {s : List ℕ}
    {x : Fin C.N} (hx : x.val ∈ s) {k : Cert} (h : C.checkReject s x k = true) :
    ¬ alphaMem C.pt C.rad (C.toFS s) := by
  rw [alphaMem_iff_qp (x := x) (Cfg.mem_toFS.2 hx)]
  simp only [Cfg.checkReject, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    Bool.or_eq_true, List.contains_iff_mem] at h
  obtain ⟨⟨⟨hden, hnd⟩, hall⟩, hval⟩ := h
  set D : ℝ := (k.den : ℝ) with hDdef
  have hD : (0 : ℝ) < D := by rw [hDdef]; exact_mod_cast hden
  have hlt : ∀ p ∈ k.coef, p.1 < C.N := fun p hp => (hall p hp).1
  set lk : ℕ → ℤ := fun j => (List.lookup j k.coef).getD 0 with hlk
  set K := Finset.univ.filter (fun i : Fin C.N => i.val ∈ k.coef.map Prod.fst) with hK
  set μ : Fin C.N → ℝ := fun i => -((lk i.val : ℝ) / D) with hμ
  refine not_qp_of_dual (Z := Set.univ) (K.filter (· ∈ C.toFS s)) (K.filter (· ∉ C.toFS s))
    (fun i hi => (Finset.mem_filter.1 hi).2) (fun _ _ => trivial) μ μ ?_ ?_
  · intro z hz
    obtain ⟨hzK, hzs⟩ := Finset.mem_filter.1 hz
    obtain ⟨p, hp, hpz⟩ := List.mem_map.1 (Finset.mem_filter.1 hzK).2
    have hp2 : p.2 ≤ 0 := by
      rcases (hall p hp).2 with h | h
      · exact absurd (Cfg.mem_toFS.2 (hpz ▸ h)) hzs
      · exact h
    have : lk z.val = p.2 := by simp only [hlk, ← hpz, lookup_of_mem hnd hp, Option.getD_some]
    simp only [hμ, this]
    have : (p.2 : ℝ) ≤ 0 := by exact_mod_cast hp2
    have : (p.2 : ℝ) / D ≤ 0 := div_nonpos_of_nonpos_of_nonneg this hD.le
    linarith
  · -- combine the two parts into a sum over the coefficient vertices
    rw [Finset.sum_filter_add_sum_filter_not, Finset.sum_filter_add_sum_filter_not]
    -- the vector part
    have hvec : ∑ i ∈ K, (2 * μ i) • (C.pt i - C.pt x) =
        vec (fun a => -(2 / D) * (C.evec x k.coef a : ℝ)) := by
      simp only [Cfg.pt_sub, vec, ← WithLp.toLp_smul, ← WithLp.toLp_sum]
      congr 1; funext a
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
      rw [evec_cast, ← sum_keys (R := ℝ) hnd hlt (fun j c => (c : ℝ) * (C.q x j a : ℝ)),
        Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [hμ, hlk]; ring
    have hscal : ∑ i ∈ K, μ i * ‖C.pt i - C.pt x‖ ^ 2 =
        -(1 / D) * ((k.coef.map (fun p => p.2 * C.sq x p.1)).sum : ℝ) := by
      rw [sqsum_cast, ← sum_keys (R := ℝ) hnd hlt (fun j c => (c : ℝ) * (C.sq x j : ℝ)),
        Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Cfg.norm_pt_sub_sq]; simp only [hμ, hlk]; ring
    rw [hvec, hscal, norm_sq_vec, C.rad_sq hd hn]
    have hnorm : ∑ a : Fin C.m, (-(2 / D) * (C.evec x k.coef a : ℝ)) ^ 2 =
        4 / (D * D) * (C.normE (C.eArr x k.coef) : ℝ) := by
      rw [Cfg.normE_eq]; push_cast; rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun a _ => by ring
    rw [hnorm]
    have hv : (C.r2n : ℝ) * (D * D) <
        C.r2d * (D * ((k.coef.map (fun p => p.2 * C.sq x p.1)).sum : ℝ) -
          C.normE (C.eArr x k.coef)) := by
      rw [hDdef]; exact_mod_cast hval
    have hrd : (0 : ℝ) < C.r2d := by exact_mod_cast hd
    set S : ℝ := ((k.coef.map (fun p => p.2 * C.sq x p.1)).sum : ℝ)
    set nE : ℝ := (C.normE (C.eArr x k.coef) : ℝ)
    have : -(4 / (D * D) * nE) / 4 - -(1 / D) * S = (D * S - nE) / (D * D) := by
      field_simp; ring
    rw [this, div_lt_div_iff₀ hrd (by positivity)]
    linarith

end DualAlpha
