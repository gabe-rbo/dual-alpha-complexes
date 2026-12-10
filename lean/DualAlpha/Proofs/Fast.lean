import DualAlpha.Proofs.Decide
import DualAlpha.Proofs.Trunc
import DualAlpha.Proofs.RejF

/-!
# The fast decider is sound (`decideFast_sound`)

* `checkAcceptW_sound` — a passing witness-description check is a witness of the QP over its
  constraint set (`accept_of`, `DualAlpha.Spec.qp_of_witness`): the `k` Cramer rows give the equalities
  (`dotE_wit`), the norm passes through the proved filter (`normOK_sound`), the Voronoi
  inequalities through the exact filter (`slackGe0_iff`).
* `checkRejectQ_eq` — the cached rejection check **is** `checkReject` (so `checkReject_sound`).
* `qp_lift` — **the restriction lemma**: with `τ ⊆ σ` a member containing `x` and `A ⊆ σ`, a QP
  over any `Z` that contains every `j ∉ σ` adjacent (alpha edge) to all of `τ` and within `2r` of
  all of `A` decides membership. It combines `DualAlpha.Spec.qp_restrict_link` (the link of `τ`) with the
  **common-ball** argument: a point `j` farther than `2r` from some `v ∈ σ` cannot be closer to a
  witness `y` than `σ`'s vertices, since `d(y, p_v) = d(y, p_x) ≤ r`.
* `decideFast_sound` — a verdict of `decideFast` is alpha membership whenever its (filtered)
  constraint set lifts (`qp_lift`): every verdict is a passing exact check.
-/

namespace DualAlpha

open DualAlpha.Spec

variable {C : Cfg}

/-! ## Cached vectors -/

theorem sumTo_congr {f g : ℕ → ℤ} {n : ℕ} (h : ∀ a < n, f a = g a) : sumTo f n = sumTo g n := by
  rw [sumTo_eq, sumTo_eq]
  exact Finset.sum_congr rfl fun a ha => h a (Finset.mem_range.1 ha)

theorem qvec_getD (C : Cfg) (x v : ℕ) {a : ℕ} (ha : a < C.m) : (C.qvec x v).getD a 0 = C.q x v a := by
  simp [Cfg.qvec, Array.getD, ha]

theorem dotA_qvec (C : Cfg) (x v : ℕ) (E : Array ℤ) : dotA C.m (C.qvec x v) E = C.dotE x E v :=
  sumTo_congr fun a ha => by rw [qvec_getD C x v ha]

theorem dotA_qvec_self (C : Cfg) (x v : ℕ) : dotA C.m (C.qvec x v) (C.qvec x v) = C.sq x v :=
  sumTo_congr fun a ha => by rw [qvec_getD C x v ha]

/-! ## Acceptance with an explicit witness -/

theorem dotE_sum (C : Cfg) (x : ℕ) (E : Array ℤ) (j : ℕ) :
    C.dotE x E j = ∑ a : Fin C.m, C.q x j a * E.getD a 0 := by
  rw [Cfg.dotE, sumTo_eq_fin]

theorem normE_sum (C : Cfg) (E : Array ℤ) :
    C.normE E = ∑ a : Fin C.m, E.getD a 0 * E.getD a 0 := by
  rw [Cfg.normE, sumTo_eq_fin]

/-- **Four exact facts make `E / den` a witness** of the QP of `x` over `Z`. -/
theorem accept_of (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {x : Fin C.N} {rest Z : List ℕ}
    {E : Array ℤ} {den : ℤ} (hden : 0 < den)
    (heq : ∀ v ∈ rest, 2 * C.dotE x E v = den * C.sq x v)
    (hr : C.r2d * C.normE E ≤ C.r2n * (den * den))
    (hZ : ∀ z ∈ Z, 2 * C.dotE x E z ≤ den * C.sq x z) :
    qpFeasible C.pt C.rad x (C.toFS (x.val :: rest)) {z | z.val ∈ Z} := by
  set D : ℝ := (den : ℝ) with hDdef
  have hD : (0 : ℝ) < D := by rw [hDdef]; exact_mod_cast hden
  set ev : Fin C.m → ℝ := fun a => (E.getD a 0 : ℝ) / D with hev
  have inner_e : ∀ j : Fin C.N, inner ℝ (vec ev) (C.pt j - C.pt x) = (C.dotE x E j : ℝ) / D := by
    intro j
    rw [Cfg.pt_sub, inner_vec, dotE_sum]; push_cast
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun a _ => by simp only [hev]; ring
  have norm_e : ‖vec ev‖ ^ 2 = (C.normE E : ℝ) / (D * D) := by
    rw [norm_sq_vec, normE_sum]; push_cast
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun a _ => by simp only [hev]; ring
  have dist_form : ∀ j : Fin C.N, ‖(C.pt x + vec ev) - C.pt j‖ ^ 2 =
      ‖vec ev‖ ^ 2 - 2 * ((C.dotE x E j : ℝ) / D) + (C.sq x j : ℝ) := by
    intro j
    have : (C.pt x + vec ev) - C.pt j = vec ev - (C.pt j - C.pt x) := by abel
    rw [this, norm_sub_sq_real, inner_e, Cfg.norm_pt_sub_sq]
  have base : ‖(C.pt x + vec ev) - C.pt x‖ ^ 2 = ‖vec ev‖ ^ 2 := by rw [add_sub_cancel_left]
  refine qp_of_witness C.rad_nonneg (C.pt x + vec ev) ?_ ?_ ?_
  · rw [base, norm_e, C.rad_sq hd hn]
    have h1 : (C.r2d : ℝ) * C.normE E ≤ C.r2n * (D * D) := by rw [hDdef]; exact_mod_cast hr
    have hrd : (0 : ℝ) < C.r2d := by exact_mod_cast hd
    rw [div_le_div_iff₀ (by positivity) hrd]
    linarith
  · intro v hv
    have hv' := Cfg.mem_toFS.1 hv
    rcases List.mem_cons.1 hv' with hvx | hvr
    · rw [show v = x from Fin.ext hvx]
    · have h2 := heq v.val hvr
      have h2' : (2 : ℝ) * C.dotE x E v = D * C.sq x v := by rw [hDdef]; exact_mod_cast h2
      rw [base, dist_form v]
      have : (2 : ℝ) * ((C.dotE x E v : ℝ) / D) = C.sq x v := by
        rw [mul_div_assoc', div_eq_iff hD.ne']; linarith
      linarith
  · intro z hz
    have h3' : (2 : ℝ) * C.dotE x E z ≤ D * C.sq x z := by rw [hDdef]; exact_mod_cast hZ z.val hz
    rw [base, dist_form z]
    have : (2 : ℝ) * ((C.dotE x E z : ℝ) / D) ≤ C.sq x z := by
      rw [mul_div_assoc', div_le_iff₀ hD]; linarith
    linarith

/-! ## The norm filter -/

theorem normS_toInt {f : Array Int64} {E : Array ℤ} {den : ℤ}
    (hf : (mkTrunc C).fOf C.m E den = some f) :
    ((mkTrunc C).normS C.m f).toInt =
      ∑ a ∈ Finset.range C.m, (|(f.getD a 0).toInt| + 1) * (|(f.getD a 0).toInt| + 1) := by
  obtain ⟨hok, -, hfa⟩ := Trunc.fOf_spec hf
  have hB := Trunc.B_le hok
  have hm := Trunc.mB hok
  have hXX : (2 : ℤ) ^ ((mkTrunc C).B + 1) * 2 ^ ((mkTrunc C).B + 1) * 4 =
      2 ^ (2 * (mkTrunc C).B + 4) := by rw [← pow_add]; ring_nf
  have hX : (2 : ℤ) ^ ((mkTrunc C).B + 1) ≤ 2 ^ 29 := pow_le_pow_right₀ (by norm_num) (by omega)
  have h1 : (1 : Int64).toInt = 1 := toInt_lit 1 (by norm_num)
  unfold Trunc.normS
  rw [sum64_toInt _ (fun a => (|(f.getD a 0).toInt| + 1) * (|(f.getD a 0).toInt| + 1))
    (2 ^ (2 * (mkTrunc C).B + 4))]
  · simp
  · intro a ha
    have hF := (hfa a ha).2
    rw [← (hfa a ha).1] at hF
    set F := (f.getD a 0).toInt
    set X : ℤ := 2 ^ ((mkTrunc C).B + 1)
    have hX0 : 0 < X := by positivity
    have hFa := abs_lt.1 hF
    have hab : (Trunc.abs64 (f.getD a 0)).toInt = |F| := toInt_abs64 (by
      have := (f.getD a 0).toInt_lt; have := (f.getD a 0).le_toInt; omega)
    have hF0 : 0 ≤ |F| := abs_nonneg _
    have hadd : (Trunc.abs64 (f.getD a 0) + 1).toInt = |F| + 1 := by
      rw [toInt_add_of, hab, h1] <;> rw [hab, h1] <;> omega
    have hsq : (|F| + 1) * (|F| + 1) ≤ X * X := mul_le_mul (by omega) (by omega) (by omega) hX0.le
    refine ⟨?_, ?_⟩
    · rw [toInt_mul_of, hadd] <;> rw [hadd] <;> nlinarith
    · rw [abs_of_nonneg (by positivity)]; nlinarith [mul_pos hX0 hX0]
  · simp only [Int64.toInt_zero, abs_zero, zero_add]
    nlinarith [Int.natCast_nonneg C.m]

/-- **A passing norm filter is the exact norm inequality** (`→`; the exact branch is the
inequality itself). -/
theorem normOK_sound (C : Cfg) (E : Array ℤ) (den : ℤ)
    (h : C.normOK (mkTrunc C) ((mkTrunc C).fOf C.m E den) E den = true) :
    C.r2d * C.normE E ≤ C.r2n * (den * den) := by
  unfold Cfg.normOK at h
  split at h
  swap
  · simpa using h
  next f hf =>
  simp only at h
  split_ifs at h with hle
  swap
  · simpa using h
  obtain ⟨hok, hden, hfa⟩ := Trunc.fOf_spec hf
  obtain ⟨-, -, hd, hn, -⟩ := Trunc.mkTrunc_ok hok
  have hS := normS_toInt hf
  have hm := Trunc.mB hok
  have hB := Trunc.B_le hok
  have h4 : (4 : Int64).toInt = 4 := toInt_lit 4 (by norm_num)
  set S := ∑ a ∈ Finset.range C.m, (|(f.getD a 0).toInt| + 1) * (|(f.getD a 0).toInt| + 1)
  have hSle : S ≤ C.m * 2 ^ (2 * (mkTrunc C).B + 2) := by
    have : ∀ a ∈ Finset.range C.m, (|(f.getD a 0).toInt| + 1) * (|(f.getD a 0).toInt| + 1) ≤
        2 ^ (2 * (mkTrunc C).B + 2) := by
      intro a ha
      have hF := (hfa a (Finset.mem_range.1 ha)).2
      rw [← (hfa a (Finset.mem_range.1 ha)).1] at hF
      have hXX : (2 : ℤ) ^ ((mkTrunc C).B + 1) * 2 ^ ((mkTrunc C).B + 1) =
          2 ^ (2 * (mkTrunc C).B + 2) := by rw [← pow_add]; ring_nf
      rw [← hXX]
      have := abs_nonneg (f.getD a 0).toInt
      exact mul_le_mul (by omega) (by omega) (by omega) (by positivity)
    calc S ≤ ∑ _a ∈ Finset.range C.m, (2 : ℤ) ^ (2 * (mkTrunc C).B + 2) := Finset.sum_le_sum this
      _ = C.m * 2 ^ (2 * (mkTrunc C).B + 2) := by simp
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun a _ => by positivity
  have hpow : (2 : ℤ) ^ (2 * (mkTrunc C).B + 4) = 4 * 2 ^ (2 * (mkTrunc C).B + 2) := by
    rw [show 2 * (mkTrunc C).B + 4 = (2 * (mkTrunc C).B + 2) + 2 by omega, pow_add]; ring
  have h4S : (4 * (mkTrunc C).normS C.m f).toInt = 4 * S := by
    rw [toInt_mul_of, h4, hS] <;> rw [h4, hS] <;> nlinarith
  rw [Int64.le_iff_toInt_le, h4S, Trunc.R64_toInt hok] at hle
  have hle' : 4 * S ≤ 4 * C.r2n / (C.r2d * 4 ^ (mkTrunc C).w) := le_trans hle (min_le_left _ _)
  set P : ℤ := 2 ^ (mkTrunc C).w
  have hP : (0 : ℤ) < P := by positivity
  have hP4 : (4 : ℤ) ^ (mkTrunc C).w = P * P := by
    simp only [P]; rw [← mul_pow]; norm_num
  have hDP : 0 < den * P := mul_pos hden hP
  -- 4 S r2d P² ≤ 4 r2n
  have hR : 4 * S * (C.r2d * (P * P)) ≤ 4 * C.r2n := by
    rw [hP4] at hle'
    have := Int.ediv_mul_le (4 * C.r2n) (show C.r2d * (P * P) ≠ 0 by positivity)
    nlinarith [mul_le_mul_of_nonneg_right hle' (show (0 : ℤ) ≤ C.r2d * (P * P) by positivity)]
  -- ‖E‖² ≤ (den P)² S
  have hcoord : ∀ a ∈ Finset.range C.m, E.getD a 0 * E.getD a 0 ≤
      (den * P) * (den * P) * ((|(f.getD a 0).toInt| + 1) * (|(f.getD a 0).toInt| + 1)) := by
    intro a ha
    have hfe := (hfa a (Finset.mem_range.1 ha)).1
    set F := (f.getD a 0).toInt
    have hE : E.getD a 0 = den * P * F + E.getD a 0 % (den * P) := by
      rw [hfe]; exact (Int.mul_ediv_add_emod _ _).symm
    have hφ0 : 0 ≤ E.getD a 0 % (den * P) := Int.emod_nonneg _ hDP.ne'
    have hφ1 : E.getD a 0 % (den * P) < den * P := Int.emod_lt_of_pos _ hDP
    have habs : |E.getD a 0| ≤ den * P * (|F| + 1) := by
      rw [hE, abs_le]
      constructor
      · rcases le_or_gt 0 F with h0 | h0
        · rw [abs_of_nonneg h0]; nlinarith
        · rw [abs_of_neg h0]; nlinarith
      · rcases le_or_gt 0 F with h0 | h0
        · rw [abs_of_nonneg h0]; nlinarith
        · rw [abs_of_neg h0]; nlinarith
    have := mul_self_le_mul_self (abs_nonneg _) habs
    rw [abs_mul_abs_self] at this
    nlinarith
  have hnorm : C.normE E ≤ (den * P) * (den * P) * S := by
    rw [Cfg.normE, sumTo_eq, Finset.mul_sum]
    exact Finset.sum_le_sum hcoord
  have hden2 : 0 ≤ den * den := by positivity
  calc C.r2d * C.normE E ≤ C.r2d * ((den * P) * (den * P) * S) := by gcongr
    _ = (den * den) * (S * (C.r2d * (P * P))) := by ring
    _ ≤ (den * den) * C.r2n := by gcongr; linarith
    _ = C.r2n * (den * den) := by ring

/-! ## Acceptance with a witness description -/

theorem wit_getE (W : Wit) {m a : ℕ} (ha : a < m) : (W.E m).getD a 0 = W.Ec a := by
  simp [Wit.E, Array.getD, ha]

/-- `⟨q_v, E⟩ = 2δ ⟨q_v, u'⟩ + Σ_i q_v,J_i y_i` when every `J_i < m`. -/
theorem dotE_wit (C : Cfg) (x v : ℕ) (W : Wit) (hJ : ∀ i < W.J.size, W.J.getD i 0 < C.m) :
    C.dotE x (W.E C.m) v = 2 * W.δ * sumTo (fun a => C.q x v a * W.uz a) C.m +
      sumTo (fun i => C.q x v (W.J.getD i 0) * W.y.getD i 0) W.J.size := by
  rw [Cfg.dotE, sumTo_eq, sumTo_eq, sumTo_eq]
  rw [Finset.sum_congr rfl fun a ha => by rw [wit_getE W (Finset.mem_range.1 ha)]]
  simp only [Wit.Ec, sumTo_eq, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
  congr 1
  · exact Finset.sum_congr rfl fun a _ => by ring
  · rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i hi => ?_
    have hJi := hJ i (Finset.mem_range.1 hi)
    rw [Finset.sum_eq_single (W.J.getD i 0)]
    · simp
    · intro b _ hb
      rw [if_neg (by simpa using Ne.symm hb)]; ring
    · intro h; exact absurd (Finset.mem_range.2 hJi) h

/-- **A passing witness-description check is a witness** of the QP of `x` over `Z`: the `k`
Cramer rows give the `m`-dimensional equalities (`dotE_wit`). -/
theorem checkAcceptW_sound (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {x : Fin C.N} {rest Z : List ℕ}
    {W : Wit} (h : C.checkAcceptW (mkTrunc C) x rest Z W = true) :
    qpFeasible C.pt C.rad x (C.toFS (x.val :: rest)) {z | z.val ∈ Z} := by
  simp only [Cfg.checkAcceptW, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    beq_iff_eq, Array.all_eq_true] at h
  obtain ⟨⟨⟨hδ, hJ⟩, hrows⟩, hnorm, hZ⟩ := h
  have hJ' : ∀ i < W.J.size, W.J.getD i 0 < C.m := by
    intro i hi
    have := hJ i hi
    simpa [Array.getD, hi] using this
  have huz : ∀ v, dotA C.m (C.qvec x v) ((Array.range C.m).map W.uz) =
      sumTo (fun a => C.q x v a * W.uz a) C.m := fun v =>
    sumTo_congr fun a ha => by rw [qvec_getD C x v ha]; simp [Array.getD, ha]
  refine accept_of hd hn (by omega) (fun v hv => ?_) (normOK_sound C _ _ hnorm)
    (fun z hz => by have := hZ z hz; rw [slackGe0_iff, decide_eq_true_eq] at this; exact this)
  have hr := hrows v hv
  rw [dotA_qvec_self, huz] at hr
  have hl : sumTo (fun i => (C.qvec x v).getD (W.J.getD i 0) 0 * W.y.getD i 0) W.J.size =
      sumTo (fun i => C.q x v (W.J.getD i 0) * W.y.getD i 0) W.J.size :=
    sumTo_congr fun i hi => by rw [qvec_getD C x v (hJ' i hi)]
  rw [hl] at hr
  rw [dotE_wit C x v W hJ', hr]
  ring

/-! ## Rejection with cached vectors -/

theorem checkRejectQ_eq (C : Cfg) (s : List ℕ) (x : ℕ) (k : Cert) :
    C.checkRejectQ s x k = C.checkReject s x k := by
  unfold Cfg.checkRejectQ Cfg.checkReject
  have hE : ∀ a < C.m, ((Array.range C.m).map fun a =>
      ((k.coef.map fun p => (p.2, C.qvec x p.1)).map fun t => t.1 * t.2.getD a 0).sum).getD a 0 =
      (C.eArr x k.coef).getD a 0 := by
    intro a ha
    rw [Cfg.eArr_getD C x k.coef ha]
    have hl : ∀ (F : ℕ → ℤ), ((Array.range C.m).map F).getD a 0 = F a := by
      intro F; simp [Array.getD, ha]
    rw [hl, Cfg.evec, List.map_map]
    congr 1
    apply List.map_congr_left
    intro p _
    show p.2 * (C.qvec x p.1).getD a 0 = p.2 * C.q x p.1 a
    rw [qvec_getD C x p.1 ha]
  have hn : dotA C.m ((Array.range C.m).map fun a =>
      ((k.coef.map fun p => (p.2, C.qvec x p.1)).map fun t => t.1 * t.2.getD a 0).sum)
      ((Array.range C.m).map fun a =>
      ((k.coef.map fun p => (p.2, C.qvec x p.1)).map fun t => t.1 * t.2.getD a 0).sum) =
      C.normE (C.eArr x k.coef) :=
    sumTo_congr fun a ha => by rw [hE a ha]
  have hs : ((k.coef.map fun p => (p.2, C.qvec x p.1)).map fun t => t.1 * dotA C.m t.2 t.2).sum =
      (k.coef.map fun p => p.2 * C.sq x p.1).sum := by
    rw [List.map_map]; congr 1; apply List.map_congr_left; intro p _
    simp [dotA_qvec_self]
  simp only [hn, hs]

/-! ## The restriction lemma -/

/-- **Restriction (link of a member face + common `2r` ball).** -/
theorem qp_lift {ι E : Type*} [Fintype ι] [DecidableEq ι] [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {p : ι → E} {r : ℝ} {x : ι} {σ τ A : Finset ι} {Z : Set ι}
    (hxτ : x ∈ τ) (hτσ : τ ⊆ σ) (hτ : alphaMem p r τ) (hA : A ⊆ σ)
    (hZ : ∀ j, (∀ u ∈ τ, alphaMem p r {u, j}) → (∀ v ∈ A, dist (p j) (p v) ≤ 2 * r) → j ∉ σ →
      j ∈ Z)
    (h : qpFeasible p r x σ Z) : alphaMem p r σ := by
  have hxσ : x ∈ σ := hτσ hxτ
  rw [alphaMem_iff_qp hxσ]
  refine (qp_restrict_link hxτ hτσ hτ link_subset_common).1 ?_
  obtain ⟨y, hyr, heq, hz⟩ := h
  refine ⟨y, hyr, heq, fun j hj => ?_⟩
  by_cases hjσ : j ∈ σ
  · exact (heq j hjσ).ge
  · by_cases hfar : ∃ v ∈ A, 2 * r < dist (p j) (p v)
    · obtain ⟨v, hvA, hv⟩ := hfar
      have h1 := heq v (hA hvA)
      have h2 := dist_triangle (p j) y (p v)
      rw [dist_comm (p j) y] at h2
      linarith
    · push Not at hfar
      exact hz j (hZ j hj hfar hjσ)

/-! ## The fast decider -/

theorem fastVerdictH_spec (hd : 0 < C.r2d) {x : ℕ} {rest Zc s : List ℕ} {ho : Option Hint}
    {b : Bool} (h : C.fastVerdictH (mkTrunc C) x rest Zc s ho = some b) :
    (b = false ∧ ∃ k, C.checkReject s x k = true) ∨
      (b = true ∧ ∃ W, C.checkAcceptW (mkTrunc C) x rest Zc W = true) := by
  unfold Cfg.fastVerdictH at h
  split at h
  · cases h
  · split_ifs at h with h1 h2 h3
    · cases h; exact Or.inl ⟨rfl, _, checkRejectF_sound hd h2⟩
    · cases h; rw [checkRejectQ_eq] at h3; exact Or.inl ⟨rfl, _, h3⟩
    · split at h
      · split_ifs at h with h4
        cases h; exact Or.inr ⟨rfl, _, h4⟩
      · cases h

/-- **Soundness of the fast decider**: a verdict is alpha membership, given that its filtered
constraint set lifts (`hlift`, discharged by `qp_lift` at each use). -/
theorem decideFastH_sound (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {hf : HintFn} {Z : List ℕ}
    {x : Fin C.N} {rest : List ℕ}
    (hlift : qpFeasible C.pt C.rad x (C.toFS (x.val :: rest))
      {z | z.val ∈ Z.filter (fun z => !rest.contains z && z != x.val)} →
        alphaMem C.pt C.rad (C.toFS (x.val :: rest)))
    {b : Bool} (h : C.decideFastH (mkTrunc C) hf Z (x.val :: rest) = some b) :
    (b = true ↔ alphaMem C.pt C.rad (C.toFS (x.val :: rest))) := by
  cases rest with
  | nil =>
    simp only [Cfg.decideFastH, Option.some.injEq] at h
    subst h
    simp only [true_iff, toFS_singleton]
    exact alphaMem_singleton C x
  | cons y ys =>
    have hxs : x.val ∈ x.val :: y :: ys := List.mem_cons_self
    simp only [Cfg.decideFastH] at h
    split at h
    · next b' hb =>
      cases h
      rcases fastVerdictH_spec hd hb with ⟨rfl, k, hk⟩ | ⟨rfl, W, hk⟩
      · simp only [Bool.false_eq_true, false_iff]
        exact checkReject_sound hd hn hxs hk
      · simp only [true_iff]
        exact hlift (checkAcceptW_sound hd hn hk)
    · -- the exact path of the first version on the same constraints
      simp only [Cfg.decideWith] at h
      have key : ∃ ko, C.verdict (x.val :: y :: ys) x.val
          ((Z.filter fun z => !(y :: ys).contains z && z != x.val)) ko = some b := by
        split at h
        · next b' hb => exact ⟨_, hb.trans h⟩
        · exact ⟨_, h⟩
      obtain ⟨ko, hko⟩ := key
      cases b with
      | false =>
        simp only [Bool.false_eq_true, false_iff]
        exact verdict_false hd hn hxs hko
      | true =>
        simp only [true_iff]
        exact hlift (verdict_true hd hn hko)

/-- **Soundness of the fast decider** with the default hint source. -/
theorem decideFast_sound (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {Z : List ℕ} {x : Fin C.N}
    {rest : List ℕ}
    (hlift : qpFeasible C.pt C.rad x (C.toFS (x.val :: rest))
      {z | z.val ∈ Z.filter (fun z => !rest.contains z && z != x.val)} →
        alphaMem C.pt C.rad (C.toFS (x.val :: rest)))
    {b : Bool} (h : C.decideFast (mkTrunc C) Z (x.val :: rest) = some b) :
    (b = true ↔ alphaMem C.pt C.rad (C.toFS (x.val :: rest))) :=
  decideFastH_sound hd hn hlift h

/-- Every verdict of the top-down decider is the verdict of the fast decider on the same
hint source and constraints (it only declines some cliques). -/
theorem decideAccH_some {T : Trunc} {hf : HintFn} {Z s : List ℕ} {b : Bool}
    (h : C.decideAccH T hf Z s = some b) : C.decideFastH T hf Z s = some b := by
  unfold Cfg.decideAccH at h
  unfold Cfg.decideFastH
  split at h
  · exact h
  · exact h
  · dsimp only at h ⊢
    split_ifs at h
    exact h

/-- **Soundness of the top-down decider** (`decideAccH_some`, `decideFastH_sound`). -/
theorem decideAccH_sound (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {hf : HintFn} {Z : List ℕ}
    {x : Fin C.N} {rest : List ℕ}
    (hlift : qpFeasible C.pt C.rad x (C.toFS (x.val :: rest))
      {z | z.val ∈ Z.filter (fun z => !rest.contains z && z != x.val)} →
        alphaMem C.pt C.rad (C.toFS (x.val :: rest)))
    {b : Bool} (h : C.decideAccH (mkTrunc C) hf Z (x.val :: rest) = some b) :
    (b = true ↔ alphaMem C.pt C.rad (C.toFS (x.val :: rest))) :=
  decideFastH_sound hd hn hlift (decideAccH_some h)

end DualAlpha
