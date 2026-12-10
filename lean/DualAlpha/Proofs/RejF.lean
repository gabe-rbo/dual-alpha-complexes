import DualAlpha.Proofs.Trunc
import DualAlpha.Exec.RejF

/-!
# The rejection filter is sound (`checkRejectF_sound`)

* `rej_math` — pure integer algebra: with `q = U q̂ + δ`, `|δ| < U`,
  `U² (den Â − Q̂ − den Err₁ − Err₂) ≤ den Σ_j c_j ‖q_j‖² − ‖Σ_j c_j q_j‖²`.
* the `Int64` evaluation of `rejF` is the integer one under its guards (`sum64_toInt`: every
  partial sum stays below `2^62`).
* `checkRejectF_sound` — a passing filtered check is a passing `checkReject` (hence
  `checkReject_sound`, weak duality).
-/

namespace DualAlpha

open DualAlpha.Trunc

/-! ## Integer algebra -/

theorem sq_dev (U qh δ : ℤ) (hδ : |δ| < U) :
    U ^ 2 * qh ^ 2 - U ^ 2 * (2 * |qh| + 1) ≤ (U * qh + δ) ^ 2 := by
  have h1 : |qh * δ| ≤ |qh| * U := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left hδ.le (abs_nonneg _)
  have h2 := abs_le.1 h1
  have hU : 0 ≤ U := le_trans (abs_nonneg _) hδ.le
  nlinarith [sq_nonneg δ, abs_nonneg qh]

theorem sq_dev' (U qh δ : ℤ) (hδ : |δ| < U) :
    (U * qh + δ) ^ 2 ≤ U ^ 2 * qh ^ 2 + U ^ 2 * (2 * |qh| + 1) := by
  have h1 : |qh * δ| ≤ |qh| * U := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left hδ.le (abs_nonneg _)
  have h2 := abs_le.1 h1
  have hU : 0 ≤ U := le_trans (abs_nonneg _) hδ.le
  have hδ2 : δ ^ 2 ≤ U ^ 2 := by
    have := abs_le.1 hδ.le; nlinarith
  nlinarith [abs_nonneg qh]

/-- **The error bound of the filter**, in integers. -/
theorem rej_math (n m : ℕ) (c : ℕ → ℤ) (q qh : ℕ → ℕ → ℤ) (U den : ℤ) (hU : 0 < U)
    (hden : 0 < den) (hdec : ∀ j < n, ∀ a < m, |q j a - U * qh j a| < U) :
    let A := ∑ j ∈ Finset.range n, c j * ∑ a ∈ Finset.range m, qh j a * qh j a
    let Eh := fun a => ∑ j ∈ Finset.range n, c j * qh j a
    let Q2 := ∑ a ∈ Finset.range m, Eh a * Eh a
    let S := ∑ j ∈ Finset.range n, |c j|
    let Err1 := ∑ j ∈ Finset.range n, |c j| * ∑ a ∈ Finset.range m, (2 * |qh j a| + 1)
    let Err2 := ∑ a ∈ Finset.range m, (2 * |Eh a| * S + S * S)
    U ^ 2 * (den * A - Q2 - den * Err1 - Err2) ≤
      den * (∑ j ∈ Finset.range n, c j * ∑ a ∈ Finset.range m, q j a * q j a) -
        ∑ a ∈ Finset.range m, (∑ j ∈ Finset.range n, c j * q j a) * (∑ j ∈ Finset.range n, c j * q j a) := by
  intro A Eh Q2 S Err1 Err2
  set δ := fun j a => q j a - U * qh j a with hδdef
  have hq : ∀ j a, q j a = U * qh j a + δ j a := fun j a => by simp [δ]
  -- (i) the weighted squared norms
  have h1 : ∀ j ∈ Finset.range n, c j * (U ^ 2 * ∑ a ∈ Finset.range m, qh j a * qh j a) -
      |c j| * (U ^ 2 * ∑ a ∈ Finset.range m, (2 * |qh j a| + 1)) ≤
      c j * ∑ a ∈ Finset.range m, q j a * q j a := by
    intro j hj
    have hlo : U ^ 2 * ∑ a ∈ Finset.range m, qh j a * qh j a -
        U ^ 2 * ∑ a ∈ Finset.range m, (2 * |qh j a| + 1) ≤ ∑ a ∈ Finset.range m, q j a * q j a := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_le_sum fun a ha => ?_
      have := sq_dev U (qh j a) (δ j a) (hdec j (Finset.mem_range.1 hj) a (Finset.mem_range.1 ha))
      rw [hq j a]; nlinarith
    have hhi : ∑ a ∈ Finset.range m, q j a * q j a ≤ U ^ 2 * ∑ a ∈ Finset.range m, qh j a * qh j a +
        U ^ 2 * ∑ a ∈ Finset.range m, (2 * |qh j a| + 1) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun a ha => ?_
      have := sq_dev' U (qh j a) (δ j a) (hdec j (Finset.mem_range.1 hj) a (Finset.mem_range.1 ha))
      rw [hq j a]; nlinarith
    rcases le_or_gt 0 (c j) with hc | hc
    · rw [abs_of_nonneg hc]; nlinarith
    · rw [abs_of_neg hc]; nlinarith
  have hA : U ^ 2 * (den * A) - U ^ 2 * (den * Err1) ≤
      den * ∑ j ∈ Finset.range n, c j * ∑ a ∈ Finset.range m, q j a * q j a := by
    have := Finset.sum_le_sum h1
    rw [Finset.sum_sub_distrib] at this
    have e1 : ∑ j ∈ Finset.range n, c j * (U ^ 2 * ∑ a ∈ Finset.range m, qh j a * qh j a) = U ^ 2 * A := by
      simp only [A, Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
    have e2 : ∑ j ∈ Finset.range n, |c j| * (U ^ 2 * ∑ a ∈ Finset.range m, (2 * |qh j a| + 1)) =
        U ^ 2 * Err1 := by
      simp only [Err1, Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
    rw [e1, e2] at this
    nlinarith
  -- (ii) the norm of E
  have h2 : ∀ a ∈ Finset.range m, (∑ j ∈ Finset.range n, c j * q j a) * (∑ j ∈ Finset.range n, c j * q j a) ≤
      U ^ 2 * (Eh a * Eh a) + U ^ 2 * (2 * |Eh a| * S + S * S) := by
    intro a ha
    set Δ := ∑ j ∈ Finset.range n, c j * δ j a
    have hE : ∑ j ∈ Finset.range n, c j * q j a = U * Eh a + Δ := by
      simp only [Eh, Δ, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by rw [hq j a]; ring
    have hΔ : |Δ| ≤ U * S := by
      calc |Δ| ≤ ∑ j ∈ Finset.range n, |c j * δ j a| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ j ∈ Finset.range n, |c j| * U := Finset.sum_le_sum fun j hj => by
            rw [abs_mul]
            exact mul_le_mul_of_nonneg_left
              (hdec j (Finset.mem_range.1 hj) a (Finset.mem_range.1 ha)).le (abs_nonneg _)
        _ = U * S := by simp only [S, Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
    rw [hE]
    have hS : 0 ≤ S := Finset.sum_nonneg fun _ _ => abs_nonneg _
    have h3 : |Eh a * Δ| ≤ |Eh a| * (U * S) := by
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left hΔ (abs_nonneg _)
    have h4 := abs_le.1 h3
    have h5 : Δ * Δ ≤ (U * S) * (U * S) := by
      have := abs_le.1 hΔ; nlinarith [abs_nonneg Δ]
    nlinarith [abs_nonneg (Eh a)]
  have hN : ∑ a ∈ Finset.range m, (∑ j ∈ Finset.range n, c j * q j a) * (∑ j ∈ Finset.range n, c j * q j a) ≤
      U ^ 2 * Q2 + U ^ 2 * Err2 := by
    have := Finset.sum_le_sum h2
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at this
    exact this
  nlinarith

/-! ## The `Int64` evaluation -/

theorem list_sum_eq_range {α : Type*} (l : List α) (f : α → ℤ) (d : α) :
    (l.map f).sum = ∑ j ∈ Finset.range l.length, f (l.getD j d) := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.map_cons, List.sum_cons, ih, List.length_cons, Finset.sum_range_succ']
    simp [add_comm]

theorem toInt_ofInt_small {v : ℤ} (h : |v| ≤ 2 ^ 62) : (Int64.ofInt v).toInt = v :=
  toInt_ofInt_of (by have := abs_le.1 h; linarith) (by have := abs_le.1 h; linarith)

theorem mul_toInt_small {a b : Int64} {A B : ℤ} (ha : |a.toInt| ≤ A) (hb : |b.toInt| ≤ B)
    (hAB : A * B ≤ 2 ^ 62) : (a * b).toInt = a.toInt * b.toInt := by
  have h : |a.toInt * b.toInt| ≤ A * B := by
    rw [abs_mul]; exact mul_le_mul ha hb (abs_nonneg _) (le_trans (abs_nonneg _) ha)
  have := abs_le.1 h
  exact toInt_mul_of (by linarith) (by linarith)

theorem add_toInt_small {a b : Int64} (ha : |a.toInt| ≤ 2 ^ 61) (hb : |b.toInt| ≤ 2 ^ 61) :
    (a + b).toInt = a.toInt + b.toInt := by
  have := abs_le.1 ha; have := abs_le.1 hb
  exact toInt_add_of (by linarith) (by linarith)

theorem sub_toInt_small {a b : Int64} (ha : |a.toInt| ≤ 2 ^ 61) (hb : |b.toInt| ≤ 2 ^ 62) :
    (a - b).toInt = a.toInt - b.toInt := by
  have := abs_le.1 ha; have := abs_le.1 hb
  exact toInt_sub_of (by linarith) (by norm_num at *; linarith)

theorem abs64_toInt_small {a : Int64} (ha : |a.toInt| ≤ 2 ^ 62) : (abs64 a).toInt = |a.toInt| :=
  toInt_abs64 (by have := abs_le.1 ha; linarith)

/-- `sum64` of small terms, with the bound of the result. -/
theorem sum64_small (f : ℕ → Int64) (g : ℕ → ℤ) (M : ℤ) (n : ℕ) (hn : (n : ℤ) * M ≤ 2 ^ 62)
    (hf : ∀ a < n, (f a).toInt = g a ∧ |g a| ≤ M) :
    (sum64 f n 0).toInt = ∑ a ∈ Finset.range n, g a ∧
      |∑ a ∈ Finset.range n, g a| ≤ n * M := by
  have hM : 0 ≤ M ∨ n = 0 := by
    rcases Nat.eq_zero_or_pos n with h | h
    · exact Or.inr h
    · exact Or.inl (le_trans (abs_nonneg _) (hf 0 h).2)
  refine ⟨?_, ?_⟩
  · rw [sum64_toInt f g M n 0 hf (by simp; linarith)]; simp
  · calc |∑ a ∈ Finset.range n, g a| ≤ ∑ a ∈ Finset.range n, |g a| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _a ∈ Finset.range n, M := Finset.sum_le_sum fun a ha => (hf a (Finset.mem_range.1 ha)).2
      _ = n * M := by simp

/-! ## The filtered rejection check -/

theorem dec_bound (a b U : ℤ) (hU : 0 < U) : |(a - b) - U * (a / U - b / U)| < U := by
  have e1 := Int.mul_ediv_add_emod a U
  have e2 := Int.mul_ediv_add_emod b U
  have r1 := Int.emod_nonneg a hU.ne'
  have r2 := Int.emod_nonneg b hU.ne'
  have r3 := Int.emod_lt_of_pos a hU
  have r4 := Int.emod_lt_of_pos b hU
  have : (a - b) - U * (a / U - b / U) = a % U - b % U := by linarith
  rw [this, abs_lt]; constructor <;> linarith

theorem mkTrunc_ct2 (C : Cfg) (i : ℕ) :
    (mkTrunc C).ct2.getD i 0 = C.xs.getD i 0 / 2 ^ ((mkTrunc C).w + (mkTrunc C).s) := by
  show (C.xs.map (· / (2 : ℤ) ^ ((mkTrunc C).w + (mkTrunc C).s))).getD i 0 = _
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_map]
  cases h : C.xs[i]? <;> simp

theorem mkTrunc_rho (C : Cfg) : (mkTrunc C).rho = C.r2n / (C.r2d *
    (2 ^ ((mkTrunc C).w + (mkTrunc C).s) * 2 ^ ((mkTrunc C).w + (mkTrunc C).s))) := rfl

set_option maxHeartbeats 8000000 in
/-- **A passing filtered rejection check is a passing exact one.** -/
theorem checkRejectF_sound {C : Cfg} (hd : 0 < C.r2d) {s : List ℕ} {x : ℕ} {k : Cert}
    (h : C.checkRejectF (mkTrunc C) s x k = true) : C.checkReject s x k = true := by
  simp only [Cfg.checkRejectF, Bool.and_eq_true] at h
  obtain ⟨⟨⟨h0, hnd⟩, hall⟩, hF⟩ := h
  simp only [Cfg.checkReject, Bool.and_eq_true, h0, hnd, hall, true_and, decide_eq_true_eq]
  set T := mkTrunc C
  set vs := (k.coef.map Prod.fst).toArray
  set cs := (k.coef.map Prod.snd).toArray
  have hden : 0 < k.den := by simpa using h0
  unfold rejF at hF
  split_ifs at hF with hg
  simp only [rejGuard, Bool.and_eq_true, decide_eq_true_eq, Array.all_eq_true, List.all_eq_true,
    List.mem_range] at hg
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨hm, hn⟩, hcs⟩, -⟩, hdle⟩, hr0⟩, hr1⟩, hcb⟩, hqb⟩ := hg
  set n := vs.size
  have hnlen : n = k.coef.length := by simp [n, vs]
  set m := C.m
  set U : ℤ := 2 ^ (T.w + T.s) with hUdef
  have hU : 0 < U := by positivity
  set cj : ℕ → ℤ := fun j => cs.getD j 0
  set qj : ℕ → ℕ → ℤ := fun j a => T.qh m x (vs.getD j 0) a
  have hcj : ∀ j < n, |cj j| ≤ 2 ^ 10 := by
    intro j hj
    have hj' : j < cs.size := by rw [hcs]; exact hj
    have := hcb j hj'
    simp only [cj, Array.getD, hj', dite_true]
    rw [Int.abs_eq_natAbs]; exact_mod_cast this
  have hqj : ∀ j < n, ∀ a < m, |qj j a| ≤ 2 ^ 15 := by
    intro j hj a ha
    have := hqb j hj a ha
    simp only [qj]; rw [Int.abs_eq_natAbs]; exact_mod_cast this
  have hn16 : (n : ℤ) ≤ 16 := by exact_mod_cast hn
  have hm16 : (m : ℤ) ≤ 16 := by exact_mod_cast hm
  -- the Int64 values
  have ec : ∀ j < n, (Int64.ofInt (cs.getD j 0)).toInt = cj j ∧ |cj j| ≤ 2 ^ 10 :=
    fun j hj => ⟨toInt_ofInt_small (le_trans (hcj j hj) (by norm_num)), hcj j hj⟩
  have eq : ∀ j < n, ∀ a < m, (Int64.ofInt (T.qh m x (vs.getD j 0) a)).toInt = qj j a :=
    fun j hj a ha => toInt_ofInt_small (le_trans (hqj j hj a ha) (by norm_num))
  -- inner sums
  have eIn1 : ∀ j < n, (sum64 (fun a => Int64.ofInt (T.qh m x (vs.getD j 0) a) *
      Int64.ofInt (T.qh m x (vs.getD j 0) a)) m 0).toInt = ∑ a ∈ Finset.range m, qj j a * qj j a ∧
      |∑ a ∈ Finset.range m, qj j a * qj j a| ≤ m * 2 ^ 30 := by
    intro j hj
    refine sum64_small _ _ (2 ^ 30) m (by nlinarith) fun a ha => ?_
    have hq := hqj j hj a ha
    refine ⟨?_, ?_⟩
    · rw [mul_toInt_small (A := 2 ^ 15) (B := 2 ^ 15) (by rw [eq j hj a ha]; exact hq)
        (by rw [eq j hj a ha]; exact hq) (by norm_num), eq j hj a ha]
    · rw [abs_mul]; nlinarith [abs_nonneg (qj j a)]
  have eA := sum64_small (fun j => Int64.ofInt (cs.getD j 0) * sum64 (fun a =>
      Int64.ofInt (T.qh m x (vs.getD j 0) a) * Int64.ofInt (T.qh m x (vs.getD j 0) a)) m 0)
    (fun j => cj j * ∑ a ∈ Finset.range m, qj j a * qj j a) (2 ^ 44) n (by nlinarith) (by
      intro j hj
      obtain ⟨i1, i2⟩ := eIn1 j hj
      have hi : |∑ a ∈ Finset.range m, qj j a * qj j a| ≤ 2 ^ 34 := le_trans i2 (by nlinarith)
      refine ⟨?_, ?_⟩
      · rw [mul_toInt_small (A := 2 ^ 10) (B := 2 ^ 34) (by rw [(ec j hj).1]; exact hcj j hj)
          (by rw [i1]; exact hi) (by norm_num), (ec j hj).1, i1]
      · rw [abs_mul]
        calc |cj j| * |∑ a ∈ Finset.range m, qj j a * qj j a| ≤ 2 ^ 10 * 2 ^ 34 :=
              mul_le_mul (hcj j hj) hi (abs_nonneg _) (by norm_num)
          _ = 2 ^ 44 := by norm_num)
  have eEh : ∀ a < m, (sum64 (fun j => Int64.ofInt (cs.getD j 0) *
      Int64.ofInt (T.qh m x (vs.getD j 0) a)) n 0).toInt = ∑ j ∈ Finset.range n, cj j * qj j a ∧
      |∑ j ∈ Finset.range n, cj j * qj j a| ≤ n * 2 ^ 25 := by
    intro a ha
    refine sum64_small _ _ (2 ^ 25) n (by nlinarith) fun j hj => ?_
    refine ⟨?_, ?_⟩
    · rw [mul_toInt_small (A := 2 ^ 10) (B := 2 ^ 15) (by rw [(ec j hj).1]; exact hcj j hj)
        (by rw [eq j hj a ha]; exact hqj j hj a ha) (by norm_num), (ec j hj).1, eq j hj a ha]
    · rw [abs_mul]
      calc |cj j| * |qj j a| ≤ 2 ^ 10 * 2 ^ 15 :=
            mul_le_mul (hcj j hj) (hqj j hj a ha) (abs_nonneg _) (by norm_num)
        _ = 2 ^ 25 := by norm_num
  set Eh := fun a => ∑ j ∈ Finset.range n, cj j * qj j a
  have hEh : ∀ a < m, |Eh a| ≤ 2 ^ 29 := fun a ha => le_trans (eEh a ha).2 (by nlinarith)
  have eQ2 := sum64_small (fun a => sum64 (fun j => Int64.ofInt (cs.getD j 0) *
      Int64.ofInt (T.qh m x (vs.getD j 0) a)) n 0 * sum64 (fun j => Int64.ofInt (cs.getD j 0) *
      Int64.ofInt (T.qh m x (vs.getD j 0) a)) n 0) (fun a => Eh a * Eh a) (2 ^ 58) m
    (by nlinarith) (by
      intro a ha
      refine ⟨?_, ?_⟩
      · rw [mul_toInt_small (A := 2 ^ 29) (B := 2 ^ 29) (by rw [(eEh a ha).1]; exact hEh a ha)
          (by rw [(eEh a ha).1]; exact hEh a ha) (by norm_num), (eEh a ha).1]
      · rw [abs_mul]
        calc |Eh a| * |Eh a| ≤ 2 ^ 29 * 2 ^ 29 :=
              mul_le_mul (hEh a ha) (hEh a ha) (abs_nonneg _) (by norm_num)
          _ = 2 ^ 58 := by norm_num)
  have eS := sum64_small (fun j => abs64 (Int64.ofInt (cs.getD j 0))) (fun j => |cj j|) (2 ^ 10) n
    (by nlinarith) (by
      intro j hj
      refine ⟨?_, by rw [abs_abs]; exact hcj j hj⟩
      rw [abs64_toInt_small (by rw [(ec j hj).1]; exact le_trans (hcj j hj) (by norm_num)),
        (ec j hj).1])
  set S := ∑ j ∈ Finset.range n, |cj j|
  have hS : |S| ≤ 2 ^ 14 := le_trans eS.2 (by nlinarith)
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have eIn2 : ∀ j < n, (sum64 (fun a => 2 * abs64 (Int64.ofInt (T.qh m x (vs.getD j 0) a)) + 1)
      m 0).toInt = ∑ a ∈ Finset.range m, (2 * |qj j a| + 1) ∧
      |∑ a ∈ Finset.range m, (2 * |qj j a| + 1)| ≤ m * (2 ^ 16 + 1) := by
    intro j hj
    refine sum64_small _ _ (2 ^ 16 + 1) m (by nlinarith) fun a ha => ?_
    have hq := hqj j hj a ha
    have hab : (abs64 (Int64.ofInt (T.qh m x (vs.getD j 0) a))).toInt = |qj j a| := by
      rw [abs64_toInt_small (by rw [eq j hj a ha]; exact le_trans hq (by norm_num)), eq j hj a ha]
    have h2 : (2 : Int64).toInt = 2 := toInt_lit 2 (by norm_num)
    have h1 : (1 : Int64).toInt = 1 := toInt_lit 1 (by norm_num)
    have hm2 : (2 * abs64 (Int64.ofInt (T.qh m x (vs.getD j 0) a))).toInt = 2 * |qj j a| := by
      rw [mul_toInt_small (A := 2) (B := 2 ^ 15) (by rw [h2]; norm_num)
        (by rw [hab, abs_abs]; exact hq) (by norm_num), h2, hab]
    refine ⟨?_, ?_⟩
    · rw [add_toInt_small (by rw [hm2, abs_of_nonneg (by positivity)]; linarith)
        (by rw [h1]; norm_num), hm2, h1]
    · rw [abs_of_nonneg (by positivity)]; linarith
  have eErr1 := sum64_small (fun j => abs64 (Int64.ofInt (cs.getD j 0)) * sum64 (fun a =>
      2 * abs64 (Int64.ofInt (T.qh m x (vs.getD j 0) a)) + 1) m 0)
    (fun j => |cj j| * ∑ a ∈ Finset.range m, (2 * |qj j a| + 1)) (2 ^ 31) n (by nlinarith) (by
      intro j hj
      obtain ⟨i1, i2⟩ := eIn2 j hj
      have hi : |∑ a ∈ Finset.range m, (2 * |qj j a| + 1)| ≤ 2 ^ 21 := le_trans i2 (by nlinarith)
      have hab : (abs64 (Int64.ofInt (cs.getD j 0))).toInt = |cj j| := by
        rw [abs64_toInt_small (by rw [(ec j hj).1]; exact le_trans (hcj j hj) (by norm_num)),
          (ec j hj).1]
      refine ⟨?_, ?_⟩
      · rw [mul_toInt_small (A := 2 ^ 10) (B := 2 ^ 21) (by rw [hab, abs_abs]; exact hcj j hj)
          (by rw [i1]; exact hi) (by norm_num), hab, i1]
      · rw [abs_mul, abs_abs]
        calc |cj j| * |∑ a ∈ Finset.range m, (2 * |qj j a| + 1)| ≤ 2 ^ 10 * 2 ^ 21 :=
              mul_le_mul (hcj j hj) hi (abs_nonneg _) (by norm_num)
          _ = 2 ^ 31 := by norm_num)
  have eErr2 := sum64_small (fun a => 2 * abs64 (sum64 (fun j => Int64.ofInt (cs.getD j 0) *
      Int64.ofInt (T.qh m x (vs.getD j 0) a)) n 0) * sum64 (fun j => abs64 (Int64.ofInt
      (cs.getD j 0))) n 0 + sum64 (fun j => abs64 (Int64.ofInt (cs.getD j 0))) n 0 *
      sum64 (fun j => abs64 (Int64.ofInt (cs.getD j 0))) n 0)
    (fun a => 2 * |Eh a| * S + S * S) (2 ^ 45) m (by nlinarith) (by
      intro a ha
      have h2 : (2 : Int64).toInt = 2 := toInt_lit 2 (by norm_num)
      have hab : (abs64 (sum64 (fun j => Int64.ofInt (cs.getD j 0) *
          Int64.ofInt (T.qh m x (vs.getD j 0) a)) n 0)).toInt = |Eh a| := by
        rw [abs64_toInt_small (by rw [(eEh a ha).1]; exact le_trans (hEh a ha) (by norm_num)),
          (eEh a ha).1]
      have hE := hEh a ha
      have hm1 : (2 * abs64 (sum64 (fun j => Int64.ofInt (cs.getD j 0) *
          Int64.ofInt (T.qh m x (vs.getD j 0) a)) n 0)).toInt = 2 * |Eh a| := by
        rw [mul_toInt_small (A := 2) (B := 2 ^ 29) (by rw [h2]; norm_num)
          (by rw [hab, abs_abs]; exact hE) (by norm_num), h2, hab]
      have hb1 : abs (2 * |Eh a|) ≤ 2 ^ 30 := by
        rw [abs_of_nonneg (by positivity)]; linarith [abs_nonneg (Eh a)]
      have hm2 : (2 * abs64 (sum64 (fun j => Int64.ofInt (cs.getD j 0) *
          Int64.ofInt (T.qh m x (vs.getD j 0) a)) n 0) * sum64 (fun j => abs64 (Int64.ofInt
          (cs.getD j 0))) n 0).toInt = 2 * |Eh a| * S := by
        rw [mul_toInt_small (A := 2 ^ 30) (B := 2 ^ 14) (by rw [hm1]; exact hb1)
          (by rw [eS.1]; exact hS) (by norm_num), hm1, eS.1]
      have hm3 : (sum64 (fun j => abs64 (Int64.ofInt (cs.getD j 0))) n 0 *
          sum64 (fun j => abs64 (Int64.ofInt (cs.getD j 0))) n 0).toInt = S * S := by
        rw [mul_toInt_small (A := 2 ^ 14) (B := 2 ^ 14) (by rw [eS.1]; exact hS)
          (by rw [eS.1]; exact hS) (by norm_num), eS.1]
      have hS' : S ≤ 2 ^ 14 := le_trans (le_abs_self S) hS
      have hSS : S * S ≤ 2 ^ 28 := by
        calc S * S ≤ 2 ^ 14 * 2 ^ 14 := mul_le_mul hS' hS' hS0 (by norm_num)
          _ = 2 ^ 28 := by norm_num
      have hES : 2 * |Eh a| * S ≤ 2 ^ 44 := by
        calc 2 * |Eh a| * S ≤ 2 ^ 30 * 2 ^ 14 :=
              mul_le_mul (by linarith) hS' hS0 (by norm_num)
          _ = 2 ^ 44 := by norm_num
      refine ⟨?_, ?_⟩
      · rw [add_toInt_small (by rw [hm2, abs_of_nonneg (by positivity)]; linarith)
          (by rw [hm3, abs_of_nonneg (by positivity)]; linarith), hm2, hm3]
      · rw [abs_of_nonneg (by positivity)]; linarith)
  -- the final comparison in integers
  have hd0 : |(Int64.ofInt k.den).toInt| ≤ 2 ^ 10 := by
    rw [toInt_ofInt_small (by rw [abs_of_pos hden]; linarith)]; rw [abs_of_pos hden]; exact hdle
  have edd : (Int64.ofInt k.den).toInt = k.den := toInt_ofInt_small (by rw [abs_of_pos hden]; linarith)
  have hr64 : (Int64.ofInt T.rho).toInt = T.rho :=
    toInt_ofInt_small (by rw [abs_of_nonneg hr0]; linarith)
  have h1' : (1 : Int64).toInt = 1 := toInt_lit 1 (by norm_num)
  have erho : (Int64.ofInt T.rho + 1).toInt = T.rho + 1 := by
    rw [add_toInt_small (by rw [hr64, abs_of_nonneg hr0]; linarith) (by rw [h1']; norm_num),
      hr64, h1']
  have edd2 : (Int64.ofInt k.den * Int64.ofInt k.den).toInt = k.den * k.den := by
    rw [mul_toInt_small (A := 2 ^ 10) (B := 2 ^ 10) hd0 hd0 (by norm_num), edd]
  have hdd : |k.den * k.den| ≤ 2 ^ 20 := by
    rw [abs_mul, abs_of_pos hden]; nlinarith
  have hrr : |T.rho + 1| ≤ 2 ^ 30 + 1 := by rw [abs_of_nonneg (by linarith)]; linarith
  have eD : (Int64.ofInt k.den * Int64.ofInt k.den * (Int64.ofInt T.rho + 1)).toInt =
      k.den * k.den * (T.rho + 1) := by
    rw [mul_toInt_small (A := 2 ^ 20) (B := 2 ^ 30 + 1) (by rw [edd2]; exact hdd)
      (by rw [erho]; exact hrr) (by norm_num), edd2, erho]
  have hDb : |k.den * k.den * (T.rho + 1)| ≤ 2 ^ 51 := by
    rw [abs_mul]; nlinarith [abs_nonneg (k.den * k.den), abs_nonneg (T.rho + 1)]
  set Err1 := ∑ j ∈ Finset.range n, |cj j| * ∑ a ∈ Finset.range m, (2 * |qj j a| + 1)
  set Err2 := ∑ a ∈ Finset.range m, (2 * |Eh a| * S + S * S)
  set A := ∑ j ∈ Finset.range n, cj j * ∑ a ∈ Finset.range m, qj j a * qj j a
  set Q2 := ∑ a ∈ Finset.range m, Eh a * Eh a
  have hE1 : |Err1| ≤ 2 ^ 35 := le_trans eErr1.2 (by nlinarith)
  have hE2 : |Err2| ≤ 2 ^ 49 := le_trans eErr2.2 (by nlinarith)
  have hAb : |A| ≤ 2 ^ 48 := le_trans eA.2 (by nlinarith)
  have hQb : |Q2| ≤ 2 ^ 62 := le_trans eQ2.2 (by nlinarith)
  have edE1 : (Int64.ofInt k.den * sum64 (fun j => abs64 (Int64.ofInt (cs.getD j 0)) * sum64
      (fun a => 2 * abs64 (Int64.ofInt (T.qh m x (vs.getD j 0) a)) + 1) m 0) n 0).toInt =
      k.den * Err1 := by
    rw [mul_toInt_small (A := 2 ^ 10) (B := 2 ^ 35) hd0 (by rw [eErr1.1]; exact hE1)
      (by norm_num), edd, eErr1.1]
  have edA : (Int64.ofInt k.den * sum64 (fun j => Int64.ofInt (cs.getD j 0) * sum64 (fun a =>
      Int64.ofInt (T.qh m x (vs.getD j 0) a) * Int64.ofInt (T.qh m x (vs.getD j 0) a)) m 0) n 0).toInt =
      k.den * A := by
    rw [mul_toInt_small (A := 2 ^ 10) (B := 2 ^ 48) hd0 (by rw [eA.1]; exact hAb) (by norm_num),
      edd, eA.1]
  have hdA : |k.den * A| ≤ 2 ^ 58 := by
    rw [abs_mul, abs_of_pos hden]; nlinarith [abs_nonneg A]
  have hdE1 : |k.den * Err1| ≤ 2 ^ 45 := by
    rw [abs_mul, abs_of_pos hden]; nlinarith [abs_nonneg Err1]
  simp only [decide_eq_true_eq] at hF
  rw [Int64.le_iff_toInt_le] at hF
  rw [sub_toInt_small (by rw [edA]; linarith) (by rw [eQ2.1]; exact hQb), edA, eQ2.1] at hF
  rw [add_toInt_small (by
      rw [add_toInt_small (by rw [eD]; linarith) (by rw [eErr2.1]; linarith), eD, eErr2.1]
      calc |k.den * k.den * (T.rho + 1) + Err2| ≤ |k.den * k.den * (T.rho + 1)| + |Err2| :=
            abs_add_le _ _
        _ ≤ 2 ^ 61 := by linarith)
      (by rw [edE1]; linarith),
    add_toInt_small (by rw [eD]; linarith) (by rw [eErr2.1]; linarith), eD, eErr2.1, edE1] at hF
  -- the exact quantities
  have hdec : ∀ j < n, ∀ a < m, |C.q x (vs.getD j 0) a - U * qj j a| < U := by
    intro j _ a _
    have hct2 : ∀ i, T.ct2.getD i 0 = C.xs.getD i 0 / U := fun i => mkTrunc_ct2 C i
    have hq' : qj j a = C.xs.getD (vs.getD j 0 * C.m + a) 0 / U - C.xs.getD (x * C.m + a) 0 / U := by
      show T.ct2.getD (vs.getD j 0 * C.m + a) 0 - T.ct2.getD (x * C.m + a) 0 = _
      rw [hct2, hct2]
    rw [hq']
    exact dec_bound (C.xs.getD (vs.getD j 0 * C.m + a) 0) (C.xs.getD (x * C.m + a) 0) U hU
  have hmath := rej_math n m cj (fun j a => C.q x (vs.getD j 0) a) qj U k.den hU hden hdec
  simp only at hmath
  -- the list sums of `checkReject` are these range sums
  have hvs : ∀ j, vs.getD j 0 = (k.coef.getD j (0, 0)).1 := by
    intro j
    simp only [vs, Array.getD_eq_getD_getElem?, List.getElem?_toArray, List.getElem?_map,
      List.getD_eq_getElem?_getD]
    cases k.coef[j]? <;> rfl
  have hcs' : ∀ j, cs.getD j 0 = (k.coef.getD j (0, 0)).2 := by
    intro j
    simp only [cs, Array.getD_eq_getD_getElem?, List.getElem?_toArray, List.getElem?_map,
      List.getD_eq_getElem?_getD]
    cases k.coef[j]? <;> rfl
  have hSQ : (k.coef.map (fun p => p.2 * C.sq x p.1)).sum =
      ∑ j ∈ Finset.range n, cj j * ∑ a ∈ Finset.range m, C.q x (vs.getD j 0) a * C.q x (vs.getD j 0) a := by
    rw [list_sum_eq_range _ _ (0, 0), ← hnlen]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [cj, hcs', hvs, Cfg.sq, Cfg.dq, sumTo_eq] <;> rfl
  have hNE : C.normE (C.eArr x k.coef) = ∑ a ∈ Finset.range m,
      (∑ j ∈ Finset.range n, cj j * C.q x (vs.getD j 0) a) *
      (∑ j ∈ Finset.range n, cj j * C.q x (vs.getD j 0) a) := by
    rw [Cfg.normE, sumTo_eq]
    refine Finset.sum_congr rfl fun a ha => ?_
    rw [Cfg.eArr_getD _ _ _ (Finset.mem_range.1 ha), Cfg.evec, list_sum_eq_range _ _ (0, 0), ← hnlen]
    have : ∑ j ∈ Finset.range n, (k.coef.getD j (0, 0)).2 * C.q x (k.coef.getD j (0, 0)).1 a =
        ∑ j ∈ Finset.range n, cj j * C.q x (vs.getD j 0) a :=
      Finset.sum_congr rfl fun j _ => by simp only [cj, hcs', hvs]
    rw [this]
  rw [hSQ, hNE]
  -- r2n < r2d U² (ρ + 1)
  have hrho : C.r2n < C.r2d * (U * U) * (T.rho + 1) := by
    have := Int.lt_ediv_add_one_mul_self C.r2n (show 0 < C.r2d * (U * U) by positivity)
    rw [mkTrunc_rho] at *
    simp only [U, T] at this ⊢
    linarith
  have hX : k.den * k.den * (T.rho + 1) ≤ k.den * A - Q2 - k.den * Err1 - Err2 := by linarith
  have hU2 : U ^ 2 = U * U := by ring
  rw [hU2] at hmath
  have hdd0 : 0 < k.den * k.den := by positivity
  calc C.r2n * (k.den * k.den) < C.r2d * (U * U) * (T.rho + 1) * (k.den * k.den) :=
        mul_lt_mul_of_pos_right hrho hdd0
    _ = C.r2d * ((U * U) * (k.den * k.den * (T.rho + 1))) := by ring
    _ ≤ C.r2d * ((U * U) * (k.den * A - Q2 - k.den * Err1 - Err2)) := by
        gcongr
    _ ≤ _ := by gcongr

end DualAlpha
