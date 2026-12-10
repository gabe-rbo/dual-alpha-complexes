import Mathlib
import DualAlpha.Proofs.Cert
import DualAlpha.Exec.Trunc

/-!
# The machine-integer filters are exact (`nearF_eq`, `slackGe0_iff`)

* `Int64` arithmetic below `2^63` is integer arithmetic (`toInt_add_of`, `toInt_mul_of`, …);
  `sum64_toInt`: the tail-recursive `Int64` sum is the integer sum while every partial sum is in
  range.
* `mkTrunc_ct`, `mkTrunc_bound`: the truncated coordinates are `⌊c / 2^w⌋` and, when `ok`, below
  `2^B` with `m · 2^(2B+4) ≤ 2^61` (`bitBound_spec`): no `Int64` operation of the filters
  overflows.
* `near_of_approx`: with `c = 2^w ct + ρ`, `0 ≤ ρ < 2^w`, `Σ (c_u − c_v)²` lies within
  `4^w Σ (2|d'| + 1)` of `4^w Σ d'²` (`d' = ct_u − ct_v`); so a filter verdict is the exact `2r`
  test: **`nearF_eq : C.nearF (mkTrunc C) u v = C.near u v`**.
* `slack_of_approx`: `(den ‖q‖² − 2⟨E, q⟩) / (den 4^w) ≥ Σ (q'² − 2 f' q') − Σ (4|q'| + 2|f'| + 3)`
  with `q' = ct_z − ct_x`, `f' = ⌊E / (den 2^w)⌋`; so
  **`slackGe0_iff : C.slackGe0 (mkTrunc C) fo x E den z = decide (2 ⟨q_z, E⟩ ≤ den ‖q_z‖²)`**
  whenever `fo = (mkTrunc C).fOf C.m E den`.
-/

namespace DualAlpha

open DualAlpha.Trunc

/-! ## `Int64` arithmetic in range is integer arithmetic -/

theorem bmod64 {x : ℤ} (h1 : -2 ^ 63 ≤ x) (h2 : x < 2 ^ 63) : x.bmod (2 ^ 64) = x :=
  Int.bmod_eq_of_le (by norm_num; omega) (by norm_num; omega)

theorem toInt_add_of {a b : Int64} (h1 : -2 ^ 63 ≤ a.toInt + b.toInt)
    (h2 : a.toInt + b.toInt < 2 ^ 63) : (a + b).toInt = a.toInt + b.toInt := by
  rw [Int64.toInt_add]; exact bmod64 h1 h2

theorem toInt_sub_of {a b : Int64} (h1 : -2 ^ 63 ≤ a.toInt - b.toInt)
    (h2 : a.toInt - b.toInt < 2 ^ 63) : (a - b).toInt = a.toInt - b.toInt := by
  rw [Int64.toInt_sub]; exact bmod64 h1 h2

theorem toInt_mul_of {a b : Int64} (h1 : -2 ^ 63 ≤ a.toInt * b.toInt)
    (h2 : a.toInt * b.toInt < 2 ^ 63) : (a * b).toInt = a.toInt * b.toInt := by
  rw [Int64.toInt_mul]; exact bmod64 h1 h2

theorem toInt_neg_of {a : Int64} (h1 : -2 ^ 63 < a.toInt) : (-a).toInt = -a.toInt := by
  rw [Int64.toInt_neg]; exact bmod64 (by have := a.toInt_lt; omega) (by omega)

theorem toInt_ofInt_of {v : ℤ} (h1 : -2 ^ 63 ≤ v) (h2 : v < 2 ^ 63) : (Int64.ofInt v).toInt = v :=
  Int64.toInt_ofInt_of_le h1 h2

theorem toInt_abs64 {a : Int64} (h1 : -2 ^ 63 < a.toInt) : (abs64 a).toInt = |a.toInt| := by
  unfold abs64
  split_ifs with h
  · rw [toInt_neg_of h1]
    have : a.toInt < 0 := by rw [Int64.lt_iff_toInt_lt] at h; simpa using h
    rw [abs_of_neg this]
  · have : 0 ≤ a.toInt := by rw [Int64.lt_iff_toInt_lt] at h; simpa using h
    rw [abs_of_nonneg this]

theorem toInt_lit (n : ℕ) (h : n < 2 ^ 63) : (OfNat.ofNat n : Int64).toInt = n := by
  rw [Int64.toInt_ofNat]; exact bmod64 (by omega) (by exact_mod_cast h)

/-- **The `Int64` sum is the integer sum** while `|acc| + n M < 2^63` and every term is the
integer `g a` with `|g a| ≤ M`. -/
theorem sum64_toInt (f : ℕ → Int64) (g : ℕ → ℤ) (M : ℤ) :
    ∀ (n : ℕ) (acc : Int64), (∀ a < n, (f a).toInt = g a ∧ |g a| ≤ M) →
      |acc.toInt| + n * M < 2 ^ 63 →
      (sum64 f n acc).toInt = acc.toInt + ∑ a ∈ Finset.range n, g a := by
  intro n
  induction n with
  | zero => intro acc _ _; simp [sum64]
  | succ n ih =>
    intro acc hf hb
    obtain ⟨hfn, hgn⟩ := hf n (Nat.lt_succ_self n)
    have hM : 0 ≤ M := le_trans (abs_nonneg _) hgn
    have habs := abs_le.1 hgn
    have hacc := abs_le.1 (le_refl |acc.toInt|)
    have hadd : (acc + f n).toInt = acc.toInt + g n := by
      rw [toInt_add_of] <;> push_cast at hb <;> rw [hfn] <;> nlinarith [abs_nonneg acc.toInt]
    show (sum64 f n (acc + f n)).toInt = _
    rw [ih (acc + f n) (fun a ha => hf a (Nat.lt_succ_of_lt ha)), hadd, Finset.sum_range_succ]
    · ring
    · rw [hadd]
      push_cast at hb
      calc |acc.toInt + g n| + n * M ≤ |acc.toInt| + |g n| + n * M := by
            gcongr; exact abs_add_le _ _
        _ ≤ |acc.toInt| + M + n * M := by gcongr
        _ < 2 ^ 63 := by linarith

/-! ## The truncation -/

theorem bitBound_spec {m : ℕ} (hm : m < 2 ^ 16) :
    (m : ℤ) * 2 ^ (2 * bitBound m + 4) ≤ 2 ^ 61 := by
  have hlog : Nat.log2 m < 16 := by
    rcases Nat.eq_zero_or_pos m with rfl | hpos
    · simp [Nat.log2_zero]
    · exact (Nat.log2_lt (by omega)).2 hm
  have hlt : m < 2 ^ (Nat.log2 m + 1) := Nat.lt_log2_self
  have hB : 2 * bitBound m + 4 + (Nat.log2 m + 1) ≤ 61 := by unfold bitBound; omega
  have : (m : ℤ) ≤ 2 ^ (Nat.log2 m + 1) := by exact_mod_cast hlt.le
  calc (m : ℤ) * 2 ^ (2 * bitBound m + 4) ≤ 2 ^ (Nat.log2 m + 1) * 2 ^ (2 * bitBound m + 4) := by
        gcongr
    _ = 2 ^ (2 * bitBound m + 4 + (Nat.log2 m + 1)) := by rw [← pow_add]; ring_nf
    _ ≤ 2 ^ 61 := pow_le_pow_right₀ (by norm_num) hB

theorem bitBound_le (m : ℕ) : bitBound m ≤ 28 := by unfold bitBound; omega

theorem bitBound_ge {m : ℕ} (hm : m < 2 ^ 16) : 20 ≤ bitBound m := by
  have hlog : Nat.log2 m < 16 := by
    rcases Nat.eq_zero_or_pos m with rfl | hpos
    · simp [Nat.log2_zero]
    · exact (Nat.log2_lt (by omega)).2 hm
  unfold bitBound; omega

namespace Trunc

variable (C : Cfg)

theorem mkTrunc_ct (i : ℕ) : (mkTrunc C).ct.getD i 0 = C.xs.getD i 0 / 2 ^ (mkTrunc C).w := by
  simp only [mkTrunc, Array.getD_eq_getD_getElem?, Array.getElem?_map]
  cases h : C.xs[i]? <;> simp

theorem mkTrunc_ok {C : Cfg} (h : (mkTrunc C).ok = true) :
    C.m < 2 ^ 16 ∧ (∀ i, ((mkTrunc C).ct.getD i 0).natAbs < 2 ^ (mkTrunc C).B) ∧
      0 < C.r2d ∧ 0 ≤ C.r2n ∧ (mkTrunc C).B = bitBound C.m := by
  have hok : (mkTrunc C).ok = (decide (C.m < 2 ^ 16) &&
      (mkTrunc C).ct.all (fun v => decide (v.natAbs < 2 ^ (mkTrunc C).B)) &&
      decide (0 < C.r2d) && decide (0 ≤ C.r2n)) := rfl
  rw [hok] at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, Array.all_eq_true] at h
  obtain ⟨⟨⟨hm, hall⟩, hd⟩, hn⟩ := h
  refine ⟨hm, fun i => ?_, hd, hn, rfl⟩
  simp only [Array.getD_eq_getD_getElem?]
  by_cases hi : i < (mkTrunc C).ct.size
  · rw [Array.getElem?_eq_getElem hi]
    simpa using hall i hi
  · rw [Array.getElem?_eq_none (by omega)]; simp

/-- Bounds on a truncated coordinate, as integers. -/
theorem ct_bound {C : Cfg} (h : (mkTrunc C).ok = true) (i : ℕ) :
    -(2 : ℤ) ^ (mkTrunc C).B < (mkTrunc C).ct.getD i 0 ∧
      (mkTrunc C).ct.getD i 0 < 2 ^ (mkTrunc C).B := by
  have := (mkTrunc_ok h).2.1 i
  have h2 : (((mkTrunc C).ct.getD i 0).natAbs : ℤ) < 2 ^ (mkTrunc C).B := by exact_mod_cast this
  constructor <;> cases Int.natAbs_eq ((mkTrunc C).ct.getD i 0) <;> omega

theorem t_toInt {C : Cfg} (h : (mkTrunc C).ok = true) (m i a : ℕ) :
    ((mkTrunc C).t m i a).toInt = (mkTrunc C).ct.getD (i * m + a) 0 := by
  have hb := ct_bound h (i * m + a)
  have hB : (2 : ℤ) ^ (mkTrunc C).B ≤ 2 ^ 28 :=
    pow_le_pow_right₀ (by norm_num) ((mkTrunc_ok h).2.2.2.2 ▸ bitBound_le C.m)
  exact toInt_ofInt_of (by omega) (by omega)

/-- The coordinate decomposition `c = 2^w ct + ρ`, `0 ≤ ρ < 2^w`. -/
theorem c_decomp (i a : ℕ) :
    C.c i a = 2 ^ (mkTrunc C).w * (mkTrunc C).ct.getD (i * C.m + a) 0 +
      C.c i a % 2 ^ (mkTrunc C).w ∧
    0 ≤ C.c i a % 2 ^ (mkTrunc C).w ∧ C.c i a % 2 ^ (mkTrunc C).w < 2 ^ (mkTrunc C).w := by
  have hp : (0 : ℤ) < 2 ^ (mkTrunc C).w := by positivity
  rw [mkTrunc_ct]
  refine ⟨?_, Int.emod_nonneg _ hp.ne', Int.emod_lt_of_pos _ hp⟩
  simp only [Cfg.c]
  exact (Int.mul_ediv_add_emod _ _).symm

end Trunc

/-! ## The `2r` filter -/

/-- One coordinate: `|d² − 4^w d'²| ≤ 4^w (2|d'| + 1)` for `d = 2^w d' + δ`, `|δ| < 2^w`. -/
theorem sq_approx (P d' δ : ℝ) (hP : 0 < P) (hδ : |δ| ≤ P) :
    P ^ 2 * (d' ^ 2 - (2 * |d'| + 1)) ≤ (P * d' + δ) ^ 2 ∧
      (P * d' + δ) ^ 2 ≤ P ^ 2 * (d' ^ 2 + (2 * |d'| + 1)) := by
  have hδ' := abs_le.1 hδ
  have h1 : |P * d' + δ| ≤ P * (|d'| + 1) := by
    calc |P * d' + δ| ≤ |P * d'| + |δ| := abs_add_le _ _
      _ = P * |d'| + |δ| := by rw [abs_mul, abs_of_pos hP]
      _ ≤ P * (|d'| + 1) := by linarith
  constructor
  · by_cases hd : |d'| ≤ 1
    · have h0 : d' ^ 2 - (2 * |d'| + 1) ≤ 0 := by nlinarith [sq_abs d', abs_nonneg d']
      have : P ^ 2 * (d' ^ 2 - (2 * |d'| + 1)) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (sq_nonneg P) h0
      linarith [sq_nonneg (P * d' + δ)]
    · push Not at hd
      have h2 : P * (|d'| - 1) ≤ |P * d' + δ| := by
        calc P * (|d'| - 1) = |P * d'| - P := by rw [abs_mul, abs_of_pos hP]; ring
          _ ≤ |P * d'| - |δ| := by linarith
          _ ≤ |P * d' + δ| := by
            have := abs_sub_abs_le_abs_sub (P * d') (-δ)
            simp only [sub_neg_eq_add, abs_neg] at this; linarith
      have h3 : 0 ≤ P * (|d'| - 1) := by nlinarith
      have h4 : (P * (|d'| - 1)) ^ 2 ≤ (P * d' + δ) ^ 2 := by
        rw [← sq_abs (P * d' + δ)]; exact pow_le_pow_left₀ h3 h2 2
      nlinarith [sq_abs d']
  · have h3 : (P * d' + δ) ^ 2 ≤ (P * (|d'| + 1)) ^ 2 := by
      rw [← sq_abs (P * d' + δ)]; exact pow_le_pow_left₀ (abs_nonneg _) h1 2
    nlinarith [sq_abs d']

namespace Trunc

variable {C : Cfg}

/-- `dd` as integers. -/
theorem dd_toInt (h : (mkTrunc C).ok = true) (m u v a : ℕ) :
    ((mkTrunc C).dd m u v a).toInt =
      (mkTrunc C).ct.getD (u * m + a) 0 - (mkTrunc C).ct.getD (v * m + a) 0 := by
  have hu := ct_bound h (u * m + a)
  have hv := ct_bound h (v * m + a)
  have hB : (2 : ℤ) ^ (mkTrunc C).B ≤ 2 ^ 28 :=
    pow_le_pow_right₀ (by norm_num) ((mkTrunc_ok h).2.2.2.2 ▸ bitBound_le C.m)
  unfold dd
  rw [toInt_sub_of] <;> rw [t_toInt h, t_toInt h] <;> omega

theorem dd_bound (h : (mkTrunc C).ok = true) (m u v a : ℕ) :
    |((mkTrunc C).dd m u v a).toInt| < 2 ^ ((mkTrunc C).B + 1) := by
  rw [dd_toInt h, abs_lt, pow_succ]
  have hu := ct_bound h (u * m + a)
  have hv := ct_bound h (v * m + a)
  constructor <;> linarith [hu.1, hu.2, hv.1, hv.2]

/-- The integer value of a truncated difference coordinate. -/
abbrev D' (C : Cfg) (m u v a : ℕ) : ℤ :=
  (mkTrunc C).ct.getD (u * m + a) 0 - (mkTrunc C).ct.getD (v * m + a) 0

theorem B_le (h : (mkTrunc C).ok = true) : (mkTrunc C).B ≤ 28 :=
  (mkTrunc_ok h).2.2.2.2 ▸ bitBound_le C.m

theorem B_ge (h : (mkTrunc C).ok = true) : 20 ≤ (mkTrunc C).B :=
  (mkTrunc_ok h).2.2.2.2 ▸ bitBound_ge (mkTrunc_ok h).1

/-- `m · 2^(2B+4) ≤ 2^61` for the truncation's own `m`. -/
theorem mB (h : (mkTrunc C).ok = true) : (C.m : ℤ) * 2 ^ (2 * (mkTrunc C).B + 4) ≤ 2 ^ 61 := by
  rw [(mkTrunc_ok h).2.2.2.2]; exact bitBound_spec (mkTrunc_ok h).1

theorem dsq_toInt (h : (mkTrunc C).ok = true) (u v : ℕ) :
    ((mkTrunc C).dsq C.m u v C.m).toInt = ∑ a ∈ Finset.range C.m, D' C C.m u v a ^ 2 := by
  have hB := B_le h
  have hm := mB h
  unfold dsq
  rw [sum64_toInt _ (fun a => D' C C.m u v a ^ 2) (2 ^ (2 * (mkTrunc C).B + 2))]
  · simp
  · intro a _
    have hd := dd_bound h C.m u v a
    have hd' := abs_lt.1 hd
    have hsq : |((mkTrunc C).dd C.m u v a).toInt| ^ 2 < (2 ^ ((mkTrunc C).B + 1)) ^ 2 :=
      pow_lt_pow_left₀ hd (abs_nonneg _) (by norm_num)
    rw [sq_abs] at hsq
    have e2 : ((2 : ℤ) ^ ((mkTrunc C).B + 1)) ^ 2 = 2 ^ (2 * (mkTrunc C).B + 2) := by
      rw [← pow_mul]; ring_nf
    have hp : (2 : ℤ) ^ (2 * (mkTrunc C).B + 2) ≤ 2 ^ 58 := pow_le_pow_right₀ (by norm_num) (by omega)
    refine ⟨?_, ?_⟩
    · rw [toInt_mul_of, dd_toInt h] <;> nlinarith [sq_nonneg (((mkTrunc C).dd C.m u v a).toInt)]
    · rw [abs_of_nonneg (sq_nonneg _), D', ← dd_toInt h]; nlinarith
  · simp only [Int64.toInt_zero, abs_zero, zero_add]
    have : (2 : ℤ) ^ (2 * (mkTrunc C).B + 2) * 4 = 2 ^ (2 * (mkTrunc C).B + 4) := by ring
    nlinarith [Int.natCast_nonneg C.m]

theorem derr_toInt (h : (mkTrunc C).ok = true) (u v : ℕ) :
    ((mkTrunc C).derr C.m u v C.m).toInt = ∑ a ∈ Finset.range C.m, (2 * |D' C C.m u v a| + 1) := by
  have hB := B_le h
  have hm := mB h
  have hp : (2 : ℤ) ^ ((mkTrunc C).B + 1) ≤ 2 ^ 29 := pow_le_pow_right₀ (by norm_num) (by omega)
  unfold derr
  rw [sum64_toInt _ (fun a => 2 * |D' C C.m u v a| + 1) (2 ^ (2 * (mkTrunc C).B + 2))]
  · simp
  · intro a _
    have hd := dd_bound h C.m u v a
    have hd' := abs_lt.1 hd
    have hge : -2 ^ 63 < ((mkTrunc C).dd C.m u v a).toInt := by linarith
    have habs := toInt_abs64 hge
    have h2 : (2 : Int64).toInt = 2 := toInt_lit 2 (by norm_num)
    have h1 : (1 : Int64).toInt = 1 := toInt_lit 1 (by norm_num)
    have hle : (2 : ℤ) ^ ((mkTrunc C).B + 1) * 2 + 1 ≤ 2 ^ (2 * (mkTrunc C).B + 2) := by
      have : (2 : ℤ) ^ (2 * (mkTrunc C).B + 2) = 2 ^ ((mkTrunc C).B + 1) * 2 ^ ((mkTrunc C).B + 1) := by
        rw [← pow_add]; ring_nf
      rw [this]
      have : (4 : ℤ) ≤ 2 ^ ((mkTrunc C).B + 1) := by
        calc (4 : ℤ) = 2 ^ 2 := by norm_num
          _ ≤ _ := pow_le_pow_right₀ (by norm_num) (by have := B_ge h; omega)
      nlinarith
    have hmul : (2 * abs64 ((mkTrunc C).dd C.m u v a)).toInt = 2 * |D' C C.m u v a| := by
      rw [toInt_mul_of, h2, habs, dd_toInt h] <;> rw [h2, habs] <;>
        nlinarith [abs_nonneg ((mkTrunc C).dd C.m u v a).toInt]
    have hD : |D' C C.m u v a| < 2 ^ 29 := by
      rw [D', ← dd_toInt h]; linarith
    refine ⟨?_, ?_⟩
    · rw [toInt_add_of, hmul, h1] <;> rw [hmul, h1] <;> linarith [abs_nonneg (D' C C.m u v a)]
    · rw [abs_of_nonneg (by positivity)]
      rw [D', ← dd_toInt h]; nlinarith
  · simp only [Int64.toInt_zero, abs_zero, zero_add]
    have : (2 : ℤ) ^ (2 * (mkTrunc C).B + 2) * 4 = 2 ^ (2 * (mkTrunc C).B + 4) := by ring
    nlinarith [Int.natCast_nonneg C.m]

/-- The exact squared distance against its truncated approximation. -/
theorem sq_bounds (u v : ℕ) :
    4 ^ (mkTrunc C).w * (∑ a ∈ Finset.range C.m, (D' C C.m u v a ^ 2 - (2 * |D' C C.m u v a| + 1)))
        ≤ C.sq u v ∧
      C.sq u v ≤ 4 ^ (mkTrunc C).w *
        (∑ a ∈ Finset.range C.m, (D' C C.m u v a ^ 2 + (2 * |D' C C.m u v a| + 1))) := by
  rw [Cfg.sq, Cfg.dq, sumTo_eq, Finset.mul_sum, Finset.mul_sum]
  constructor <;> refine Finset.sum_le_sum fun a _ => ?_
  all_goals
    obtain ⟨hu, hu0, hu1⟩ := c_decomp C u a
    obtain ⟨hv, hv0, hv1⟩ := c_decomp C v a
    set P : ℤ := 2 ^ (mkTrunc C).w
    have hP : (0 : ℝ) < P := by positivity
    have h4 : (4 : ℤ) ^ (mkTrunc C).w = P ^ 2 := by rw [← pow_mul, mul_comm, pow_mul]; norm_num
    have hlin : C.q u v a = -(P * D' C C.m u v a + (C.c u a % P - C.c v a % P)) := by
      simp only [Cfg.q, D']; linarith [hu, hv]
    have hq : C.q u v a * C.q u v a =
        (P * D' C C.m u v a + (C.c u a % P - C.c v a % P)) ^ 2 := by
      rw [hlin]; ring
    rw [hq, h4]
    have hδ : |((C.c u a % P - C.c v a % P : ℤ) : ℝ)| ≤ P := by
      rw [abs_le]; constructor <;> push_cast <;> linarith [(Int.cast_lt (R := ℝ)).2 hu1,
        (Int.cast_lt (R := ℝ)).2 hv1, (Int.cast_nonneg (R := ℝ) hu0), (Int.cast_nonneg (R := ℝ) hv0)]
    have := sq_approx (P : ℝ) (D' C C.m u v a) _ hP hδ
  · exact_mod_cast (by push_cast at this ⊢; linarith [this.1] :
      ((P : ℝ) ^ 2 * ((D' C C.m u v a : ℝ) ^ 2 - (2 * |(D' C C.m u v a : ℝ)| + 1))) ≤
        ((P : ℝ) * D' C C.m u v a + ((C.c u a % P - C.c v a % P : ℤ) : ℝ)) ^ 2)
  · exact_mod_cast (by push_cast at this ⊢; linarith [this.2] :
      ((P : ℝ) * D' C C.m u v a + ((C.c u a % P - C.c v a % P : ℤ) : ℝ)) ^ 2 ≤
        ((P : ℝ) ^ 2 * ((D' C C.m u v a : ℝ) ^ 2 + (2 * |(D' C C.m u v a : ℝ)| + 1))))

theorem R64_toInt (h : (mkTrunc C).ok = true) :
    ((mkTrunc C).R64).toInt = min (4 * C.r2n / (C.r2d * 4 ^ (mkTrunc C).w)) (2 ^ 62) := by
  obtain ⟨-, -, hd, hn, -⟩ := mkTrunc_ok h
  have hR : 0 ≤ 4 * C.r2n / (C.r2d * 4 ^ (mkTrunc C).w) := Int.ediv_nonneg (by omega) (by positivity)
  have hdef : (mkTrunc C).R64 = (if 4 * C.r2n / (C.r2d * 4 ^ (mkTrunc C).w) < 2 ^ 62 then
      Int64.ofInt (4 * C.r2n / (C.r2d * 4 ^ (mkTrunc C).w)) else Int64.ofInt (2 ^ 62)) := rfl
  rw [hdef]
  split_ifs with hlt
  · rw [toInt_ofInt_of (by omega) (by omega), min_eq_left hlt.le]
  · rw [toInt_ofInt_of (by norm_num) (by norm_num), min_eq_right (by omega)]

/-- **A verdict of the `2r` filter is the exact `2r` test.** -/
theorem nearApprox_sound {u v : ℕ} {b : Bool} (hs : (mkTrunc C).nearApprox C.m u v = some b) :
    b = C.near u v := by
  unfold nearApprox at hs
  by_cases hok : (mkTrunc C).ok = true
  swap
  · rw [if_neg hok] at hs; cases hs
  rw [if_pos hok] at hs
  simp only at hs
  · obtain ⟨-, -, hd, hn, -⟩ := mkTrunc_ok hok
    have hB := B_le hok
    have hm := mB hok
    have hS := dsq_toInt hok u v
    have hE := derr_toInt hok u v
    have hS0 : 0 ≤ ((mkTrunc C).dsq C.m u v C.m).toInt := by
      rw [hS]; exact Finset.sum_nonneg fun a _ => sq_nonneg _
    have hE0 : 0 ≤ ((mkTrunc C).derr C.m u v C.m).toInt := by
      rw [hE]; exact Finset.sum_nonneg fun a _ => by positivity
    -- both sums are at most m · 2^(2B+2) ≤ 2^59
    have hSb : ((mkTrunc C).dsq C.m u v C.m).toInt ≤ 2 ^ 59 := by
      rw [hS]
      have : ∀ a ∈ Finset.range C.m, D' C C.m u v a ^ 2 ≤ 2 ^ (2 * (mkTrunc C).B + 2) := by
        intro a _
        have hd := dd_bound hok C.m u v a
        rw [dd_toInt hok] at hd
        have := pow_lt_pow_left₀ hd (abs_nonneg _) (two_ne_zero)
        rw [sq_abs, ← pow_mul] at this
        exact le_of_lt (by ring_nf at this ⊢; exact this)
      calc _ ≤ ∑ a ∈ Finset.range C.m, (2 : ℤ) ^ (2 * (mkTrunc C).B + 2) := Finset.sum_le_sum this
        _ = C.m * 2 ^ (2 * (mkTrunc C).B + 2) := by simp
        _ ≤ 2 ^ 59 := by
          have : (2 : ℤ) ^ (2 * (mkTrunc C).B + 4) = 2 ^ (2 * (mkTrunc C).B + 2) * 4 := by ring
          nlinarith [Int.natCast_nonneg C.m, pow_pos (two_pos : (0 : ℤ) < 2) (2 * (mkTrunc C).B + 2)]
    have hEb : ((mkTrunc C).derr C.m u v C.m).toInt ≤ 2 ^ 59 := by
      rw [hE]
      have : ∀ a ∈ Finset.range C.m, 2 * |D' C C.m u v a| + 1 ≤ 2 ^ (2 * (mkTrunc C).B + 2) := by
        intro a _
        have hd := dd_bound hok C.m u v a
        rw [dd_toInt hok] at hd
        have hge := B_ge hok
        have h4 : (4 : ℤ) ≤ 2 ^ ((mkTrunc C).B + 1) := by
          calc (4 : ℤ) = 2 ^ 2 := by norm_num
            _ ≤ _ := pow_le_pow_right₀ (by norm_num) (by omega)
        have : (2 : ℤ) ^ (2 * (mkTrunc C).B + 2) = 2 ^ ((mkTrunc C).B + 1) * 2 ^ ((mkTrunc C).B + 1) := by
          rw [← pow_add]; ring_nf
        rw [this]; nlinarith [abs_nonneg (D' C C.m u v a)]
      calc _ ≤ ∑ a ∈ Finset.range C.m, (2 : ℤ) ^ (2 * (mkTrunc C).B + 2) := Finset.sum_le_sum this
        _ = C.m * 2 ^ (2 * (mkTrunc C).B + 2) := by simp
        _ ≤ 2 ^ 59 := by
          have : (2 : ℤ) ^ (2 * (mkTrunc C).B + 4) = 2 ^ (2 * (mkTrunc C).B + 2) * 4 := by ring
          nlinarith [Int.natCast_nonneg C.m, pow_pos (two_pos : (0 : ℤ) < 2) (2 * (mkTrunc C).B + 2)]
    have hR := R64_toInt hok
    have hsq := sq_bounds (C := C) u v
    rw [Finset.sum_sub_distrib, ← hS, ← hE] at hsq
    rw [Finset.sum_add_distrib, ← hS, ← hE] at hsq
    have hW : (0 : ℤ) < 4 ^ (mkTrunc C).w := by positivity
    have hden : 0 < C.r2d * 4 ^ (mkTrunc C).w := by positivity
    have hdiv1 := Int.ediv_mul_le (4 * C.r2n) hden.ne'
    have hdiv2 := Int.lt_ediv_add_one_mul_self (4 * C.r2n) hden
    set R := 4 * C.r2n / (C.r2d * 4 ^ (mkTrunc C).w)
    set S := ((mkTrunc C).dsq C.m u v C.m).toInt
    set E := ((mkTrunc C).derr C.m u v C.m).toInt
    by_cases h1 : (mkTrunc C).dsq C.m u v C.m + (mkTrunc C).derr C.m u v C.m ≤ (mkTrunc C).R64
    · rw [if_pos h1] at hs; cases hs
      rw [Int64.le_iff_toInt_le, toInt_add_of (by omega) (by omega), hR] at h1
      simp only [Cfg.near, eq_comm (a := true), decide_eq_true_eq]
      have h1' : S + E ≤ R := le_trans h1 (min_le_left _ _)
      calc C.r2d * C.sq u v ≤ C.r2d * (4 ^ (mkTrunc C).w * (S + E)) := by
            exact mul_le_mul_of_nonneg_left hsq.2 hd.le
        _ ≤ C.r2d * (4 ^ (mkTrunc C).w * R) := by gcongr
        _ = R * (C.r2d * 4 ^ (mkTrunc C).w) := by ring
        _ ≤ 4 * C.r2n := hdiv1
    rw [if_neg h1] at hs
    by_cases h2 : (mkTrunc C).R64 < (mkTrunc C).dsq C.m u v C.m - (mkTrunc C).derr C.m u v C.m
    swap
    · rw [if_neg h2] at hs; cases hs
    rw [if_pos h2] at hs; cases hs
    rw [Int64.lt_iff_toInt_lt, toInt_sub_of (by omega) (by omega), hR] at h2
    have hRlt : R < 2 ^ 62 := by
      by_contra hc; push Not at hc; rw [min_eq_right hc] at h2; omega
    rw [min_eq_left hRlt.le] at h2
    simp only [Cfg.near, eq_comm (a := false), decide_eq_false_iff_not, not_le]
    calc 4 * C.r2n < (R + 1) * (C.r2d * 4 ^ (mkTrunc C).w) := hdiv2
      _ = C.r2d * (4 ^ (mkTrunc C).w * (R + 1)) := by ring
      _ ≤ C.r2d * (4 ^ (mkTrunc C).w * (S - E)) := by gcongr; omega
      _ ≤ C.r2d * C.sq u v := mul_le_mul_of_nonneg_left hsq.1 hd.le

end Trunc

/-- **The `2r` test through the filter is the exact `2r` test.** -/
theorem nearF_eq (C : Cfg) (u v : ℕ) : C.nearF (mkTrunc C) u v = C.near u v := by
  unfold Cfg.nearF
  split
  · next b hb => exact Trunc.nearApprox_sound hb
  · rfl

theorem ballF_eq (C : Cfg) (x : ℕ) : C.ballF (mkTrunc C) x = C.ball x := by
  unfold Cfg.ballF Cfg.ball
  congr 1; funext j; rw [nearF_eq]

/-! ## The slack filter -/

/-- One coordinate of the slack: `(Q+k)² − 2(Q+k)F − 2(Q+k)Φ ≥ Q² − 2QF − (4|Q| + 2|F| + 3)`
for `|k| ≤ 1`, `0 ≤ Φ ≤ 1`. -/
theorem slack_coord (Q F k Φ : ℝ) (hk : |k| ≤ 1) (hΦ0 : 0 ≤ Φ) (hΦ1 : Φ ≤ 1) :
    Q ^ 2 - 2 * Q * F - (4 * |Q| + 2 * |F| + 3) ≤
      (Q + k) ^ 2 - 2 * (Q + k) * F - 2 * (Q + k) * Φ := by
  have hk' := abs_le.1 hk
  have e1 : -(|Q| * 1) ≤ Q * k := by
    have := neg_abs_le (Q * k); rw [abs_mul] at this
    nlinarith [abs_nonneg Q, abs_nonneg k]
  have e2 : k * F ≤ |F| := by
    have := le_abs_self (k * F); rw [abs_mul] at this
    nlinarith [abs_nonneg F, abs_nonneg k]
  have e3 : Q * Φ ≤ |Q| := by
    have := le_abs_self (Q * Φ); rw [abs_mul, abs_of_nonneg hΦ0] at this
    nlinarith [abs_nonneg Q]
  have e4 : k * Φ ≤ 1 := by nlinarith
  nlinarith [sq_nonneg k]

namespace Trunc

variable {C : Cfg}

/-- The scaled witness of `fOf`, as integers. -/
theorem fOf_spec {E : Array ℤ} {den : ℤ} {f : Array Int64}
    (hf : (mkTrunc C).fOf C.m E den = some f) :
    (mkTrunc C).ok = true ∧ 0 < den ∧ ∀ a < C.m,
      (f.getD a 0).toInt = E.getD a 0 / (den * 2 ^ (mkTrunc C).w) ∧
      |E.getD a 0 / (den * 2 ^ (mkTrunc C).w)| < 2 ^ ((mkTrunc C).B + 1) := by
  unfold fOf at hf
  split at hf
  swap
  · cases hf
  next h1 =>
  simp only at hf
  split at hf
  swap
  · cases hf
  next h2 =>
  cases hf
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h1
  refine ⟨h1.1, h1.2, fun a ha => ?_⟩
  rw [Array.all_eq_true_iff_forall_mem] at h2
  have hb := h2 (E.getD a 0 / (den * (mkTrunc C).pw)) (by simp [Array.mem_map]; exact ⟨a, ha, rfl⟩)
  simp only [decide_eq_true_eq] at hb
  have hpw : (mkTrunc C).pw = 2 ^ (mkTrunc C).w := rfl
  have hb' : |E.getD a 0 / (den * 2 ^ (mkTrunc C).w)| < 2 ^ ((mkTrunc C).B + 1) := by
    rw [← hpw, Int.abs_eq_natAbs]; exact_mod_cast hb
  have hB := B_le h1.1
  have hp : (2 : ℤ) ^ ((mkTrunc C).B + 1) ≤ 2 ^ 29 := pow_le_pow_right₀ (by norm_num) (by omega)
  refine ⟨?_, hb'⟩
  have hab := abs_lt.1 hb'
  have hget : (Array.map Int64.ofInt (Array.map (fun a => E.getD a 0 / (den * (mkTrunc C).pw))
      (Array.range C.m))).getD a 0 = Int64.ofInt (E.getD a 0 / (den * (mkTrunc C).pw)) := by
    simp [Array.getD, ha]
  rw [hget, hpw, toInt_ofInt_of (by omega) (by omega)]

theorem slackA_toInt {E : Array ℤ} {den : ℤ} {f : Array Int64}
    (hf : (mkTrunc C).fOf C.m E den = some f) (x z : ℕ) :
    ((mkTrunc C).slackA C.m x z f C.m).toInt = ∑ a ∈ Finset.range C.m,
      (D' C C.m z x a ^ 2 - 2 * (f.getD a 0).toInt * D' C C.m z x a) := by
  obtain ⟨hok, -, hfa⟩ := fOf_spec hf
  have hB := B_le hok
  have hm := mB hok
  have h2 : (2 : Int64).toInt = 2 := toInt_lit 2 (by norm_num)
  have hX : (2 : ℤ) ^ ((mkTrunc C).B + 1) ≤ 2 ^ 29 := pow_le_pow_right₀ (by norm_num) (by omega)
  have hXX : (2 : ℤ) ^ ((mkTrunc C).B + 1) * 2 ^ ((mkTrunc C).B + 1) * 4 =
      2 ^ (2 * (mkTrunc C).B + 4) := by rw [← pow_add]; ring_nf
  unfold slackA
  rw [sum64_toInt _ (fun a => D' C C.m z x a ^ 2 - 2 * (f.getD a 0).toInt * D' C C.m z x a)
    (2 ^ (2 * (mkTrunc C).B + 4))]
  · simp
  · intro a ha
    have hQ := abs_lt.1 (dd_bound hok C.m z x a)
    have hF := abs_lt.1 (hfa a ha).2
    rw [← (hfa a ha).1] at hF
    set Q := ((mkTrunc C).dd C.m z x a).toInt
    set F := (f.getD a 0).toInt
    set X : ℤ := 2 ^ ((mkTrunc C).B + 1)
    have hX0 : 0 < X := by positivity
    have hQQ : |Q * Q| < X * X := by
      rw [abs_mul]; exact mul_self_lt_mul_self (abs_nonneg _) (abs_lt.2 hQ)
    have hFQ : |2 * F * Q| < 2 * X * X := by
      rw [abs_mul, abs_mul, abs_two]
      have h1 := abs_lt.2 hF
      have h2 := abs_lt.2 hQ
      have : |F| * |Q| < X * X := by
        calc |F| * |Q| ≤ |F| * X := by gcongr
          _ < X * X := by nlinarith
      nlinarith
    have hXX' : X * X ≤ 2 ^ 58 := by nlinarith
    have e1 : ((mkTrunc C).dd C.m z x a * (mkTrunc C).dd C.m z x a).toInt = Q * Q :=
      toInt_mul_of (by linarith [(abs_lt.1 hQQ).1]) (by linarith [(abs_lt.1 hQQ).2])
    have e2 : (2 * f.getD a 0).toInt = 2 * F := toInt_mul_of (by rw [h2]; linarith)
      (by rw [h2]; linarith)
    have e3 : (2 * f.getD a 0 * (mkTrunc C).dd C.m z x a).toInt = 2 * F * Q := by
      rw [toInt_mul_of, e2] <;> rw [e2] <;> linarith [(abs_lt.1 hFQ).1, (abs_lt.1 hFQ).2]
    have hQD : Q = D' C C.m z x a := dd_toInt hok C.m z x a
    refine ⟨?_, ?_⟩
    · rw [toInt_sub_of, e1, e3, ← hQD, sq] <;> rw [e1, e3] <;>
        linarith [(abs_lt.1 hQQ).1, (abs_lt.1 hQQ).2, (abs_lt.1 hFQ).1, (abs_lt.1 hFQ).2]
    · rw [← hQD]
      have : |Q ^ 2 - 2 * F * Q| ≤ |Q * Q| + |2 * F * Q| := by rw [sq]; exact abs_sub _ _
      linarith [mul_pos hX0 hX0]
  · simp only [Int64.toInt_zero, abs_zero, zero_add]
    nlinarith [Int.natCast_nonneg C.m]

theorem slackE_toInt {E : Array ℤ} {den : ℤ} {f : Array Int64}
    (hf : (mkTrunc C).fOf C.m E den = some f) (x z : ℕ) :
    ((mkTrunc C).slackE C.m x z f C.m).toInt = ∑ a ∈ Finset.range C.m,
      (4 * |D' C C.m z x a| + 2 * |(f.getD a 0).toInt| + 3) := by
  obtain ⟨hok, -, hfa⟩ := fOf_spec hf
  have hB := B_le hok
  have hBg := B_ge hok
  have hm := mB hok
  have h2 : (2 : Int64).toInt = 2 := toInt_lit 2 (by norm_num)
  have h3 : (3 : Int64).toInt = 3 := toInt_lit 3 (by norm_num)
  have h4 : (4 : Int64).toInt = 4 := toInt_lit 4 (by norm_num)
  have hX : (2 : ℤ) ^ ((mkTrunc C).B + 1) ≤ 2 ^ 29 := pow_le_pow_right₀ (by norm_num) (by omega)
  have hX4 : (4 : ℤ) ≤ 2 ^ ((mkTrunc C).B + 1) := by
    calc (4 : ℤ) = 2 ^ 2 := by norm_num
      _ ≤ _ := pow_le_pow_right₀ (by norm_num) (by omega)
  have hXX : (2 : ℤ) ^ ((mkTrunc C).B + 1) * 2 ^ ((mkTrunc C).B + 1) * 4 =
      2 ^ (2 * (mkTrunc C).B + 4) := by rw [← pow_add]; ring_nf
  unfold slackE
  rw [sum64_toInt _ (fun a => 4 * |D' C C.m z x a| + 2 * |(f.getD a 0).toInt| + 3)
    (2 ^ (2 * (mkTrunc C).B + 4))]
  · simp
  · intro a ha
    have hQ := abs_lt.1 (dd_bound hok C.m z x a)
    have hF := abs_lt.1 (hfa a ha).2
    rw [← (hfa a ha).1] at hF
    set X : ℤ := 2 ^ ((mkTrunc C).B + 1)
    have aQ := toInt_abs64 (a := (mkTrunc C).dd C.m z x a) (by linarith)
    have aF := toInt_abs64 (a := f.getD a 0) (by linarith)
    have bQ : |((mkTrunc C).dd C.m z x a).toInt| < X := abs_lt.2 hQ
    have bF : |(f.getD a 0).toInt| < X := abs_lt.2 hF
    have e1 : (4 * abs64 ((mkTrunc C).dd C.m z x a)).toInt = 4 * |D' C C.m z x a| := by
      rw [toInt_mul_of, h4, aQ, dd_toInt hok] <;> rw [h4, aQ] <;>
        linarith [abs_nonneg ((mkTrunc C).dd C.m z x a).toInt]
    have e2 : (2 * abs64 (f.getD a 0)).toInt = 2 * |(f.getD a 0).toInt| := by
      rw [toInt_mul_of, h2, aF] <;> rw [h2, aF] <;> linarith [abs_nonneg (f.getD a 0).toInt]
    have bD : |D' C C.m z x a| < X := by rw [D', ← dd_toInt hok]; exact bQ
    have e12 : (4 * abs64 ((mkTrunc C).dd C.m z x a) + 2 * abs64 (f.getD a 0)).toInt =
        4 * |D' C C.m z x a| + 2 * |(f.getD a 0).toInt| := by
      rw [toInt_add_of, e1, e2] <;> rw [e1, e2] <;>
        linarith [abs_nonneg (D' C C.m z x a), abs_nonneg (f.getD a 0).toInt]
    refine ⟨?_, ?_⟩
    · rw [toInt_add_of, e12, h3] <;> rw [e12, h3] <;>
        linarith [abs_nonneg (D' C C.m z x a), abs_nonneg (f.getD a 0).toInt]
    · rw [abs_of_nonneg (by positivity)]
      nlinarith [abs_nonneg (D' C C.m z x a), abs_nonneg (f.getD a 0).toInt]
  · simp only [Int64.toInt_zero, abs_zero, zero_add]
    nlinarith [Int.natCast_nonneg C.m]

end Trunc

/-- **One acceptance inequality through the filter is the exact inequality.** -/
theorem slackGe0_iff (C : Cfg) (x z : ℕ) (E : Array ℤ) (den : ℤ) :
    C.slackGe0 (mkTrunc C) ((mkTrunc C).fOf C.m E den) x E den z =
      decide (2 * C.dotE x E z ≤ den * C.sq x z) := by
  unfold Cfg.slackGe0
  split
  swap
  · rfl
  next f hf =>
  simp only
  split_ifs with hle
  swap
  · rfl
  symm
  rw [decide_eq_true_eq]
  obtain ⟨hok, hden, hfa⟩ := Trunc.fOf_spec hf
  rw [Int64.le_iff_toInt_le, Trunc.slackA_toInt hf, Trunc.slackE_toInt hf] at hle
  set P : ℤ := 2 ^ (mkTrunc C).w
  have hP : (0 : ℤ) < P := by positivity
  have hDP : 0 < den * P := mul_pos hden hP
  -- per coordinate, in ℤ via ℝ
  have coord : ∀ a < C.m, den * P ^ 2 * (Trunc.D' C C.m z x a ^ 2 -
      2 * (f.getD a 0).toInt * Trunc.D' C C.m z x a -
      (4 * |Trunc.D' C C.m z x a| + 2 * |(f.getD a 0).toInt| + 3)) ≤
      den * (C.q x z a * C.q x z a) - 2 * (C.q x z a * E.getD a 0) := by
    intro a ha
    obtain ⟨hz, hz0, hz1⟩ := Trunc.c_decomp C z a
    obtain ⟨hx, hx0, hx1⟩ := Trunc.c_decomp C x a
    have hq : C.q x z a = P * Trunc.D' C C.m z x a + (C.c z a % P - C.c x a % P) := by
      simp only [Cfg.q, Trunc.D']; linarith [hz, hx]
    have hE : E.getD a 0 = den * P * (f.getD a 0).toInt + E.getD a 0 % (den * P) := by
      rw [(hfa a ha).1]; exact (Int.mul_ediv_add_emod _ _).symm
    have hφ0 : 0 ≤ E.getD a 0 % (den * P) := Int.emod_nonneg _ hDP.ne'
    have hφ1 : E.getD a 0 % (den * P) < den * P := Int.emod_lt_of_pos _ hDP
    rw [hq, hE]
    set Q := Trunc.D' C C.m z x a
    set F := (f.getD a 0).toInt
    set δ := C.c z a % P - C.c x a % P
    set φ := E.getD a 0 % (den * P)
    have hPr : (0 : ℝ) < P := by exact_mod_cast hP
    have hDr : (0 : ℝ) < den := by exact_mod_cast hden
    have hk : |(δ : ℝ) / P| ≤ 1 := by
      rw [abs_div, abs_of_pos hPr, div_le_one hPr, abs_le]
      constructor <;> simp only [δ] <;> push_cast <;>
        linarith [(Int.cast_lt (R := ℝ)).2 hz1, (Int.cast_lt (R := ℝ)).2 hx1,
          (Int.cast_nonneg (R := ℝ) hz0), (Int.cast_nonneg (R := ℝ) hx0)]
    have hΦ0 : (0 : ℝ) ≤ (φ : ℝ) / (den * P) := div_nonneg (by exact_mod_cast hφ0) (by positivity)
    have hΦ1 : (φ : ℝ) / (den * P) ≤ 1 := by
      rw [div_le_one (by positivity)]; exact_mod_cast hφ1.le
    have key := slack_coord (Q : ℝ) (F : ℝ) _ _ hk hΦ0 hΦ1
    have expand : ((den * ((P * Q + δ) * (P * Q + δ)) - 2 * ((P * Q + δ) *
        (den * P * F + φ)) : ℤ) : ℝ) = (den : ℝ) * (P : ℝ) ^ 2 * (((Q : ℝ) + δ / P) ^ 2 -
          2 * ((Q : ℝ) + δ / P) * F - 2 * ((Q : ℝ) + δ / P) * (φ / (den * P))) := by
      push_cast; field_simp; ring
    have lhs : ((den * P ^ 2 * (Q ^ 2 - 2 * F * Q - (4 * |Q| + 2 * |F| + 3)) : ℤ) : ℝ) =
        (den : ℝ) * (P : ℝ) ^ 2 * ((Q : ℝ) ^ 2 - 2 * Q * F - (4 * |(Q : ℝ)| + 2 * |(F : ℝ)| + 3)) := by
      push_cast; ring
    have hc : (0 : ℝ) ≤ (den : ℝ) * (P : ℝ) ^ 2 := by positivity
    have := mul_le_mul_of_nonneg_left key hc
    exact_mod_cast (show ((den * P ^ 2 * (Q ^ 2 - 2 * F * Q - (4 * |Q| + 2 * |F| + 3)) : ℤ) : ℝ) ≤
      ((den * ((P * Q + δ) * (P * Q + δ)) - 2 * ((P * Q + δ) * (den * P * F + φ)) : ℤ) : ℝ) by
        rw [lhs, expand]; exact this)
  -- sum over the coordinates
  have hsum : den * P ^ 2 * ∑ a ∈ Finset.range C.m, (Trunc.D' C C.m z x a ^ 2 -
      2 * (f.getD a 0).toInt * Trunc.D' C C.m z x a -
      (4 * |Trunc.D' C C.m z x a| + 2 * |(f.getD a 0).toInt| + 3)) ≤
      den * C.sq x z - 2 * C.dotE x E z := by
    rw [Cfg.sq, Cfg.dq, Cfg.dotE, sumTo_eq, sumTo_eq, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
      ← Finset.sum_sub_distrib]
    exact Finset.sum_le_sum fun a ha => coord a (Finset.mem_range.1 ha)
  rw [Finset.sum_sub_distrib] at hsum
  have h0 : 0 ≤ den * P ^ 2 * (∑ a ∈ Finset.range C.m, (Trunc.D' C C.m z x a ^ 2 -
      2 * (f.getD a 0).toInt * Trunc.D' C C.m z x a) - ∑ a ∈ Finset.range C.m,
      (4 * |Trunc.D' C C.m z x a| + 2 * |(f.getD a 0).toInt| + 3)) :=
    mul_nonneg (by positivity) (by linarith)
  linarith

end DualAlpha
