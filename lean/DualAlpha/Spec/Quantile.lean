import Mathlib

/-!
# Order statistics are monotone: the `s0` upper bound

`s0′ = 2·q95 d(F(z), Y) ≥ 2·q95 d(P F(z), P Y)` for a 1-Lipschitz `P`
(`carried_alpha.quantile_radius`, numpy's `quantile`, method "linear").

* `IsOrderStat a k v` — `v` is the `k`-th smallest (0-indexed) value of the finite family `a`:
  at least `k + 1` entries are `≤ v` and at most `k` are `< v`. This is exactly the `k`-th entry
  of the sorted array: `orderStat_unique` (it pins `v` down) and `orderStat_exists` (it exists for
  `k < n`), both proved.
* `orderStat_mono` — **pointwise domination ⇒ order statistics dominate**.
* `linear_quantile_mono` — numpy's linear interpolation `(1 − f)·x_(lo) + f·x_(hi)`, `f ∈ [0, 1]`,
  is monotone too.
* `infDist_comp_le` — `d(P x, P Y) ≤ d(x, Y)` for 1-Lipschitz `P`.
* `s0_upper_bound` — the composition.
-/

namespace DualAlpha.Spec

open Finset

section OrderStat

variable {ι α : Type*} [Fintype ι] [LinearOrder α]

/-- `v` is the `k`-th order statistic (0-indexed) of `a`. -/
def IsOrderStat (a : ι → α) (k : ℕ) (v : α) : Prop :=
  k + 1 ≤ (univ.filter (fun i => a i ≤ v)).card ∧ (univ.filter (fun i => a i < v)).card ≤ k

theorem orderStat_mono {a b : ι → α} (hab : ∀ i, a i ≤ b i) {k : ℕ} {v w : α}
    (hv : IsOrderStat a k v) (hw : IsOrderStat b k w) : v ≤ w := by
  by_contra hcon
  push Not at hcon
  have hsub : univ.filter (fun i => b i ≤ w) ⊆ univ.filter (fun i => a i < v) := by
    intro i hi
    simp only [mem_filter, mem_univ, true_and] at hi ⊢
    exact lt_of_le_of_lt ((hab i).trans hi) hcon
  have := card_le_card hsub
  have := hw.1
  have := hv.2
  omega

theorem orderStat_unique {a : ι → α} {k : ℕ} {v w : α} (hv : IsOrderStat a k v)
    (hw : IsOrderStat a k w) : v = w :=
  le_antisymm (orderStat_mono (fun _ => le_rfl) hv hw) (orderStat_mono (fun _ => le_rfl) hw hv)

theorem orderStat_exists (a : ι → α) {k : ℕ} (hk : k < Fintype.card ι) :
    ∃ v, IsOrderStat a k v := by
  classical
  set S := univ.filter (fun i => k + 1 ≤ (univ.filter (fun j => a j ≤ a i)).card) with hS
  have hne : (univ : Finset ι).Nonempty := univ_nonempty_iff.2 (Fintype.card_pos_iff.1 (by omega))
  obtain ⟨im, -, him⟩ := exists_max_image univ a hne
  have himS : im ∈ S := by
    simp only [hS, mem_filter, mem_univ, true_and]
    have : univ.filter (fun j => a j ≤ a im) = univ := by
      ext j; simp [him j (mem_univ j)]
    rw [this, card_univ]; omega
  obtain ⟨i0, hi0S, hi0⟩ := exists_min_image S a ⟨im, himS⟩
  refine ⟨a i0, (mem_filter.1 hi0S).2, ?_⟩
  by_contra hcon
  push Not at hcon
  set T := univ.filter (fun i => a i < a i0) with hT
  have hTne : T.Nonempty := card_pos.1 (by omega)
  obtain ⟨i1, hi1T, hi1⟩ := exists_max_image T a hTne
  have hlt : a i1 < a i0 := (mem_filter.1 hi1T).2
  have hsub : T ⊆ univ.filter (fun j => a j ≤ a i1) := by
    intro j hj; simp only [mem_filter, mem_univ, true_and]; exact hi1 j hj
  have hi1S : i1 ∈ S := by
    simp only [hS, mem_filter, mem_univ, true_and]
    have := card_le_card hsub; omega
  exact absurd (hi0 i1 hi1S) (not_le.2 hlt)

/-- numpy's "linear" quantile between two order statistics is monotone under domination. -/
theorem linear_quantile_mono {a b : ι → ℝ} (hab : ∀ i, a i ≤ b i) {lo hi : ℕ} {f : ℝ}
    (hf0 : 0 ≤ f) (hf1 : f ≤ 1) {vlo vhi wlo whi : ℝ}
    (hvlo : IsOrderStat a lo vlo) (hvhi : IsOrderStat a hi vhi)
    (hwlo : IsOrderStat b lo wlo) (hwhi : IsOrderStat b hi whi) :
    (1 - f) * vlo + f * vhi ≤ (1 - f) * wlo + f * whi := by
  have h1 := orderStat_mono hab hvlo hwlo
  have h2 := orderStat_mono hab hvhi hwhi
  nlinarith

end OrderStat

section Distances

variable {E F : Type*} [PseudoMetricSpace E] [PseudoMetricSpace F] {n : ℕ}

/-- `d(P x, P Y) ≤ d(x, Y)` for a 1-Lipschitz `P` and a nonempty finite `Y`. -/
theorem infDist_comp_le {P : E → F} (hP : LipschitzWith 1 P) (Y : Fin (n + 1) → E) (x : E) :
    Metric.infDist (P x) (Set.range (P ∘ Y)) ≤ Metric.infDist x (Set.range Y) := by
  refine (Metric.le_infDist (Set.range_nonempty Y)).2 ?_
  rintro _ ⟨j, rfl⟩
  calc Metric.infDist (P x) (Set.range (P ∘ Y)) ≤ dist (P x) (P (Y j)) :=
        Metric.infDist_le_dist_of_mem ⟨j, rfl⟩
    _ ≤ dist x (Y j) := by
        have := hP.dist_le_mul x (Y j); simpa using this

/-- **The `s0` upper bound**: with `d z = d(F z, Y)` (unprojected) and `d′ z = d(P F z, P Y)`
(projected) over the reference, every order statistic — hence numpy's linear `q`-quantile for
any `q`, in particular `q95` — of `d′` is at most that of `d`; so
`s0′ = 2·q95(d) ≥ 2·q95(d′)`. -/
theorem s0_upper_bound {ι : Type*} [Fintype ι] {P : E → F} (hP : LipschitzWith 1 P)
    (Y : Fin (n + 1) → E) (Fz : ι → E) {lo hi : ℕ} {f : ℝ} (hf0 : 0 ≤ f) (hf1 : f ≤ 1)
    {vlo vhi wlo whi : ℝ}
    (hvlo : IsOrderStat (fun z => Metric.infDist (P (Fz z)) (Set.range (P ∘ Y))) lo vlo)
    (hvhi : IsOrderStat (fun z => Metric.infDist (P (Fz z)) (Set.range (P ∘ Y))) hi vhi)
    (hwlo : IsOrderStat (fun z => Metric.infDist (Fz z) (Set.range Y)) lo wlo)
    (hwhi : IsOrderStat (fun z => Metric.infDist (Fz z) (Set.range Y)) hi whi) :
    2 * ((1 - f) * vlo + f * vhi) ≤ 2 * ((1 - f) * wlo + f * whi) := by
  have := linear_quantile_mono (fun z => infDist_comp_le hP Y (Fz z)) hf0 hf1 hvlo hvhi hwlo hwhi
  linarith

end Distances

end DualAlpha.Spec
