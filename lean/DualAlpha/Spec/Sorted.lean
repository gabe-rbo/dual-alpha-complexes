import Mathlib
import DualAlpha.Spec.Delta

/-!
# Invariants that make runtime work skippable

* `isinSorted_eq` — **the merge-walk membership test** (`isin_rows`): if the queries are sorted
  (non-strictly) and the table strictly sorted, one linear merge-walk answers every membership
  query; no re-sort, no hashing. The executable module keeps every simplex array sorted by
  construction and calls this instead of `np.lexsort` each time.
* `lazy_generation_injective` — each lazy coface `σ` is generated from exactly one pair
  `(τ, v)`, namely `v = max σ`, `τ = σ \ {v}`: the raw candidate count of `lazy_cofaces` has no
  duplicates, so the budget count is the candidate count (no deduplication pass needed).
-/

namespace DualAlpha.Spec

section Merge

variable {α : Type*} [LinearOrder α]

/-- The merge-walk: for each query of `as` (sorted), is it in `bs` (strictly sorted)? -/
def isinSorted : List α → List α → List Bool
  | [], _ => []
  | _ :: as, [] => false :: isinSorted as []
  | a :: as, b :: bs =>
    if a < b then false :: isinSorted as (b :: bs)
    else if a = b then true :: isinSorted as (b :: bs)
    else isinSorted (a :: as) bs
  termination_by as bs => as.length + bs.length

theorem isinSorted_eq : ∀ (as bs : List α), as.Pairwise (· ≤ ·) → bs.Pairwise (· < ·) →
    isinSorted as bs = as.map (fun a => decide (a ∈ bs))
  | [], _, _, _ => by simp [isinSorted]
  | a :: as, [], ha, _ => by
    rw [isinSorted, isinSorted_eq as [] (List.pairwise_cons.1 ha).2 List.Pairwise.nil]; simp
  | a :: as, b :: bs, ha, hb => by
    have ha' := List.pairwise_cons.1 ha
    have hb' := List.pairwise_cons.1 hb
    rw [isinSorted]
    split_ifs with h1 h2
    · rw [isinSorted_eq as (b :: bs) ha'.2 hb, List.map_cons]
      congr 1
      symm
      rw [decide_eq_false_iff_not]
      simp only [List.mem_cons, not_or]
      exact ⟨ne_of_lt h1, fun hm => absurd (hb'.1 a hm) (not_lt.2 (le_of_lt h1))⟩
    · rw [isinSorted_eq as (b :: bs) ha'.2 hb, List.map_cons, h2]; simp
    · have hba : b < a := lt_of_le_of_ne (not_lt.1 h1) (Ne.symm h2)
      rw [isinSorted_eq (a :: as) bs ha hb'.2]
      refine List.map_congr_left (fun x hx => ?_)
      have hxa : a ≤ x := by
        rcases List.mem_cons.1 hx with rfl | hx
        · exact le_rfl
        · exact ha'.1 x hx
      have : x ≠ b := ne_of_gt (lt_of_lt_of_le hba hxa)
      simp [this]
  termination_by as bs => as.length + bs.length

end Merge

/-- **Each lazy coface is generated once**: if `v` exceeds every vertex of `τ`, `v'` every vertex
of `τ'`, and `insert v τ = insert v' τ'`, then `v = v'` and `τ = τ'`. -/
theorem lazy_generation_injective {N : ℕ} {τ τ' : Finset (Fin N)} {v v' : Fin N}
    (hv : ∀ u ∈ τ, u < v) (hv' : ∀ u ∈ τ', u < v') (h : insert v τ = insert v' τ') :
    v = v' ∧ τ = τ' := by
  have hvv : v = v' := by
    have h1 : v ∈ insert v' τ' := h ▸ Finset.mem_insert_self v τ
    have h2 : v' ∈ insert v τ := h.symm ▸ Finset.mem_insert_self v' τ'
    rcases Finset.mem_insert.1 h1 with e | h1
    · exact e
    rcases Finset.mem_insert.1 h2 with e | h2
    · exact e.symm
    exact absurd (lt_trans (hv' v h1) (hv v' h2)) (lt_irrefl v)
  subst hvv
  refine ⟨rfl, ?_⟩
  have hn : v ∉ τ := fun hm => lt_irrefl v (hv v hm)
  have hn' : v ∉ τ' := fun hm => lt_irrefl v (hv' v hm)
  rw [← Finset.erase_insert hn, h, Finset.erase_insert hn']

end DualAlpha.Spec
