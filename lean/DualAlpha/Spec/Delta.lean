import Mathlib

/-!
# The delta procedure `A_{l-1} → A_l` is exact (`alpha_complex_delta`)

The formal counterpart of `src/dualalpha/alpha.py::alpha_complex_delta` (and of
`lazy_cofaces`), abstracted over the membership test.

* Vertices are `Fin N` (the row labels, the same at every step of a chain).
* A simplex is a `Finset (Fin N)`; dimension `k` means `k + 1` vertices.
* `mem : Finset (Fin N) → Bool` is the **membership oracle** (in the code: the dual QP of
  `_solve_dimension` / `_solve_dimension_link`). It is a parameter: nothing here depends on how it
  is computed. `DualAlpha.Spec.Alpha` proves that the alpha membership predicate has the two properties
  required of it below.
* `near : Fin N → Fin N → Bool` is the **candidate graph** of dimension 1 (in the code: the
  Čech graph `_cech_graph`, pairs within `2r` with an outward rounding margin).

The two hypotheses on the oracle:
* `FaceClosed mem` — a nonempty face of a member is a member;
* `Local mem near` — the vertices of a member are pairwise `near` (for the alpha complex: pairwise
  within `2r`, `DualAlpha.Spec.alphaMem_local`, and the Čech graph contains every such pair).

**Everything in this file is computable** (no `Classical.choice` in the definitions): `level`,
`lazyCofaces`, `run` and `deltaStep` compile and run for any computable `mem` and `near`
(`#eval` in `DualAlpha.Spec.Model`). They use `Finset`; the array/merge-walk refinement is left to the
executable module.

Main results:
* `level_eq_spec` — the procedure (vertices; edges from the candidate graph; each higher dimension
  from the lazy cofaces of the dimension below) yields exactly the from-scratch complex
  `spec mem k = {σ : |σ| = k + 1, mem σ}` in every dimension.
* `cand_eq` — **the lazy candidate set**: the candidates of dimension `k + 2` are exactly the
  `(k+3)`-sets all of whose facets survived (the docstring's "LEMMA (the delta tests exactly the
  lazy set)").
* `run_eq_some` / `run_eq_none_iff` — the 20M-simplex budget: the procedure either refuses (no
  output) or returns exactly `spec`; it never returns a partial or wrong complex.
* `deltaStep_*` — the bookkeeping: `deleted ∪ kept = prev`, `kept ∪ inserted = new`,
  `new = (prev \ deleted) ∪ inserted`, the deletions split into "without QP" and "by QP", the QP
  tests split into "kept" and "insert" tests and together are the candidate set, and a
  deletion without QP in dimension `≥ 2` is exactly a simplex with a deleted facet.
* `deltaStep_arrays_indep` — **the new complex does not depend on `prev`** (so the chain may
  continue from any earlier step after a budget refusal).
-/

namespace DualAlpha.Spec

variable {N : ℕ}

/-- The oracle is closed under nonempty faces. -/
def FaceClosed (mem : Finset (Fin N) → Bool) : Prop :=
  ∀ σ τ : Finset (Fin N), τ.Nonempty → τ ⊆ σ → mem σ = true → mem τ = true

/-- The oracle is local for the candidate graph `near`: two vertices `u < v` of a member are
`near`. -/
def Local (mem : Finset (Fin N) → Bool) (near : Fin N → Fin N → Bool) : Prop :=
  ∀ σ, mem σ = true → ∀ u ∈ σ, ∀ v ∈ σ, u < v → near u v = true

/-- **The specification**: the `k`-simplices of the complex, from scratch. -/
def spec (mem : Finset (Fin N) → Bool) (k : ℕ) : Finset (Finset (Fin N)) :=
  (Finset.univ.powersetCard (k + 1)).filter (fun σ => mem σ = true)

/-- Dimension 0: the vertices the oracle accepts. -/
def level0 (mem : Finset (Fin N) → Bool) : Finset (Finset (Fin N)) :=
  (Finset.univ.image (fun v : Fin N => ({v} : Finset (Fin N)))).filter (fun σ => mem σ = true)

/-- The candidates of dimension 1: pairs `u < v` of accepted vertices that are `near`
(`alpha_complex_delta`, `k == 1`: `ix > row`, `alive[row] & alive[ix]`). -/
def cand1 (mem : Finset (Fin N) → Bool) (near : Fin N → Fin N → Bool) :
    Finset (Finset (Fin N)) :=
  ((Finset.univ ×ˢ Finset.univ).filter (fun p : Fin N × Fin N =>
      p.1 < p.2 ∧ near p.1 p.2 = true ∧ ({p.1} : Finset (Fin N)) ∈ level0 mem ∧
        ({p.2} : Finset (Fin N)) ∈ level0 mem)).image (fun p => ({p.1, p.2} : Finset (Fin N)))

/-- **`lazy_cofaces(F, E)`**: every `τ ∈ F` extended by a vertex `v` larger than all of `τ`
and adjacent (in `E`) to all of `τ`, kept when all its facets are in `F`. -/
def lazyCofaces (F E : Finset (Finset (Fin N))) : Finset (Finset (Fin N)) :=
  (F.biUnion (fun τ => (Finset.univ.filter (fun v : Fin N =>
      ∀ u ∈ τ, u < v ∧ ({u, v} : Finset (Fin N)) ∈ E)).image (fun v => insert v τ))).filter
    (fun σ => ∀ w ∈ σ, σ.erase w ∈ F)

/-- The levels the procedure builds: vertices, edges, then lazy cofaces of the level below,
each filtered by the oracle. -/
def level (mem : Finset (Fin N) → Bool) (near : Fin N → Fin N → Bool) :
    ℕ → Finset (Finset (Fin N))
  | 0 => level0 mem
  | 1 => (cand1 mem near).filter (fun σ => mem σ = true)
  | (k + 2) => (lazyCofaces (level mem near (k + 1))
      ((cand1 mem near).filter (fun σ => mem σ = true))).filter (fun σ => mem σ = true)

/-- The candidates the procedure tests in each dimension (in the code: `cand`). -/
def cand (mem : Finset (Fin N) → Bool) (near : Fin N → Fin N → Bool) :
    ℕ → Finset (Finset (Fin N))
  | 0 => Finset.univ.image (fun v : Fin N => ({v} : Finset (Fin N)))
  | 1 => cand1 mem near
  | (k + 2) => lazyCofaces (level mem near (k + 1)) (level mem near 1)

theorem level_eq_filter_cand (mem : Finset (Fin N) → Bool) (near : Fin N → Fin N → Bool)
    (k : ℕ) : level mem near k = (cand mem near k).filter (fun σ => mem σ = true) := by
  match k with
  | 0 => rfl
  | 1 => rfl
  | (k + 2) => rfl

section Proofs

variable {mem : Finset (Fin N) → Bool} {near : Fin N → Fin N → Bool}

theorem mem_spec {k : ℕ} {σ : Finset (Fin N)} :
    σ ∈ spec mem k ↔ σ.card = k + 1 ∧ mem σ = true := by
  simp [spec, Finset.mem_powersetCard]

theorem level0_eq_spec : level0 mem = spec mem 0 := by
  ext σ
  simp only [level0, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and, mem_spec,
    zero_add, Finset.card_eq_one]
  constructor
  · rintro ⟨⟨v, rfl⟩, h⟩; exact ⟨⟨v, rfl⟩, h⟩
  · rintro ⟨⟨v, rfl⟩, h⟩; exact ⟨⟨v, rfl⟩, h⟩

theorem mem_level0_singleton (hF : FaceClosed mem) {σ : Finset (Fin N)} (hσ : mem σ = true)
    {v : Fin N} (hv : v ∈ σ) : ({v} : Finset (Fin N)) ∈ level0 mem := by
  rw [level0_eq_spec, mem_spec]
  exact ⟨rfl, hF σ {v} (Finset.singleton_nonempty v) (Finset.singleton_subset_iff.2 hv) hσ⟩

theorem level1_eq_spec (hF : FaceClosed mem) (hL : Local mem near) :
    level mem near 1 = spec mem 1 := by
  ext σ
  simp only [level, Finset.mem_filter, cand1, Finset.mem_image, Finset.mem_product,
    Finset.mem_univ, true_and, mem_spec]
  constructor
  · rintro ⟨⟨⟨u, v⟩, ⟨huv, -, -, -⟩, rfl⟩, h⟩
    exact ⟨Finset.card_pair (ne_of_lt huv), h⟩
  · rintro ⟨hc, h⟩
    obtain ⟨u, v, huv, rfl⟩ := Finset.card_eq_two.1 hc
    refine ⟨?_, h⟩
    rcases lt_or_gt_of_ne huv with hlt | hlt
    · refine ⟨(u, v), ⟨hlt, hL _ h u (by simp) v (by simp) hlt, ?_, ?_⟩, rfl⟩
      · exact mem_level0_singleton hF h (by simp)
      · exact mem_level0_singleton hF h (by simp)
    · refine ⟨(v, u), ⟨hlt, hL _ h v (by simp) u (by simp) hlt, ?_, ?_⟩, Finset.pair_comm v u⟩
      · exact mem_level0_singleton hF h (by simp)
      · exact mem_level0_singleton hF h (by simp)

/-- Membership in `lazyCofaces`, unfolded. -/
theorem mem_lazyCofaces {F E : Finset (Finset (Fin N))} {σ : Finset (Fin N)} :
    σ ∈ lazyCofaces F E ↔
      (∃ τ ∈ F, ∃ v, (∀ u ∈ τ, u < v ∧ ({u, v} : Finset (Fin N)) ∈ E) ∧ insert v τ = σ) ∧
        ∀ w ∈ σ, σ.erase w ∈ F := by
  simp [lazyCofaces, Finset.mem_biUnion]

/-- Every element of `σ` other than its maximum lies below the maximum. -/
theorem lt_max'_of_mem_erase {σ : Finset (Fin N)} (hne : σ.Nonempty) {u : Fin N}
    (hu : u ∈ σ.erase (σ.max' hne)) : u < σ.max' hne :=
  lt_of_le_of_ne (σ.le_max' u (Finset.mem_of_mem_erase hu)) (Finset.ne_of_mem_erase hu)

/-- The lazy cofaces of `spec (k+1)` with the edges `spec 1` are exactly the `(k+3)`-sets whose
facets are all in `spec (k+1)` (needs only face closure). -/
theorem lazyCofaces_spec (hF : FaceClosed mem) (k : ℕ) (σ : Finset (Fin N)) :
    σ ∈ lazyCofaces (spec mem (k + 1)) (spec mem 1) ↔
      σ.card = k + 3 ∧ ∀ w ∈ σ, σ.erase w ∈ spec mem (k + 1) := by
  rw [mem_lazyCofaces]
  constructor
  · rintro ⟨⟨τ, hτ, v, hv, rfl⟩, hfac⟩
    refine ⟨?_, hfac⟩
    have hvτ : v ∉ τ := fun h => lt_irrefl v (hv v h).1
    rw [Finset.card_insert_of_notMem hvτ, (mem_spec.1 hτ).1]
  · rintro ⟨hc, hfac⟩
    refine ⟨?_, hfac⟩
    have hne : σ.Nonempty := Finset.card_pos.1 (by omega)
    set v := σ.max' hne with hvdef
    have hvσ : v ∈ σ := σ.max'_mem hne
    refine ⟨σ.erase v, hfac v hvσ, v, ?_, Finset.insert_erase hvσ⟩
    intro u hu
    have huv : u < v := lt_max'_of_mem_erase hne hu
    refine ⟨huv, ?_⟩
    -- the edge {u, v} lies in a facet σ.erase w with w ∉ {u, v}
    have hsub : ({u, v} : Finset (Fin N)) ⊆ σ := by
      intro x hx
      simp only [Finset.mem_insert, Finset.mem_singleton] at hx
      rcases hx with rfl | rfl
      · exact Finset.mem_of_mem_erase hu
      · exact hvσ
    have hcard : ({u, v} : Finset (Fin N)).card < σ.card := by
      rw [Finset.card_pair (ne_of_lt huv), hc]; omega
    obtain ⟨w, hwσ, hw⟩ := Finset.exists_of_ssubset
      (Finset.ssubset_iff_subset_ne.2 ⟨hsub, fun h => by rw [h] at hcard; exact lt_irrefl _ hcard⟩)
    have hsub' : ({u, v} : Finset (Fin N)) ⊆ σ.erase w := by
      intro x hx
      refine Finset.mem_erase.2 ⟨fun hxw => hw (hxw ▸ hx), hsub hx⟩
    have hmem := (mem_spec.1 (hfac w hwσ)).2
    exact mem_spec.2 ⟨Finset.card_pair (ne_of_lt huv),
      hF _ _ (Finset.insert_nonempty _ _) hsub' hmem⟩

theorem levelSucc_eq_spec (hF : FaceClosed mem) (hL : Local mem near) :
    ∀ k, level mem near (k + 1) = spec mem (k + 1)
  | 0 => level1_eq_spec hF hL
  | (k + 1) => by
    have ih := levelSucc_eq_spec hF hL k
    have h1 := level1_eq_spec hF hL
    show (lazyCofaces (level mem near (k + 1)) (level mem near 1)).filter _ = _
    rw [ih, h1]
    ext σ
    rw [Finset.mem_filter, lazyCofaces_spec hF, mem_spec]
    constructor
    · rintro ⟨⟨hc, -⟩, h⟩; exact ⟨hc, h⟩
    · rintro ⟨hc, h⟩
      refine ⟨⟨hc, fun w hw => mem_spec.2 ⟨?_, ?_⟩⟩, h⟩
      · rw [Finset.card_erase_of_mem hw, hc]; rfl
      · exact hF σ _ (Finset.card_pos.1 (by rw [Finset.card_erase_of_mem hw, hc]; omega))
          (Finset.erase_subset w σ) h

/-- **Delta correctness.** In every dimension the procedure yields exactly the from-scratch
complex. -/
theorem level_eq_spec (hF : FaceClosed mem) (hL : Local mem near) :
    ∀ k, level mem near k = spec mem k
  | 0 => level0_eq_spec
  | (k + 1) => levelSucc_eq_spec hF hL k

/-- **The lazy candidate set** (dimension `k + 2 ≥ 2`): exactly the `(k+3)`-sets all of whose
facets are in the new complex. -/
theorem cand_eq (hF : FaceClosed mem) (hL : Local mem near) (k : ℕ) :
    cand mem near (k + 2) =
      (Finset.univ.powersetCard (k + 3)).filter
        (fun σ => ∀ w ∈ σ, σ.erase w ∈ level mem near (k + 1)) := by
  ext σ
  show σ ∈ lazyCofaces (level mem near (k + 1)) (level mem near 1) ↔ _
  rw [level_eq_spec hF hL (k + 1), level_eq_spec hF hL 1, lazyCofaces_spec hF]
  simp [Finset.mem_powersetCard]

/-- The candidates of dimension 1 are the `near` pairs of accepted vertices. -/
theorem mem_cand1 {σ : Finset (Fin N)} :
    σ ∈ cand mem near 1 ↔ ∃ u v, u < v ∧ near u v = true ∧ mem {u} = true ∧ mem {v} = true ∧
      σ = {u, v} := by
  simp only [cand, cand1, Finset.mem_image, Finset.mem_filter, Finset.mem_product,
    Finset.mem_univ, true_and, level0]
  constructor
  · rintro ⟨⟨u, v⟩, ⟨h1, h2, ⟨_, h3⟩, ⟨_, h4⟩⟩, rfl⟩; exact ⟨u, v, h1, h2, h3, h4, rfl⟩
  · rintro ⟨u, v, h1, h2, h3, h4, rfl⟩
    exact ⟨(u, v), ⟨h1, h2, ⟨⟨u, rfl⟩, h3⟩, ⟨⟨v, rfl⟩, h4⟩⟩, rfl⟩

/-- Every accepted simplex was a candidate, and every candidate has the right size. -/
theorem level_subset_cand (k : ℕ) : level mem near k ⊆ cand mem near k := by
  rw [level_eq_filter_cand]; exact Finset.filter_subset _ _

end Proofs

/-! ## The budget (`max_simplices`) -/

/-- The budget refusal at dimension `k ≥ 1`: a nonempty candidate set whose size plus the
simplices accepted below `k` exceeds the budget (`len(cand) and len(cand) + n_total >
max_simplices`; the early refusal inside `lazy_cofaces` is the same condition, since its count
only grows to `len(cand)`). -/
def refuses (mem : Finset (Fin N) → Bool) (near : Fin N → Fin N → Bool) (budget k : ℕ) : Prop :=
  (cand mem near k).Nonempty ∧
    budget < (cand mem near k).card + ∑ j ∈ Finset.range k, (level mem near j).card

instance (mem : Finset (Fin N) → Bool) (near : Fin N → Fin N → Bool) (budget k : ℕ) :
    Decidable (refuses mem near budget k) := by
  unfold refuses; infer_instance

/-- The procedure with the budget: `none` = `AlphaBudgetExceeded`, else the levels
`0 … maxDim`. -/
def run (mem : Finset (Fin N) → Bool) (near : Fin N → Fin N → Bool) (maxDim budget : ℕ) :
    Option (ℕ → Finset (Finset (Fin N))) :=
  if (List.range' 1 maxDim).any (fun k => decide (refuses mem near budget k)) then none
  else some (fun k => if k ≤ maxDim then level mem near k else ∅)

/-- **Budget semantics, part 1**: when the procedure returns, it returns exactly the
from-scratch complex in every dimension `≤ maxDim` (nothing above). -/
theorem run_eq_some {mem : Finset (Fin N) → Bool} {near : Fin N → Fin N → Bool}
    (hF : FaceClosed mem) (hL : Local mem near) {maxDim budget : ℕ}
    {A : ℕ → Finset (Finset (Fin N))} (h : run mem near maxDim budget = some A) :
    ∀ k, A k = if k ≤ maxDim then spec mem k else ∅ := by
  unfold run at h
  split_ifs at h with hr
  injection h with h
  subst h
  intro k
  by_cases hk : k ≤ maxDim <;> simp [hk, level_eq_spec hF hL]

/-- **Budget semantics, part 2**: the refusal happens exactly when some dimension
`1 ≤ k ≤ maxDim` is over the budget — never a partial complex. -/
theorem run_eq_none_iff {mem : Finset (Fin N) → Bool} {near : Fin N → Fin N → Bool}
    {maxDim budget : ℕ} :
    run mem near maxDim budget = none ↔ ∃ k, 1 ≤ k ∧ k ≤ maxDim ∧ refuses mem near budget k := by
  unfold run
  split_ifs with hr
  · simp only [true_iff]
    rw [List.any_eq_true] at hr
    obtain ⟨k, hk, hr⟩ := hr
    rw [List.mem_range'_1] at hk
    exact ⟨k, hk.1, by omega, of_decide_eq_true hr⟩
  · simp only [false_iff, not_exists, not_and]
    intro k h1 h2 hk
    exact hr (List.any_eq_true.2 ⟨k, List.mem_range'_1.2 ⟨h1, by omega⟩, decide_eq_true hk⟩)

/-- The refusal depends only on the new configuration (through `mem`, `near`): not on `prev`. -/
theorem run_spec_or_none {mem : Finset (Fin N) → Bool} {near : Fin N → Fin N → Bool}
    (hF : FaceClosed mem) (hL : Local mem near) (maxDim budget : ℕ) :
    run mem near maxDim budget = none ∨
      run mem near maxDim budget = some (fun k => if k ≤ maxDim then spec mem k else ∅) := by
  rcases h : run mem near maxDim budget with _ | A
  · exact Or.inl rfl
  · right; congr 1; funext k; exact run_eq_some hF hL h k

/-! ## The bookkeeping of the delta (`record` in `alpha_complex_delta`) -/

/-- What `alpha_complex_delta` returns for one dimension, given `prev[k]`, the candidates and the
new simplices. -/
structure DeltaRecord (N : ℕ) where
  /-- `arrays[k]`: the new `k`-simplices -/
  new : Finset (Finset (Fin N))
  /-- `deleted[k] = prev \ new` -/
  deleted : Finset (Finset (Fin N))
  /-- `kept[k] = prev ∩ new` -/
  kept : Finset (Finset (Fin N))
  /-- `inserted[k] = new \ prev` -/
  inserted : Finset (Finset (Fin N))
  /-- `deleted_without_qp[k]`: in `prev`, not a candidate -/
  deletedWithoutQP : Finset (Finset (Fin N))
  /-- `deleted_by_qp[k]`: in `prev`, a candidate, rejected -/
  deletedByQP : Finset (Finset (Fin N))
  /-- `kept_tests[k]`: candidates in `prev` -/
  keptTests : Finset (Finset (Fin N))
  /-- `insert_tests[k]`: candidates not in `prev` -/
  insertTests : Finset (Finset (Fin N))

/-- The record of one dimension. -/
def record (prev candK new : Finset (Finset (Fin N))) : DeltaRecord N where
  new := new
  deleted := prev \ new
  kept := prev ∩ new
  inserted := new \ prev
  deletedWithoutQP := prev \ candK
  deletedByQP := (prev ∩ candK) \ new
  keptTests := candK ∩ prev
  insertTests := candK \ prev

/-- One delta step: `prev k` for each dimension, the procedure with its budget. -/
def deltaStep (mem : Finset (Fin N) → Bool) (near : Fin N → Fin N → Bool) (maxDim budget : ℕ)
    (prev : ℕ → Finset (Finset (Fin N))) : Option (ℕ → DeltaRecord N) :=
  (run mem near maxDim budget).map fun A k => record (prev k) (cand mem near k) (A k)

section Bookkeeping

variable (prev candK new : Finset (Finset (Fin N)))

theorem record_deleted_union_kept : (record prev candK new).deleted ∪ (record prev candK new).kept
    = prev := by
  ext σ; simp only [record, Finset.mem_union, Finset.mem_sdiff, Finset.mem_inter]; tauto

theorem record_deleted_disjoint_kept :
    Disjoint (record prev candK new).deleted (record prev candK new).kept := by
  simp only [record]
  exact Finset.disjoint_sdiff_inter prev new

theorem record_kept_union_inserted :
    (record prev candK new).kept ∪ (record prev candK new).inserted = new := by
  simp only [record]
  rw [Finset.inter_comm, Finset.union_comm]; exact Finset.sdiff_union_inter new prev

/-- `new = (prev \ deleted) ∪ inserted`: applying the delta to `prev` gives the new complex. -/
theorem record_apply :
    (prev \ (record prev candK new).deleted) ∪ (record prev candK new).inserted = new := by
  ext σ; simp only [record, Finset.mem_union, Finset.mem_sdiff]; tauto

theorem record_inserted_disjoint_prev : Disjoint (record prev candK new).inserted prev := by
  simp only [record]; exact Finset.sdiff_disjoint

/-- An edge cannot be both inserted and deleted in one step (so a gluing is never a tear). -/
theorem record_inserted_disjoint_deleted :
    Disjoint (record prev candK new).inserted (record prev candK new).deleted := by
  simp only [record]
  rw [Finset.disjoint_left]
  intro σ h1 h2
  exact (Finset.mem_sdiff.1 h1).2 (Finset.mem_sdiff.1 h2).1

/-- The QP tests are exactly the candidates, split by membership in `prev`. -/
theorem record_tests_union : (record prev candK new).keptTests ∪ (record prev candK new).insertTests
    = candK := by
  simp only [record]; rw [Finset.union_comm]; exact Finset.sdiff_union_inter candK prev

theorem record_tests_card :
    (record prev candK new).keptTests.card + (record prev candK new).insertTests.card
      = candK.card := by
  simp only [record]; rw [add_comm]; exact Finset.card_sdiff_add_card_inter candK prev

/-- When `new ⊆ candK` (every accepted simplex was tested), the deletions are exactly the
deletions without QP plus the deletions by QP, and the two are disjoint. -/
theorem record_deleted_split (h : new ⊆ candK) :
    (record prev candK new).deletedWithoutQP ∪ (record prev candK new).deletedByQP
      = (record prev candK new).deleted ∧
    Disjoint (record prev candK new).deletedWithoutQP (record prev candK new).deletedByQP := by
  simp only [record]
  constructor
  · ext σ
    simp only [Finset.mem_union, Finset.mem_sdiff, Finset.mem_inter]
    constructor
    · rintro (⟨hp, hc⟩ | ⟨⟨hp, -⟩, hn⟩)
      · exact ⟨hp, fun hn => hc (h hn)⟩
      · exact ⟨hp, hn⟩
    · rintro ⟨hp, hn⟩
      by_cases hc : σ ∈ candK
      · exact Or.inr ⟨⟨hp, hc⟩, hn⟩
      · exact Or.inl ⟨hp, hc⟩
  · rw [Finset.disjoint_left]
    intro σ h1 h2
    exact (Finset.mem_sdiff.1 h1).2 (Finset.mem_inter.1 (Finset.mem_sdiff.1 h2).1).2

end Bookkeeping

section StepTheorems

variable {mem : Finset (Fin N) → Bool} {near : Fin N → Fin N → Bool}

/-- **The delta step is exact**: whenever it returns, its `new` arrays are the from-scratch
complex, for ANY `prev` (so the chain may continue from the last built step after a refusal). -/
theorem deltaStep_new (hF : FaceClosed mem) (hL : Local mem near) {maxDim budget : ℕ}
    {prev : ℕ → Finset (Finset (Fin N))} {R : ℕ → DeltaRecord N}
    (h : deltaStep mem near maxDim budget prev = some R) :
    ∀ k, (R k).new = if k ≤ maxDim then spec mem k else ∅ := by
  unfold deltaStep at h
  rcases hr : run mem near maxDim budget with _ | A
  · rw [hr] at h; cases h
  · rw [hr] at h
    simp only [Option.map_some, Option.some.injEq] at h
    subst h
    intro k
    exact run_eq_some hF hL hr k

/-- Whether the step refuses, and the new complex, do not depend on `prev`. -/
theorem deltaStep_arrays_indep {maxDim budget : ℕ} (prev prev' : ℕ → Finset (Finset (Fin N))) :
    (deltaStep mem near maxDim budget prev).map (fun R k => (R k).new) =
      (deltaStep mem near maxDim budget prev').map (fun R k => (R k).new) := by
  unfold deltaStep
  rcases run mem near maxDim budget with _ | A <;> simp [record]

/-- **Deletion without QP, dimension `≥ 2`**: a `(k+3)`-set of `prev` is not even a candidate iff
one of its facets was deleted (is not in the new complex). -/
theorem not_cand_iff_facet_deleted (hF : FaceClosed mem) (hL : Local mem near) (k : ℕ)
    {σ : Finset (Fin N)} (hσ : σ.card = k + 3) :
    σ ∉ cand mem near (k + 2) ↔ ∃ w ∈ σ, σ.erase w ∉ spec mem (k + 1) := by
  rw [cand_eq hF hL, level_eq_spec hF hL]
  simp [Finset.mem_powersetCard, hσ]

/-- **Deletion without QP, dimension 1**: an edge `{u, v}` (`u < v`) is not a candidate iff the
pair is not `near` or an endpoint is not an accepted vertex. -/
theorem edge_not_cand_iff {u v : Fin N} (huv : u < v) :
    ({u, v} : Finset (Fin N)) ∉ cand mem near 1 ↔
      ¬ (near u v = true ∧ mem {u} = true ∧ mem {v} = true) := by
  rw [mem_cand1]
  constructor
  · intro h ⟨h1, h2, h3⟩; exact h ⟨u, v, huv, h1, h2, h3, rfl⟩
  · rintro h ⟨u', v', h0, h1, h2, h3, he⟩
    -- {u, v} = {u', v'} with u < v and u' < v' forces u = u', v = v'
    have hu : u' = u ∧ v' = v := by
      have hu' : u' ∈ ({u, v} : Finset (Fin N)) := by rw [he]; simp
      have hv' : v' ∈ ({u, v} : Finset (Fin N)) := by rw [he]; simp
      have hu2 : u ∈ ({u', v'} : Finset (Fin N)) := by rw [← he]; simp
      simp only [Finset.mem_insert, Finset.mem_singleton] at hu' hv' hu2
      omega
    obtain ⟨rfl, rfl⟩ := hu
    exact h ⟨h1, h2, h3⟩

end StepTheorems

end DualAlpha.Spec
