import DualAlpha.Proofs.Levels

/-!
# The compiled delta step is `DualAlpha.Spec.record` of the specification (`deltaStep_spec`)

* `isinS_eq` — the tail-recursive merge-walk answers every membership query (the executable twin
  of `DualAlpha.Spec.isinSorted_eq`): one linear pass, no lexsort, no hashing.
* `wellFormed_sound` — the linear check of `prev` gives the merge-walk's precondition.
* `record_spec` — on represented lists, every field of the compiled `record` (rows and counts)
  is the corresponding field of `DualAlpha.Spec.record` on the Finsets.
* `deltaStep_spec` — **the compiled `deltaStep` returns, in every dimension `k ≤ maxDim`, exactly
  the alpha complex and exactly the record of `DualAlpha.Spec.deltaStep`'s specification** (unbounded:
  no budget), for any well-formed `prev`.
-/

namespace DualAlpha

open DualAlpha.Spec Classical

variable {C : Cfg}

/-! ## The merge-walk -/

theorem isinGo_eq : ∀ (as bs : List (List ℕ)) (acc : List Bool), as.Pairwise (· < ·) →
    bs.Pairwise (· < ·) → isinGo as bs acc = acc.reverse ++ as.map (fun a => decide (a ∈ bs))
  | [], bs, acc, _, _ => by simp [isinGo]
  | a :: as, [], acc, ha, _ => by
    rw [isinGo, isinGo_eq as [] (false :: acc) (List.pairwise_cons.1 ha).2 List.Pairwise.nil]
    simp
  | a :: as, b :: bs, acc, ha, hb => by
    have ha' := List.pairwise_cons.1 ha
    have hb' := List.pairwise_cons.1 hb
    rw [isinGo]
    split_ifs with h1 h2
    · rw [isinGo_eq as (b :: bs) (false :: acc) ha'.2 hb]
      have hn : a ∉ b :: bs := by
        intro hm
        rcases List.mem_cons.1 hm with h | h
        · exact absurd (h ▸ h1) (lt_irrefl _)
        · exact absurd (lt_trans h1 (hb'.1 a h)) (lt_irrefl _)
      have hd : decide (a ∈ b :: bs) = false := decide_eq_false hn
      rw [List.map_cons, hd]
      simp
    · subst h2
      rw [isinGo_eq as (a :: bs) (true :: acc) ha'.2 hb]
      simp
    · have hba : b < a := lt_of_le_of_ne (not_lt.1 h1) (Ne.symm h2)
      rw [isinGo_eq (a :: as) bs acc ha hb'.2]
      congr 1
      refine List.map_congr_left (fun x hx => ?_)
      have hxa : a ≤ x := by
        rcases List.mem_cons.1 hx with rfl | hx
        · exact le_rfl
        · exact le_of_lt (ha'.1 x hx)
      have : x ≠ b := ne_of_gt (lt_of_lt_of_le hba hxa)
      simp [this]
  termination_by as bs => as.length + bs.length

theorem isinS_eq {as bs : List (List ℕ)} (ha : as.Pairwise (· < ·)) (hb : bs.Pairwise (· < ·)) :
    isinS as bs = as.map (fun a => decide (a ∈ bs)) := by
  rw [isinS, isinGo_eq as bs [] ha hb]; simp

theorem keepIf_eq (l m : List (List ℕ)) (b : Bool) :
    keepIf l (l.map (fun a => decide (a ∈ m))) b = l.filter (fun a => decide (a ∈ m) == b) := by
  induction l with
  | nil => rfl
  | cons s l ih =>
    simp only [keepIf] at ih ⊢
    simp only [List.map_cons, List.zip_cons_cons, List.filterMap_cons, List.filter_cons, ih]
    by_cases h : (decide (s ∈ m) == b) = true <;> simp [h]

/-! ## Well-formed `prev` -/

theorem pairwise_of_zip_tail {R : α → α → Prop} (htr : ∀ a b c, R a b → R b c → R a c) :
    ∀ l : List α, (∀ p ∈ l.zip l.tail, R p.1 p.2) → l.Pairwise R
  | [], _ => List.Pairwise.nil
  | [_], _ => List.pairwise_singleton _ _
  | a :: b :: l, h => by
    have hab : R a b := h (a, b) (by simp)
    have ht : (b :: l).Pairwise R := pairwise_of_zip_tail htr (b :: l) (fun p hp => h p (by
      simp only [List.tail_cons, List.zip_cons_cons, List.mem_cons] at hp ⊢; exact Or.inr hp))
    refine List.Pairwise.cons (fun x hx => ?_) ht
    rcases List.mem_cons.1 hx with rfl | hx
    · exact hab
    · exact htr _ _ _ hab ((List.pairwise_cons.1 ht).1 x hx)

theorem wellFormed_sound {k : ℕ} {rows : List (List ℕ)} (h : wellFormed C.N k rows = true) :
    rows.Pairwise (· < ·) ∧ ∀ s ∈ rows, Good C k s := by
  simp only [wellFormed, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    beq_iff_eq] at h
  obtain ⟨hrows, hsorted⟩ := h
  refine ⟨pairwise_of_zip_tail (R := fun x y : List ℕ => x < y)
    (fun _ _ _ h1 h2 => lt_trans h1 h2) rows hsorted, fun s hs => ?_⟩
  obtain ⟨⟨hl, hN⟩, hs'⟩ := hrows s hs
  exact ⟨pairwise_of_zip_tail (R := fun x y : ℕ => x < y) (fun _ _ _ h1 h2 => Nat.lt_trans h1 h2)
    s hs', hl, hN⟩

/-! ## The record on represented lists -/

/-- The family of Finsets a list of rows stands for. -/
def img (C : Cfg) (l : List (List ℕ)) : Finset (Finset (Fin C.N)) := (l.map C.toFS).toFinset

/-- Sorted rows of good simplices: the precondition of every set operation below. -/
def RepL (C : Cfg) (k : ℕ) (l : List (List ℕ)) : Prop :=
  l.Pairwise (· < ·) ∧ ∀ s ∈ l, Good C k s

theorem Rep.repL {k : ℕ} {l : List (List ℕ)} {S : Finset (Finset (Fin C.N))} (h : Rep C k l S) :
    RepL C k l := ⟨h.sorted, h.good⟩

theorem RepL.mem_iff {k : ℕ} {l : List (List ℕ)} (hl : RepL C k l) {s : List ℕ}
    (hs : Good C k s) : s ∈ l ↔ C.toFS s ∈ img C l := by
  simp only [img, List.mem_toFinset, List.mem_map]
  constructor
  · intro h; exact ⟨s, h, rfl⟩
  · rintro ⟨t, ht, he⟩
    rw [← (hl.2 t ht).inj hs he]; exact ht

theorem RepL.filter {k : ℕ} {l : List (List ℕ)} (hl : RepL C k l) (q : List ℕ → Bool) :
    RepL C k (l.filter q) :=
  ⟨hl.1.sublist List.filter_sublist, fun s hs => hl.2 s (List.mem_filter.1 hs).1⟩

theorem RepL.card {k : ℕ} {l : List (List ℕ)} (hl : RepL C k l) :
    (img C l).card = l.length := by
  rw [img, List.toFinset_card_of_nodup, List.length_map]
  exact List.Nodup.map_on (fun x hx y hy hxy => (hl.2 x hx).inj (hl.2 y hy) hxy)
    (hl.1.imp fun h => ne_of_lt h)

/-- The image of a filter by a predicate that factors through `toFS`. -/
theorem img_filter_comp (l : List (List ℕ)) (q : Finset (Fin C.N) → Bool) :
    img C (l.filter (fun a => q (C.toFS a))) = (img C l).filter (fun σ => q σ = true) := by
  rw [img, img, ← List.toFinset_filter]
  congr 1
  rw [List.filter_map]
  rfl

/-- The image of a filter by membership in another represented list. -/
theorem img_filter_mem {k : ℕ} {l m : List (List ℕ)} (hl : RepL C k l) (hm : RepL C k m)
    (b : Bool) : img C (l.filter (fun a => decide (a ∈ m) == b)) =
      (img C l).filter (fun σ => (decide (σ ∈ img C m) == b) = true) := by
  have e : l.filter (fun a => decide (a ∈ m) == b) =
      l.filter (fun a => (fun σ => decide (σ ∈ img C m) == b) (C.toFS a)) := by
    refine List.filter_congr fun s hs => ?_
    simp only
    rw [decide_eq_decide.2 (hm.mem_iff (hl.2 s hs))]
  rw [e]
  exact img_filter_comp l (fun σ => decide (σ ∈ img C m) == b)

theorem length_filter_map_decide (l m : List (List ℕ)) (b : Bool) :
    ((l.map fun a => decide (a ∈ m)).filter (· == b)).length =
      (l.filter fun a => decide (a ∈ m) == b).length := by
  rw [List.filter_map, List.length_map]; rfl

/-- **Every field of the compiled `record`** (merge-walk) is the corresponding field of
`DualAlpha.Spec.record` on the represented Finsets. -/
theorem record_spec {k : ℕ} {p c a : List (List ℕ)} (hp : RepL C k p) (hc : RepL C k c)
    (ha : RepL C k a) :
    img C (record p c a).deleted = (DualAlpha.Spec.record (img C p) (img C c) (img C a)).deleted ∧
    img C (record p c a).kept = (DualAlpha.Spec.record (img C p) (img C c) (img C a)).kept ∧
    img C (record p c a).inserted = (DualAlpha.Spec.record (img C p) (img C c) (img C a)).inserted ∧
    (record p c a).deletedWithoutQP =
      (DualAlpha.Spec.record (img C p) (img C c) (img C a)).deletedWithoutQP.card ∧
    (record p c a).deletedByQP =
      (DualAlpha.Spec.record (img C p) (img C c) (img C a)).deletedByQP.card ∧
    (record p c a).keptTests =
      (DualAlpha.Spec.record (img C p) (img C c) (img C a)).keptTests.card ∧
    (record p c a).insertTests =
      (DualAlpha.Spec.record (img C p) (img C c) (img C a)).insertTests.card := by
  have e1 : isinS p a = p.map fun x => decide (x ∈ a) := isinS_eq hp.1 ha.1
  have e2 : isinS p c = p.map fun x => decide (x ∈ c) := isinS_eq hp.1 hc.1
  have e3 : isinS c p = c.map fun x => decide (x ∈ p) := isinS_eq hc.1 hp.1
  have e4 : isinS a p = a.map fun x => decide (x ∈ p) := isinS_eq ha.1 hp.1
  simp only [record, e1, e2, e3, e4, keepIf_eq, DualAlpha.Spec.record]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [img_filter_mem hp ha]; ext σ; simp [Finset.mem_sdiff]
  · rw [img_filter_mem hp ha]; ext σ; simp [Finset.mem_inter]
  · rw [img_filter_mem ha hp]; ext σ; simp [Finset.mem_sdiff]
  · rw [length_filter_map_decide, ← (hp.filter _).card, img_filter_mem hp hc]
    congr 1
    all_goals (ext σ; simp [Finset.mem_sdiff])
  · rw [List.zip_map', List.filter_map, List.length_map]
    have : ((img C p ∩ img C c) \ img C a) =
        img C (p.filter fun x => decide (x ∈ c) && !decide (x ∈ a)) := by
      ext σ
      simp only [Finset.mem_sdiff, Finset.mem_inter, img, List.mem_toFinset, List.mem_map,
        List.mem_filter, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq,
        decide_eq_false_iff_not]
      constructor
      · rintro ⟨⟨⟨s, hs, rfl⟩, hcσ⟩, haσ⟩
        have h1 := (hc.mem_iff (hp.2 s hs)).2 (by simpa [img] using hcσ)
        have h2 : s ∉ a := fun h => haσ (by simpa [img] using (ha.mem_iff (hp.2 s hs)).1 h)
        exact ⟨s, ⟨hs, h1, h2⟩, rfl⟩
      · rintro ⟨s, ⟨hs, h1, h2⟩, rfl⟩
        refine ⟨⟨⟨s, hs, rfl⟩, by simpa [img] using (hc.mem_iff (hp.2 s hs)).1 h1⟩, ?_⟩
        intro ⟨t, ht, he⟩
        exact h2 (by rw [← (ha.2 t ht).inj (hp.2 s hs) he]; exact ht)
    rw [this, (hp.filter _).card]
    rfl
  · rw [length_filter_map_decide, ← (hc.filter _).card, img_filter_mem hc hp]
    congr 1
    all_goals (ext σ; simp [Finset.mem_inter])
  · rw [length_filter_map_decide, ← (hc.filter _).card, img_filter_mem hc hp]
    congr 1
    all_goals (ext σ; simp [Finset.mem_sdiff])

/-! ## The delta step -/

theorem deltaStep_ok {maxDim : ℕ} {prev : Array (List (List ℕ))} {L : Levels} {recs : List Rec}
    (h : deltaStep C maxDim prev = .ok (L, recs)) :
    build C maxDim = some L ∧ (∀ k ≤ maxDim, wellFormed C.N k (prev.getD k []) = true) ∧
      recs = (List.range (maxDim + 1)).map fun k =>
        record (prev.getD k []) (L.cand.getD k []) (L.acc.getD k []) := by
  simp only [deltaStep, deltaStepOf] at h
  split_ifs at h with hw
  · split at h
    · cases h
    · next L' hb =>
      simp only [Except.ok.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      refine ⟨hb, fun k hk => ?_, rfl⟩
      rw [List.all_eq_true] at hw
      exact hw k (List.mem_range.2 (by omega))

/-- **The compiled delta step meets its specification.** Whenever `deltaStep` returns, for
every `k ≤ maxDim`: the new level is exactly the `k`-simplices of `Alpha(p, r)`, and the record
(deleted / kept / inserted rows, deletions without and by QP, kept / insert tests) is exactly
`DualAlpha.Spec.record` of `prev`, the specification's candidates `DualAlpha.Spec.cand`, and the new level —
i.e. what `DualAlpha.Spec.deltaStep` returns when it returns, without a budget. -/
theorem deltaStep_spec (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {maxDim : ℕ}
    {prev : Array (List (List ℕ))} {L : Levels} {recs : List Rec}
    (h : deltaStep C maxDim prev = .ok (L, recs)) {k : ℕ} (hk : k ≤ maxDim) :
    (∀ σ, σ ∈ img C (L.acc.getD k []) ↔ σ.card = k + 1 ∧ alphaMem C.pt C.rad σ) ∧
    recs[k]? = some (record (prev.getD k []) (L.cand.getD k []) (L.acc.getD k [])) ∧
    let R := DualAlpha.Spec.record (img C (prev.getD k [])) (DualAlpha.Spec.cand (memT C) (nearB C) k)
      (DualAlpha.Spec.level (memT C) (nearB C) k)
    let r := record (prev.getD k []) (L.cand.getD k []) (L.acc.getD k [])
    img C r.deleted = R.deleted ∧ img C r.kept = R.kept ∧ img C r.inserted = R.inserted ∧
    r.deletedWithoutQP = R.deletedWithoutQP.card ∧ r.deletedByQP = R.deletedByQP.card ∧
    r.keptTests = R.keptTests.card ∧ r.insertTests = R.insertTests.card := by
  obtain ⟨hb, hw, rfl⟩ := deltaStep_ok h
  obtain ⟨hA, hC⟩ := build_rep hd hn hb k hk
  have hp := wellFormed_sound (C := C) (hw k hk)
  refine ⟨fun σ => build_exact hd hn hb hk σ, ?_, ?_⟩
  · simp [List.getElem?_map, List.getElem?_range (show k < maxDim + 1 by omega)]
  · have hs := record_spec (C := C) ⟨hp.1, hp.2⟩ hC.repL hA.repL
    rw [show img C (L.cand.getD k []) = DualAlpha.Spec.cand (memT C) (nearB C) k from hC.toFinset,
      show img C (L.acc.getD k []) = DualAlpha.Spec.level (memT C) (nearB C) k from hA.toFinset] at hs
    exact hs

end DualAlpha
