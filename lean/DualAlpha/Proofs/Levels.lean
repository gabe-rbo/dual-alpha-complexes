import DualAlpha.Proofs.Fast

/-!
# The compiled levels are the alpha complex (`build_exact`)

The executable `DualAlpha.build` works on strictly increasing vertex lists and lexicographically
sorted lists of them; `DualAlpha.Spec.level` works on `Finset (Fin N)`. `Rep C k l S` says that the list
`l` **represents** the Finset family `S`: `l` is strictly lexicographic, its members are strictly
increasing lists of `k + 1` vertex ids `< N`, and `toFS` maps `l` onto `S`. Since `toFS` is
injective on such lists (`toFS_inj`), `l` has no duplicates and `l.length = S.card`.

Proof chain (with `memT σ = decide (alphaMem p r σ)`, the true oracle, and `nearB` the exact
`2r` test of the code):
* `level0_rep`, `edgeCands_rep` — vertices and the edge candidates represent `DualAlpha.Spec.level 0`
  and `DualAlpha.Spec.cand … 1`;
* `Rep.filterDec` — a parallel filter by a sound decider represents the oracle filter;
* `up_rep` — the hash-set lazy cofaces represent `DualAlpha.Spec.lazyCofaces` (= `DualAlpha.Spec.cand (k+2)`),
  in lexicographic order **by construction**;
* `chain_rep`, `build_rep` — every level and candidate list the program returns;
* `build_exact` — with `DualAlpha.Spec.delta_alpha_exact`: **level `k` of the compiled program is
  exactly the set of `k`-simplices of `Alpha(p, r)`**.
-/

namespace DualAlpha

open DualAlpha.Spec Classical

variable {C : Cfg}

/-! ## Simplices as strictly increasing lists -/

/-- A `k`-simplex as the code stores it. -/
def Good (C : Cfg) (k : ℕ) (s : List ℕ) : Prop :=
  s.Pairwise (· < ·) ∧ s.length = k + 1 ∧ ∀ v ∈ s, v < C.N

theorem toFS_inj {s t : List ℕ} (hs : s.Pairwise (· < ·)) (ht : t.Pairwise (· < ·))
    (hsN : ∀ v ∈ s, v < C.N) (htN : ∀ v ∈ t, v < C.N) (h : C.toFS s = C.toFS t) : s = t := by
  have hmem : ∀ v, v ∈ s ↔ v ∈ t := by
    intro v
    constructor
    · intro hv
      have h1 : (⟨v, hsN v hv⟩ : Fin C.N) ∈ C.toFS s := Cfg.mem_toFS.2 hv
      rw [h] at h1; exact Cfg.mem_toFS.1 h1
    · intro hv
      have h1 : (⟨v, htN v hv⟩ : Fin C.N) ∈ C.toFS t := Cfg.mem_toFS.2 hv
      rw [← h] at h1; exact Cfg.mem_toFS.1 h1
  have hp : s.Perm t :=
    (List.perm_ext_iff_of_nodup (hs.imp Nat.ne_of_lt) (ht.imp Nat.ne_of_lt)).2 hmem
  exact hp.eq_of_pairwise (fun a b _ _ h1 h2 => absurd (Nat.lt_trans h1 h2) (Nat.lt_irrefl a))
    hs ht

theorem Good.inj {k k' : ℕ} {s t : List ℕ} (hs : Good C k s) (ht : Good C k' t)
    (h : C.toFS s = C.toFS t) : s = t :=
  toFS_inj hs.1 ht.1 hs.2.2 ht.2.2 h

theorem toFS_map_val {s : List ℕ} (hsN : ∀ v ∈ s, v < C.N) :
    (C.toFS s).map Fin.valEmbedding = s.toFinset := by
  ext j
  simp only [Finset.mem_map, Cfg.mem_toFS, Fin.valEmbedding_apply, List.mem_toFinset]
  constructor
  · rintro ⟨i, hi, rfl⟩; exact hi
  · intro hj; exact ⟨⟨j, hsN j hj⟩, hj, rfl⟩

theorem card_toFS {s : List ℕ} (hs : s.Nodup) (hsN : ∀ v ∈ s, v < C.N) :
    (C.toFS s).card = s.length := by
  rw [← Finset.card_map Fin.valEmbedding, toFS_map_val hsN, List.toFinset_card_of_nodup hs]

theorem Good.card {k : ℕ} {s : List ℕ} (hs : Good C k s) : (C.toFS s).card = k + 1 := by
  rw [card_toFS (hs.1.imp Nat.ne_of_lt) hs.2.2, hs.2.1]

theorem toFS_append_single (τ : List ℕ) {v : ℕ} (hv : v < C.N) :
    C.toFS (τ ++ [v]) = insert ⟨v, hv⟩ (C.toFS τ) := by
  ext i
  simp only [Cfg.mem_toFS, List.mem_append, List.mem_singleton, Finset.mem_insert, Fin.ext_iff]
  tauto

theorem toFS_erase {s : List ℕ} (hs : s.Nodup) {u : ℕ} (hu : u < C.N) :
    C.toFS (s.erase u) = (C.toFS s).erase ⟨u, hu⟩ := by
  ext i
  simp only [Cfg.mem_toFS, Finset.mem_erase, List.Nodup.mem_erase_iff hs, ne_eq, Fin.ext_iff]

theorem toFS_pair {u v : ℕ} (hu : u < C.N) (hv : v < C.N) :
    C.toFS [u, v] = {⟨u, hu⟩, ⟨v, hv⟩} := by
  ext i
  simp only [Cfg.mem_toFS, List.mem_cons, List.not_mem_nil, or_false, Finset.mem_insert,
    Finset.mem_singleton, Fin.ext_iff]

theorem le_last_of_pairwise {τ : List ℕ} (hτ : τ.Pairwise (· < ·)) (hne : τ ≠ []) :
    τ.getLast?.getD 0 ∈ τ ∧ ∀ u ∈ τ, u ≤ τ.getLast?.getD 0 := by
  obtain ⟨init, w, h⟩ : ∃ init w, τ = init ++ [w] := by
    rcases List.eq_nil_or_concat τ with h | ⟨L, b, h⟩
    · exact absurd h hne
    · exact ⟨L, b, by simpa using h⟩
  subst h
  have hl : (init ++ [w]).getLast?.getD 0 = w := by simp
  rw [hl]
  refine ⟨by simp, fun u hu => ?_⟩
  rcases List.mem_append.1 hu with hu | hu
  · exact Nat.le_of_lt (List.pairwise_append.1 hτ |>.2.2 u hu w (List.mem_singleton_self w))
  · rw [List.mem_singleton.1 hu]

/-! ## Representation -/

/-- `l` represents the family `S` of `k`-simplices. -/
structure Rep (C : Cfg) (k : ℕ) (l : List (List ℕ)) (S : Finset (Finset (Fin C.N))) : Prop where
  sorted : l.Pairwise (· < ·)
  good : ∀ s ∈ l, Good C k s
  sound : ∀ s ∈ l, C.toFS s ∈ S
  complete : ∀ σ ∈ S, ∃ s ∈ l, C.toFS s = σ

theorem Rep.toFinset {k : ℕ} {l : List (List ℕ)} {S : Finset (Finset (Fin C.N))}
    (h : Rep C k l S) : (l.map C.toFS).toFinset = S := by
  ext σ
  simp only [List.mem_toFinset, List.mem_map]
  constructor
  · rintro ⟨s, hs, rfl⟩; exact h.sound s hs
  · intro hσ; exact h.complete σ hσ

theorem Rep.nodup_map {k : ℕ} {l : List (List ℕ)} {S : Finset (Finset (Fin C.N))}
    (h : Rep C k l S) : (l.map C.toFS).Nodup := by
  refine List.Nodup.map_on (fun x hx y hy hxy => (h.good x hx).inj (h.good y hy) hxy) ?_
  exact h.sorted.imp (fun hab => ne_of_lt hab)

theorem Rep.length {k : ℕ} {l : List (List ℕ)} {S : Finset (Finset (Fin C.N))}
    (h : Rep C k l S) : l.length = S.card := by
  rw [← h.toFinset, List.toFinset_card_of_nodup h.nodup_map, List.length_map]

/-! ## The oracle and the candidate graph of the specification -/

/-- The true membership oracle (classical): alpha membership. -/
noncomputable def memT (C : Cfg) : Finset (Fin C.N) → Bool :=
  fun σ => decide (alphaMem C.pt C.rad σ)

/-- The candidate graph: the code's exact `2r` test. -/
def nearB (C : Cfg) : Fin C.N → Fin C.N → Bool := fun u v => C.near u v

theorem oracleCorrect (C : Cfg) : OracleCorrect (memT C) C.pt C.rad := by
  intro σ _; simp [memT]

theorem near_iff (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) (u v : Fin C.N) :
    C.near u v = true ↔ dist (C.pt u) (C.pt v) ≤ 2 * C.rad := by
  have hrd : (0 : ℝ) < C.r2d := by exact_mod_cast hd
  have hsq : dist (C.pt u) (C.pt v) ^ 2 = (C.sq u v : ℝ) := by
    rw [dist_comm, dist_eq_norm, C.norm_pt_sub_sq]
  rw [← sq_le_sq₀ dist_nonneg (by linarith [C.rad_nonneg]), hsq, mul_pow, C.rad_sq hd hn]
  simp only [Cfg.near, decide_eq_true_eq]
  rw [show (2 : ℝ) ^ 2 * ((C.r2n : ℝ) / C.r2d) = 4 * C.r2n / C.r2d by ring, le_div_iff₀ hrd]
  constructor
  · intro h
    have h' : ((C.r2d * C.sq u v : ℤ) : ℝ) ≤ ((4 * C.r2n : ℤ) : ℝ) := by exact_mod_cast h
    push_cast at h'
    linarith
  · intro h
    have h' : ((C.r2d * C.sq u v : ℤ) : ℝ) ≤ ((4 * C.r2n : ℤ) : ℝ) := by push_cast; linarith
    exact_mod_cast h'

theorem nearCovers (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) : NearCovers (nearB C) C.pt C.rad :=
  fun u v _ h => (near_iff hd hn u v).2 h

theorem faceClosedT (C : Cfg) : FaceClosed (memT C) := faceClosed_of_oracle (oracleCorrect C)

theorem localT (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) : Local (memT C) (nearB C) :=
  local_of_oracle (oracleCorrect C) (nearCovers hd hn)

/-! ## Parallel map and the decided filter -/

theorem chunks_flatten {α : Type*} (n : ℕ) : ∀ l : List α, (chunks n l).flatten = l := by
  intro l
  induction h : l.length using Nat.strong_induction_on generalizing l with
  | _ len ih =>
    rw [chunks]
    split_ifs with h1 h2
    · rw [List.flatten_cons, ih _ (by rw [← h, List.length_drop]; have := List.length_pos_iff.2 h1.2; omega)
        _ rfl, List.take_append_drop]
    · simp [h2]
    · simp

theorem parMap_eq {α β : Type*} (f : α → β) (l : List α) (n : ℕ) : parMap f l n = l.map f := by
  simp only [parMap, List.flatMap_map]
  have : (fun c : List α => (Task.spawn (fun _ => c.map f)).get) = List.map f := by
    funext c; rfl
  rw [this]
  conv_rhs => rw [← chunks_flatten n l]
  rw [List.map_flatten]
  rfl

theorem filterMap_zip {d : List ℕ → Option Bool} :
    ∀ l : List (List ℕ), (l.zip (l.map d)).filterMap
        (fun p => if p.2 == some true then some p.1 else none) =
      l.filter (fun s => d s == some true)
  | [] => rfl
  | s :: l => by
    have ih := filterMap_zip (d := d) l
    simp only [List.map_cons, List.zip_cons_cons, List.filterMap_cons, List.filter_cons, ih]
    by_cases h : d s = some true <;> simp [h]

theorem filterDec_eq {d : List ℕ → Option Bool} {l L : List (List ℕ)}
    (h : filterDec d l = some L) :
    L = l.filter (fun s => d s == some true) ∧ ∀ s ∈ l, (d s).isSome := by
  simp only [filterDec, parMap_eq] at h
  split_ifs at h with hall
  · simp only [Option.some.injEq] at h
    refine ⟨by rw [← h]; exact filterMap_zip (d := d) l, fun s hs => ?_⟩
    rw [List.all_eq_true] at hall
    exact hall _ (List.mem_map_of_mem hs)

theorem Rep.filterDec {k : ℕ} {l L : List (List ℕ)} {S : Finset (Finset (Fin C.N))}
    {d : List ℕ → Option Bool} (hR : Rep C k l S)
    (hd : ∀ s ∈ l, ∀ b, d s = some b → (b = true ↔ alphaMem C.pt C.rad (C.toFS s)))
    (h : filterDec d l = some L) : Rep C k L (S.filter (fun σ => memT C σ = true)) := by
  obtain ⟨rfl, hsome⟩ := filterDec_eq h
  have acc : ∀ s ∈ l, (d s == some true) = true ↔ alphaMem C.pt C.rad (C.toFS s) := by
    intro s hs
    obtain ⟨b, hb⟩ := Option.isSome_iff_exists.1 (hsome s hs)
    rw [hb, ← hd s hs b hb]
    cases b <;> simp
  refine ⟨hR.sorted.sublist List.filter_sublist, fun s hs => hR.good s (List.mem_filter.1 hs).1,
    fun s hs => ?_, fun σ hσ => ?_⟩
  · obtain ⟨hs, hb⟩ := List.mem_filter.1 hs
    exact Finset.mem_filter.2 ⟨hR.sound s hs, by simpa [memT] using (acc s hs).1 hb⟩
  · obtain ⟨hσS, hm⟩ := Finset.mem_filter.1 hσ
    obtain ⟨s, hs, rfl⟩ := hR.complete σ hσS
    exact ⟨s, List.mem_filter.2 ⟨hs, (acc s hs).2 (by simpa [memT] using hm)⟩, rfl⟩

/-! ## Vertices and edges -/

theorem level0_rep (C : Cfg) :
    Rep C 0 (DualAlpha.level0 C) (DualAlpha.Spec.level (memT C) (nearB C) 0) := by
  have hT : ∀ v : Fin C.N, memT C {v} = true := fun v => by
    simp [memT, alphaMem_singleton C v]
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [DualAlpha.level0, List.pairwise_map]
    exact List.pairwise_lt_range.imp fun h => List.cons_lt_cons_iff.2 (Or.inl h)
  · intro s hs
    obtain ⟨v, hv, rfl⟩ := List.mem_map.1 hs
    exact ⟨List.pairwise_singleton _ _, rfl, by simpa using List.mem_range.1 hv⟩
  · intro s hs
    obtain ⟨v, hv, rfl⟩ := List.mem_map.1 hs
    have hvN := List.mem_range.1 hv
    rw [show C.toFS [v] = {⟨v, hvN⟩} from toFS_singleton C ⟨v, hvN⟩]
    simp [DualAlpha.Spec.level, DualAlpha.Spec.level0, hT]
  · intro σ hσ
    simp only [DualAlpha.Spec.level, DualAlpha.Spec.level0, Finset.mem_filter, Finset.mem_image,
      Finset.mem_univ, true_and] at hσ
    obtain ⟨⟨v, rfl⟩, -⟩ := hσ
    exact ⟨[v.val], List.mem_map.2 ⟨v.val, List.mem_range.2 v.isLt, rfl⟩, toFS_singleton C v⟩

theorem ballArr_getD (C : Cfg) {u : ℕ} (hu : u < C.N) :
    (ballArr C (mkTrunc C)).getD u [] = C.ball u := by
  simp [ballArr, parMap_eq, Array.getD, hu, ballF_eq]

theorem mem_ball {x v : ℕ} : v ∈ C.ball x ↔ v < C.N ∧ v ≠ x ∧ C.near x v = true := by
  simp [Cfg.ball, List.mem_filter, List.mem_range]

theorem mem_edgeCands {s : List ℕ} :
    s ∈ edgeCands C (ballArr C (mkTrunc C)) ↔
      ∃ u v, u < v ∧ v < C.N ∧ C.near u v = true ∧ s = [u, v] := by
  simp only [edgeCands, List.mem_flatMap, List.mem_range, List.mem_map, List.mem_filter,
    decide_eq_true_eq]
  constructor
  · rintro ⟨u, hu, v, ⟨hv, huv⟩, rfl⟩
    rw [ballArr_getD C hu, mem_ball] at hv
    exact ⟨u, v, huv, hv.1, hv.2.2, rfl⟩
  · rintro ⟨u, v, huv, hv, hn, rfl⟩
    refine ⟨u, by omega, v, ⟨?_, huv⟩, rfl⟩
    rw [ballArr_getD C (by omega), mem_ball]
    exact ⟨hv, by omega, hn⟩

theorem edgeCands_rep (C : Cfg) :
    Rep C 1 (edgeCands C (ballArr C (mkTrunc C))) (DualAlpha.Spec.cand (memT C) (nearB C) 1) := by
  have hT : ∀ v : Fin C.N, memT C {v} = true := fun v => by
    simp [memT, alphaMem_singleton C v]
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [edgeCands]
    rw [List.pairwise_flatMap]
    refine ⟨fun u hu => ?_, ?_⟩
    · rw [List.pairwise_map, ballArr_getD C (List.mem_range.1 hu)]
      refine ((List.pairwise_lt_range.filter _).filter _).imp ?_
      intro a b hab
      exact List.cons_lt_cons_iff.2 (Or.inr ⟨rfl, List.cons_lt_cons_iff.2 (Or.inl hab)⟩)
    · refine List.Pairwise.imp ?_ List.pairwise_lt_range
      intro a b hab x hx y hy
      obtain ⟨v, -, rfl⟩ := List.mem_map.1 hx
      obtain ⟨w, -, rfl⟩ := List.mem_map.1 hy
      exact List.cons_lt_cons_iff.2 (Or.inl hab)
  · intro s hs
    obtain ⟨u, v, huv, hv, -, rfl⟩ := mem_edgeCands.1 hs
    refine ⟨List.pairwise_pair.2 huv, rfl, fun w hw => ?_⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hw
    omega
  · intro s hs
    obtain ⟨u, v, huv, hv, hn, rfl⟩ := mem_edgeCands.1 hs
    rw [toFS_pair (by omega) hv]
    exact mem_cand1.2 ⟨⟨u, by omega⟩, ⟨v, hv⟩, huv, hn, hT _, hT _, rfl⟩
  · intro σ hσ
    obtain ⟨u, v, huv, hn, -, -, rfl⟩ := mem_cand1.1 hσ
    exact ⟨[u.val, v.val], mem_edgeCands.2 ⟨u, v, huv, v.isLt, hn, rfl⟩, toFS_pair _ _⟩

/-! ## The constraint sets cover the alpha neighbours -/

theorem ball_covers (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) (x : Fin C.N) :
    CoversAlpha C x (C.ball x.val) := by
  intro j hj
  by_cases hjx : j = x
  · exact Or.inl hjx
  · right
    have := alphaMem_local hj (Finset.mem_insert_self _ _)
      (Finset.mem_insert_of_mem (Finset.mem_singleton_self _))
    refine mem_ball.2 ⟨j.isLt, fun h => hjx (Fin.ext h), (near_iff hd hn x j).2 this⟩

/-! ## Sorted-list intersections -/

theorem interGo_eq : ∀ (as bs acc : List ℕ), as.Pairwise (· < ·) → bs.Pairwise (· < ·) →
    interGo as bs acc = acc.reverse ++ as.filter (fun a => decide (a ∈ bs))
  | [], bs, acc, _, _ => by simp [interGo]
  | a :: as, [], acc, _, _ => by simp [interGo]
  | a :: as, b :: bs, acc, ha, hb => by
    have ha' := List.pairwise_cons.1 ha
    have hb' := List.pairwise_cons.1 hb
    rw [interGo]
    split_ifs with h1 h2
    · rw [interGo_eq as (b :: bs) acc ha'.2 hb]
      have hn : a ∉ b :: bs := by
        intro hm
        rcases List.mem_cons.1 hm with h | h
        · exact absurd (h ▸ h1) (lt_irrefl _)
        · exact absurd (lt_trans h1 (hb'.1 a h)) (lt_irrefl _)
      rw [List.filter_cons_of_neg (by simpa using hn)]
    · subst h2
      rw [interGo_eq as bs (a :: acc) ha'.2 hb'.2]
      have : as.filter (fun x => decide (x ∈ a :: bs)) = as.filter (fun x => decide (x ∈ bs)) := by
        refine List.filter_congr fun x hx => ?_
        have : x ≠ a := ne_of_gt (ha'.1 x hx)
        simp [this]
      rw [List.filter_cons_of_pos (by simp), this]
      simp
    · have hba : b < a := lt_of_le_of_ne (not_lt.1 h1) (Ne.symm h2)
      rw [interGo_eq (a :: as) bs acc ha hb'.2]
      congr 1
      refine List.filter_congr fun x hx => ?_
      have hxa : a ≤ x := by
        rcases List.mem_cons.1 hx with rfl | hx
        · exact le_rfl
        · exact le_of_lt (ha'.1 x hx)
      have : x ≠ b := ne_of_gt (lt_of_lt_of_le hba hxa)
      simp [this]
  termination_by as bs => as.length + bs.length

theorem interS_eq {as bs : List ℕ} (ha : as.Pairwise (· < ·)) (hb : bs.Pairwise (· < ·)) :
    interS as bs = as.filter (fun a => decide (a ∈ bs)) := by
  rw [interS, interGo_eq as bs [] ha hb]; simp

/-- A fold of intersections with sorted lists: sorted, and it contains every common element. -/
theorem foldl_interS (L : ℕ → List ℕ) (hL : ∀ u, (L u).Pairwise (· < ·)) :
    ∀ (us init : List ℕ), init.Pairwise (· < ·) →
      (us.foldl (fun acc u => interS acc (L u)) init).Pairwise (· < ·) ∧
      ∀ j, j ∈ init → (∀ u ∈ us, j ∈ L u) → j ∈ us.foldl (fun acc u => interS acc (L u)) init := by
  intro us
  induction us with
  | nil => intro init hi; exact ⟨hi, fun j hj _ => hj⟩
  | cons u us ih =>
    intro init hi
    rw [List.foldl_cons, interS_eq hi (hL u)]
    obtain ⟨h1, h2⟩ := ih _ (hi.filter _)
    refine ⟨h1, fun j hj hall => h2 j ?_ (fun w hw => hall w (List.mem_cons_of_mem _ hw))⟩
    exact List.mem_filter.2 ⟨hj, decide_eq_true (hall u List.mem_cons_self)⟩

theorem ballArr_sorted (C : Cfg) (u : ℕ) : ((ballArr C (mkTrunc C)).getD u []).Pairwise (· < ·) := by
  by_cases hu : u < C.N
  · rw [ballArr_getD C hu]; exact List.pairwise_lt_range.filter _
  · simp [ballArr, parMap_eq, Array.getD, hu]

/-- A `j` that is not a vertex of `σ`, within `2r` of `w`, is in `w`'s exact ball. -/
theorem mem_ball_of_dist (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {w : Fin C.N} {j : Fin C.N} (hjw : j ≠ w)
    (h : dist (C.pt j) (C.pt w) ≤ 2 * C.rad) : j.val ∈ (ballArr C (mkTrunc C)).getD w.val [] := by
  rw [ballArr_getD C w.isLt, mem_ball]
  exact ⟨j.isLt, fun h' => hjw (Fin.ext h'), (near_iff hd hn w j).2 (by rw [dist_comm]; exact h)⟩

theorem decideEdge_sound (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) (ctx : Array (Array ℕ × FCtx)) :
    ∀ s ∈ edgeCands C (ballArr C (mkTrunc C)), ∀ b,
      C.decideEdge (mkTrunc C) (ballArr C (mkTrunc C)) ctx s = some b →
        (b = true ↔ alphaMem C.pt C.rad (C.toFS s)) := by
  intro s hs b h
  obtain ⟨u, v, huv, hv, -, rfl⟩ := mem_edgeCands.1 hs
  have hu : u < C.N := by omega
  simp only [Cfg.decideEdge, List.headD_cons, List.getLast?_cons_cons, List.getLast?_singleton,
    Option.getD_some] at h
  have h' : C.decideFastH (mkTrunc C) (edgeHint C ctx) (interS ((ballArr C (mkTrunc C)).getD u [])
      ((ballArr C (mkTrunc C)).getD v [])) ((⟨u, hu⟩ : Fin C.N).val :: [v]) = some b := h
  have hl : qpFeasible C.pt C.rad ⟨u, hu⟩ (C.toFS ((⟨u, hu⟩ : Fin C.N).val :: [v]))
      {z | z.val ∈ (interS ((ballArr C (mkTrunc C)).getD u [])
      ((ballArr C (mkTrunc C)).getD v [])).filter (fun z => !([v].contains z) && z != u)} →
      alphaMem C.pt C.rad (C.toFS ((⟨u, hu⟩ : Fin C.N).val :: [v])) := by
    intro hq
    have hτσ : ({⟨u, hu⟩} : Finset (Fin C.N)) ⊆ C.toFS ((⟨u, hu⟩ : Fin C.N).val :: [v]) := by
      intro i hi; rw [Finset.mem_singleton.1 hi]; exact Cfg.mem_toFS.2 (by simp)
    have hAσ : ({⟨v, hv⟩} : Finset (Fin C.N)) ⊆ C.toFS ((⟨u, hu⟩ : Fin C.N).val :: [v]) := by
      intro i hi; rw [Finset.mem_singleton.1 hi]; exact Cfg.mem_toFS.2 (by simp)
    refine qp_lift (p := C.pt) (r := C.rad) (x := ⟨u, hu⟩) (τ := {⟨u, hu⟩}) (A := {⟨v, hv⟩})
      (Finset.mem_singleton_self _) hτσ (alphaMem_singleton C _) hAσ ?_ hq
    · intro j hj hA hjσ
      have hjs : j.val ∉ [u, v] := fun h' => hjσ (Cfg.mem_toFS.2 h')
      simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hjs
      have hju : alphaMem C.pt C.rad {⟨u, hu⟩, j} := hj _ (Finset.mem_singleton_self _)
      have h1 : j.val ∈ (ballArr C (mkTrunc C)).getD u [] :=
        mem_ball_of_dist (w := ⟨u, hu⟩) hd hn (fun h' => hjs.1 (by rw [h'])) (by
          rw [dist_comm]
          exact alphaMem_local hju (Finset.mem_insert_self _ _)
            (Finset.mem_insert_of_mem (Finset.mem_singleton_self _)))
      have h2 : j.val ∈ (ballArr C (mkTrunc C)).getD v [] :=
        mem_ball_of_dist (w := ⟨v, hv⟩) hd hn (fun h' => hjs.2 (by rw [h']))
          (hA _ (Finset.mem_singleton_self _))
      show j.val ∈ List.filter _ _
      rw [List.mem_filter, interS_eq (ballArr_sorted C u) (ballArr_sorted C v), List.mem_filter]
      refine ⟨⟨h1, decide_eq_true h2⟩, ?_⟩
      simp [hjs.1, hjs.2]
  exact decideFastH_sound hd hn hl h'

/-- An edge of the specification is a row of a representing list. -/
theorem Rep.pair_mem {E : List (List ℕ)} {SE : Finset (Finset (Fin C.N))}
    (hE : Rep C 1 E SE) {u v : Fin C.N} (huv : u < v) (h : {u, v} ∈ SE) :
    [u.val, v.val] ∈ E := by
  obtain ⟨e, he, hee⟩ := hE.complete _ h
  have hg : Good C 1 [u.val, v.val] :=
    ⟨List.pairwise_pair.2 huv, rfl, by simp [u.isLt, v.isLt]⟩
  have := (hE.good e he).inj hg (hee.trans (toFS_pair u.isLt v.isLt).symm)
  rw [← this]; exact he

theorem edgeSet_contains {E : List (List ℕ)} {t : List ℕ} :
    (edgeSet E).contains t = true ↔ t ∈ E := by
  simp [edgeSet, Std.HashSet.contains_ofList, List.contains_iff_mem]

theorem anbArr_getD (C : Cfg) (Es : Std.HashSet (List ℕ)) {u : ℕ} (hu : u < C.N) :
    (anbArr C (ballArr C (mkTrunc C)) Es).getD u [] = (List.range C.N).filter fun v =>
      (v != u && C.near u v) && Es.contains (if u < v then [u, v] else [v, u]) := by
  unfold anbArr
  rw [parMap_eq, Array.getD_eq_getD_getElem?, List.getElem?_toArray, List.getElem?_map,
    List.getElem?_range hu]
  rw [Option.map_some, Option.getD_some, ballArr_getD C hu, Cfg.ball, List.filter_filter]
  congr 1
  funext v
  simp [Bool.and_comm]

theorem anbArr_sorted (C : Cfg) (Es : Std.HashSet (List ℕ)) (u : ℕ) :
    ((anbArr C (ballArr C (mkTrunc C)) Es).getD u []).Pairwise (· < ·) := by
  by_cases hu : u < C.N
  · rw [anbArr_getD C Es hu]
    exact List.pairwise_lt_range.filter _
  · simp [anbArr, parMap_eq, Array.getD, hu]

/-- An alpha edge is a `2r` pair of distinct vertices. -/
theorem edge_near (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {E : List (List ℕ)}
    (hE : Rep C 1 E (DualAlpha.Spec.level (memT C) (nearB C) 1)) {u v : ℕ} (h : [u, v] ∈ E) :
    (v != u && C.near u v) = true := by
  obtain ⟨hs, -, hN⟩ := hE.good _ h
  have huN : u < C.N := hN u (by simp)
  have hvN : v < C.N := hN v (by simp)
  have huv : u < v := by simpa using hs
  have hm := hE.sound _ h
  rw [toFS_pair huN hvN, level_eq_spec (faceClosedT C) (localT hd hn), mem_spec] at hm
  have ha : alphaMem C.pt C.rad {⟨u, huN⟩, ⟨v, hvN⟩} := by simpa [memT] using hm.2
  rcases ball_covers hd hn ⟨u, huN⟩ ⟨v, hvN⟩ ha with h' | h'
  · exact absurd (congrArg Fin.val h') (Nat.ne_of_gt huv)
  · obtain ⟨-, hne, hnr⟩ := mem_ball.1 h'
    simp [hne, hnr]

theorem anb_covers (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {E : List (List ℕ)}
    (hE : Rep C 1 E (DualAlpha.Spec.level (memT C) (nearB C) 1)) (x : Fin C.N) :
    CoversAlpha C x ((anbArr C (ballArr C (mkTrunc C)) (edgeSet E)).getD x.val []) := by
  intro j hj
  by_cases hjx : j = x
  · exact Or.inl hjx
  · right
    rw [anbArr_getD C _ x.isLt, List.mem_filter, List.mem_range]
    refine ⟨j.isLt, ?_⟩
    have hb : (j.val != x.val && C.near x j) = true := by
      rcases ball_covers hd hn x j hj with h' | h'
      · exact absurd h' hjx
      · obtain ⟨-, hne, hnr⟩ := mem_ball.1 h'; simp [hne, hnr]
    rw [Bool.and_eq_true]
    refine ⟨hb, ?_⟩
    have hmem : ({x, j} : Finset (Fin C.N)) ∈ DualAlpha.Spec.level (memT C) (nearB C) 1 := by
      rw [level_eq_spec (faceClosedT C) (localT hd hn), mem_spec]
      exact ⟨Finset.card_pair (Ne.symm hjx), by rw [memT, decide_eq_true_eq]; exact hj⟩
    rw [edgeSet_contains]
    split_ifs with hlt
    · exact hE.pair_mem (Fin.lt_def.2 hlt) hmem
    · have hlt' : j < x := lt_of_le_of_ne (not_lt.1 (fun h => hlt h)) hjx
      exact hE.pair_mem hlt' (by rwa [Finset.pair_comm])

/-! ## The lazy cofaces -/

/-- `up` is evaluated in parallel chunks; it is the sequential `flatMap` (`parMap_eq`). -/
theorem up_def (Es : Std.HashSet (List ℕ)) (anb : Array (List ℕ)) (F : List (List ℕ)) :
    up Es anb F = F.flatMap fun τ =>
      ((upCands anb τ).map fun v => τ ++ [v]).filter
        fun σ => σ.all fun u => (Std.HashSet.ofList F).contains (σ.erase u) := by
  simp only [up, parMap_eq, List.flatMap_def]

theorem filterGo_eq (p : ℕ → Bool) : ∀ (l acc : List ℕ),
    filterGo p l acc = acc.reverse ++ l.filter p
  | [], acc => by simp [filterGo]
  | a :: as, acc => by
    rw [filterGo, filterGo_eq p as]
    by_cases h : p a <;> simp [h]

theorem filterB_eq (p : ℕ → Bool) (l : List ℕ) : filterB p l = l.filter p := by
  simp [filterB, filterGo_eq]

/-- The candidate extensions of `τ` are increasing (when the neighbour lists are). -/
theorem upCands_sorted {anb : Array (List ℕ)} (hA : ∀ u, (anb.getD u []).Pairwise (· < ·))
    (τ : List ℕ) : (upCands anb τ).Pairwise (· < ·) := by
  unfold upCands; simp only [filterB_eq]
  exact (foldl_interS (fun u => anb.getD u []) hA τ.dropLast _ ((hA _).filter _)).1

/-- **`upCands` is the clique condition** (merge walks instead of edge-set lookups). -/
theorem mem_upCands {anb : Array (List ℕ)} (hA : ∀ u, (anb.getD u []).Pairwise (· < ·))
    (τ : List ℕ) (v : ℕ) :
    v ∈ upCands anb τ ↔ v ∈ anb.getD (τ.getLast?.getD 0) [] ∧ τ.getLast?.getD 0 < v ∧
      ∀ u ∈ τ.dropLast, v ∈ anb.getD u [] := by
  unfold upCands
  simp only [filterB_eq]
  generalize τ.getLast?.getD 0 = w
  have key : ∀ (us init : List ℕ), init.Pairwise (· < ·) →
      (v ∈ us.foldl (fun acc u => interS acc (anb.getD u [])) init ↔
        v ∈ init ∧ ∀ u ∈ us, v ∈ anb.getD u []) := by
    intro us
    induction us with
    | nil => intro init _; simp
    | cons u us ih =>
      intro init hi
      rw [List.foldl_cons, ih _ (by rw [interS_eq hi (hA u)]; exact hi.filter _),
        interS_eq hi (hA u), List.mem_filter]
      simp only [decide_eq_true_eq, List.mem_cons, forall_eq_or_imp]
      tauto
  rw [key _ _ ((hA _).filter _), List.mem_filter, decide_eq_true_eq]
  tauto

theorem mem_up {Es : Std.HashSet (List ℕ)} {anb : Array (List ℕ)} {F : List (List ℕ)}
    (hA : ∀ u, (anb.getD u []).Pairwise (· < ·)) {s : List ℕ} :
    s ∈ up Es anb F ↔ ∃ τ ∈ F, ∃ v ∈ anb.getD (τ.getLast?.getD 0) [],
      (τ.getLast?.getD 0 < v ∧ ∀ u ∈ τ.dropLast, v ∈ anb.getD u []) ∧ s = τ ++ [v] ∧
        ∀ u ∈ s, (Std.HashSet.ofList F).contains (s.erase u) = true := by
  rw [up_def]
  simp only [List.mem_flatMap, List.mem_filter, List.mem_map, List.all_eq_true]
  constructor
  · rintro ⟨τ, hτ, ⟨v, hv, rfl⟩, hQ⟩
    obtain ⟨h1, h2, h3⟩ := (mem_upCands hA τ v).1 hv
    exact ⟨τ, hτ, v, h1, ⟨h2, h3⟩, rfl, hQ⟩
  · rintro ⟨τ, hτ, v, hv, ⟨h2, h3⟩, rfl, hQ⟩
    exact ⟨τ, hτ, ⟨v, (mem_upCands hA τ v).2 ⟨hv, h2, h3⟩, rfl⟩, hQ⟩

theorem up_rep (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {k : ℕ} {F E : List (List ℕ)}
    (hF : Rep C (k + 1) F (DualAlpha.Spec.level (memT C) (nearB C) (k + 1)))
    (hE : Rep C 1 E (DualAlpha.Spec.level (memT C) (nearB C) 1)) :
    Rep C (k + 2) (up (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) F)
      (DualAlpha.Spec.cand (memT C) (nearB C) (k + 2)) := by
  set SF := DualAlpha.Spec.level (memT C) (nearB C) (k + 1)
  set SE := DualAlpha.Spec.level (memT C) (nearB C) 1
  have hcand : DualAlpha.Spec.cand (memT C) (nearB C) (k + 2) = lazyCofaces SF SE := rfl
  rw [hcand]
  -- the shape of a generated row
  have shape : ∀ s ∈ up (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) F, ∃ τ ∈ F, ∃ v, v < C.N ∧
      τ.getLast?.getD 0 < v ∧ (∀ u ∈ τ, [u, v] ∈ E) ∧ s = τ ++ [v] ∧
      (∀ u ∈ s, s.erase u ∈ F) := by
    intro s hs
    obtain ⟨τ, hτ, v, hv, ⟨hw, hP⟩, rfl, hQ⟩ := (mem_up (anbArr_sorted C _)).1 hs
    have hτne : τ ≠ [] := by
      intro h; have := (hF.good τ hτ).2.1; rw [h] at this; simp at this
    obtain ⟨hwmem, hmax⟩ := le_last_of_pairwise (hF.good τ hτ).1 hτne
    have hwN : τ.getLast?.getD 0 < C.N := (hF.good τ hτ).2.2 _ hwmem
    have hv' := hv
    rw [anbArr_getD C _ hwN, List.mem_filter, List.mem_range] at hv
    have hP' : ∀ u ∈ τ, [u, v] ∈ E := by
      intro u hu
      have huv : u < v := Nat.lt_of_le_of_lt (hmax u hu) hw
      have hu' : v ∈ (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)).getD u [] := by
        by_cases hul : u = τ.getLast?.getD 0
        · rw [hul]; exact hv'
        · apply hP u
          rw [← List.dropLast_append_getLast hτne] at hu
          rcases List.mem_append.1 hu with h | h
          · exact h
          · exfalso; apply hul
            rw [List.mem_singleton.1 h, List.getLast?_eq_getLast_of_ne_nil hτne]; rfl
      rw [anbArr_getD C _ ((hF.good τ hτ).2.2 u hu), List.mem_filter, if_pos huv] at hu'
      simp only [Bool.and_eq_true] at hu'
      exact edgeSet_contains.1 hu'.2.2
    refine ⟨τ, hτ, v, hv.1, hw, hP', rfl, fun u hu => ?_⟩
    have := hQ u hu
    simpa [Std.HashSet.contains_ofList, List.contains_iff_mem] using this
  have goodS : ∀ s ∈ up (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) F, Good C (k + 2) s := by
    intro s hs
    obtain ⟨τ, hτ, v, hvN, hw, -, rfl, -⟩ := shape s hs
    obtain ⟨hτs, hτl, hτN⟩ := hF.good τ hτ
    have hτne : τ ≠ [] := by intro h; rw [h] at hτl; simp at hτl
    have hmax := (le_last_of_pairwise hτs hτne).2
    refine ⟨List.pairwise_append.2 ⟨hτs, List.pairwise_singleton _ _, fun a ha b hb => ?_⟩,
      by simp [hτl], fun w hw' => ?_⟩
    · rw [List.mem_singleton.1 hb]; exact Nat.lt_of_le_of_lt (hmax a ha) hw
    · rcases List.mem_append.1 hw' with h | h
      · exact hτN w h
      · rw [List.mem_singleton.1 h]; exact hvN
  refine ⟨?_, goodS, ?_, ?_⟩
  · -- lexicographic by construction
    rw [up_def]
    rw [List.pairwise_flatMap]
    refine ⟨fun τ hτ => ?_, ?_⟩
    · refine List.Pairwise.filter _ ?_
      rw [List.pairwise_map]
      exact (upCands_sorted (anbArr_sorted C _) τ).imp fun hab => (List.append_left_lt_iff τ).2
        (List.cons_lt_cons_iff.2 (Or.inl hab))
    · refine hF.sorted.imp_of_mem fun {τ₁ τ₂} h₁ h₂ hlt => ?_
      intro x hx y hy
      simp only [List.mem_filter, List.mem_map] at hx hy
      obtain ⟨⟨v, -, rfl⟩, -⟩ := hx
      obtain ⟨⟨w, -, rfl⟩, -⟩ := hy
      have hl : τ₁.length = τ₂.length := by
        rw [(hF.good τ₁ h₁).2.1, (hF.good τ₂ h₂).2.1]
      exact (List.append_lt_append_iff_of_length_eq hl).2 (Or.inl hlt)
  · intro s hs
    obtain ⟨τ, hτ, v, hvN, hw, hE', rfl, hQ⟩ := shape s hs
    obtain ⟨hτs, hτl, hτN⟩ := hF.good τ hτ
    have hτne : τ ≠ [] := by intro h; rw [h] at hτl; simp at hτl
    have hmax := (le_last_of_pairwise hτs hτne).2
    have hgs := goodS _ hs
    rw [mem_lazyCofaces]
    refine ⟨⟨C.toFS τ, hF.sound τ hτ, ⟨v, hvN⟩, fun u hu => ?_,
      (toFS_append_single τ hvN).symm⟩, fun w hw => ?_⟩
    · have hu' := Cfg.mem_toFS.1 hu
      refine ⟨Fin.lt_def.2 (Nat.lt_of_le_of_lt (hmax _ hu') hw), ?_⟩
      have := hE.sound _ (hE' _ hu')
      rwa [toFS_pair u.isLt hvN] at this
    · have hw' := Cfg.mem_toFS.1 hw
      have := hF.sound _ (hQ _ hw')
      rwa [toFS_erase (hgs.1.imp Nat.ne_of_lt) w.isLt] at this
  · intro σ hσ
    rw [mem_lazyCofaces] at hσ
    obtain ⟨⟨τ', hτ', v, hv, rfl⟩, hfac⟩ := hσ
    obtain ⟨τ, hτ, rfl⟩ := hF.complete τ' hτ'
    obtain ⟨hτs, hτl, hτN⟩ := hF.good τ hτ
    have hτne : τ ≠ [] := by intro h; rw [h] at hτl; simp at hτl
    obtain ⟨hwmem, hmax⟩ := le_last_of_pairwise hτs hτne
    set w := τ.getLast?.getD 0
    have hwN : w < C.N := hτN w hwmem
    have hedge : ∀ u ∈ τ, [u, v.val] ∈ E ∧ u < v.val := by
      intro u hu
      have huN := hτN u hu
      obtain ⟨hlt, hpair⟩ := hv ⟨u, huN⟩ (Cfg.mem_toFS.2 hu)
      exact ⟨hE.pair_mem hlt hpair, hlt⟩
    have hs_eq : C.toFS (τ ++ [v.val]) = insert v (C.toFS τ) := toFS_append_single τ v.isLt
    refine ⟨τ ++ [v.val], (mem_up (anbArr_sorted C _)).2 ⟨τ, hτ, v.val, ?_, ⟨(hedge w hwmem).2,
      fun u hu => ?_⟩, rfl, fun u hu => ?_⟩, hs_eq⟩
    · rw [anbArr_getD C _ hwN, List.mem_filter, List.mem_range]
      refine ⟨v.isLt, ?_⟩
      rw [if_pos (hedge w hwmem).2, Bool.and_eq_true]
      exact ⟨edge_near hd hn hE (hedge w hwmem).1, edgeSet_contains.2 (hedge w hwmem).1⟩
    · have huτ : u ∈ τ := List.dropLast_subset _ hu
      rw [anbArr_getD C _ (hτN u huτ), List.mem_filter, List.mem_range]
      refine ⟨v.isLt, ?_⟩
      rw [if_pos (hedge u huτ).2, Bool.and_eq_true]
      exact ⟨edge_near hd hn hE (hedge u huτ).1, edgeSet_contains.2 (hedge u huτ).1⟩
    · -- the facet `s.erase u` is a row of F
      have hgs : Good C (k + 2) (τ ++ [v.val]) := by
        refine ⟨List.pairwise_append.2 ⟨hτs, List.pairwise_singleton _ _, fun a ha b hb => ?_⟩,
          by simp [hτl], fun x hx => ?_⟩
        · rw [List.mem_singleton.1 hb]; exact (hedge a ha).2
        · rcases List.mem_append.1 hx with h | h
          · exact hτN x h
          · rw [List.mem_singleton.1 h]; exact v.isLt
      have huN : u < C.N := hgs.2.2 u hu
      have hf := hfac ⟨u, huN⟩ (by rw [← hs_eq]; exact Cfg.mem_toFS.2 hu)
      rw [← hs_eq, ← toFS_erase (hgs.1.imp Nat.ne_of_lt) huN] at hf
      obtain ⟨t, ht, hteq⟩ := hF.complete _ hf
      have hsub : List.Sublist ((τ ++ [v.val]).erase u) (τ ++ [v.val]) := List.erase_sublist
      have := toFS_inj (hF.good t ht).1 (hgs.1.sublist hsub) (hF.good t ht).2.2
        (fun x hx => hgs.2.2 x (hsub.subset hx)) hteq
      rw [← this]
      simpa [Std.HashSet.contains_ofList, List.contains_iff_mem] using ht

theorem alpha_of_level (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {k : ℕ} {σ : Finset (Fin C.N)}
    (h : σ ∈ DualAlpha.Spec.level (memT C) (nearB C) k) : alphaMem C.pt C.rad σ := by
  rw [level_eq_spec (faceClosedT C) (localT hd hn), mem_spec] at h
  simpa [memT] using h.2

/-- An alpha neighbour `j ∉ s` of a vertex `u ∈ s` is in `u`'s alpha-neighbour list. -/
theorem mem_anb_of {E : List (List ℕ)} (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n)
    (hE : Rep C 1 E (DualAlpha.Spec.level (memT C) (nearB C) 1)) {u j : Fin C.N} (hju : j ≠ u)
    (h : alphaMem C.pt C.rad {u, j}) : j.val ∈ (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)).getD u.val [] := by
  rcases anb_covers hd hn hE u j h with h' | h'
  · exact absurd h' hju
  · exact h'

/-! ## The decider of the chain (dimension ≥ 2): known verdicts, else the link set -/

theorem linkSet_eq (anb ball : Array (List ℕ)) (x : ℕ) (τt : List ℕ) (v : ℕ) :
    linkSet anb ball (x :: (τt ++ [v])) =
      interS (τt.foldl (fun acc u => interS acc (anb.getD u [])) (anb.getD x []))
        (ball.getD v []) := by
  have h1 : (x :: (τt ++ [v])).dropLast = x :: τt := by
    rw [← List.cons_append, List.dropLast_concat]
  have h2 : (x :: (τt ++ [v])).getLast? = some v := by
    rw [← List.cons_append, List.getLast?_concat]
  simp only [linkSet, h1, h2, List.tail_cons, List.headD_cons, Option.getD_some]

theorem decideHi_sound (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {k : ℕ} {F E : List (List ℕ)}
    (hF : Rep C (k + 1) F (DualAlpha.Spec.level (memT C) (nearB C) (k + 1)))
    (hE : Rep C 1 E (DualAlpha.Spec.level (memT C) (nearB C) 1)) :
    ∀ s ∈ up (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) F, ∀ b,
      C.decideHi (mkTrunc C) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) (ballArr C (mkTrunc C)) s = some b →
        (b = true ↔ alphaMem C.pt C.rad (C.toFS s)) := by
  intro s hs b h
  have hgs := (up_rep hd hn hF hE).good s hs
  obtain ⟨τ, hτ, v, hv, ⟨hw, -⟩, rfl, -⟩ := (mem_up (anbArr_sorted C _)).1 hs
  obtain ⟨hτs, hτl, hτN⟩ := hF.good τ hτ
  obtain ⟨x, τt, rfl⟩ : ∃ x τt, τ = x :: τt := by
    cases τ with
    | nil => simp at hτl
    | cons x τt => exact ⟨x, τt, rfl⟩
  have hx : x < C.N := hτN x List.mem_cons_self
  have hvN : v < C.N := hgs.2.2 v (by simp)
  set anb := anbArr C (ballArr C (mkTrunc C)) (edgeSet E)
  set ball := ballArr C (mkTrunc C)
  have h' : C.decideFast (mkTrunc C) (linkSet anb ball (x :: (τt ++ [v])))
      ((⟨x, hx⟩ : Fin C.N).val :: (τt ++ [v])) = some b := h
  have hl : qpFeasible C.pt C.rad ⟨x, hx⟩ (C.toFS ((⟨x, hx⟩ : Fin C.N).val :: (τt ++ [v])))
      {z | z.val ∈ (linkSet anb ball (x :: (τt ++ [v]))).filter
        (fun z => !((τt ++ [v]).contains z) && z != x)} →
      alphaMem C.pt C.rad (C.toFS ((⟨x, hx⟩ : Fin C.N).val :: (τt ++ [v]))) := by
    intro hq
    have hτσ : C.toFS (x :: τt) ⊆ C.toFS ((⟨x, hx⟩ : Fin C.N).val :: (τt ++ [v])) := by
      intro i hi; rw [Cfg.mem_toFS] at hi ⊢
      rcases List.mem_cons.1 hi with h | h
      · rw [h]; exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (List.mem_append_left _ h)
    have hAσ : ({⟨v, hvN⟩} : Finset (Fin C.N)) ⊆ C.toFS ((⟨x, hx⟩ : Fin C.N).val :: (τt ++ [v])) := by
      intro i hi; rw [Finset.mem_singleton.1 hi]; exact Cfg.mem_toFS.2 (by simp)
    have hτm : alphaMem C.pt C.rad (C.toFS (x :: τt)) := alpha_of_level hd hn (hF.sound _ hτ)
    refine qp_lift (p := C.pt) (r := C.rad) (x := ⟨x, hx⟩) (τ := C.toFS (x :: τt))
      (A := {⟨v, hvN⟩}) (Cfg.mem_toFS.2 List.mem_cons_self) hτσ hτm hAσ ?_ hq
    intro j hj hA hjσ
    have hjs : j.val ∉ x :: (τt ++ [v]) := fun h' => hjσ (Cfg.mem_toFS.2 h')
    have hjx : j.val ≠ x := fun h' => hjs (h' ▸ List.mem_cons_self)
    have hjv : j.val ≠ v := fun h' => hjs (h' ▸ by simp)
    have hjτt : j.val ∉ τt := fun h' => hjs (List.mem_cons_of_mem _ (List.mem_append_left _ h'))
    have hanb : ∀ u ∈ x :: τt, j.val ∈ anb.getD u [] := by
      intro u hu
      have huN := hτN u hu
      refine mem_anb_of hd hn hE (u := ⟨u, huN⟩) (fun h' => ?_) (hj _ (Cfg.mem_toFS.2 hu))
      have := congrArg Fin.val h'; simp only at this
      rcases List.mem_cons.1 hu with rfl | hu'
      · exact hjx this
      · exact hjτt (this ▸ hu')
    obtain ⟨hsort, hmem⟩ := foldl_interS (fun u => anb.getD u []) (anbArr_sorted C _) τt
      (anb.getD x []) (anbArr_sorted C _ x)
    have h1 := hmem j.val (hanb x List.mem_cons_self) (fun u hu => hanb u (List.mem_cons_of_mem _ hu))
    have h2 : j.val ∈ ball.getD v [] :=
      mem_ball_of_dist (w := ⟨v, hvN⟩) hd hn (fun h' => hjv (by rw [h']))
        (hA _ (Finset.mem_singleton_self _))
    show j.val ∈ List.filter _ _
    rw [linkSet_eq, List.mem_filter, interS_eq hsort (ballArr_sorted C v), List.mem_filter]
    refine ⟨⟨h1, decide_eq_true h2⟩, ?_⟩
    simp [hjx, hjτt, hjv]
  exact decideFast_sound hd hn hl h'

/-! ## The top-down pass is sound -/

/-- A pair of known-verdict sets is sound: accepted ⇒ member, rejected ⇒ not a member. -/
def PairSound (C : Cfg) (p : Std.HashSet (List ℕ) × Std.HashSet (List ℕ)) : Prop :=
  ∀ t, (p.1.contains t = true → alphaMem C.pt C.rad (C.toFS t)) ∧
    (p.2.contains t = true → ¬ alphaMem C.pt C.rad (C.toFS t))

def KnownSound (C : Cfg) (K : Known) : Prop := ∀ k, PairSound C (K.getD k (∅, ∅))

theorem pairSound_empty (C : Cfg) : PairSound C (∅, ∅) := by
  intro t; simp

/-- A clique as `pseudoFrom` produces it: its first two vertices are an alpha edge of `E`. -/
def CliqueOK (C : Cfg) (E : List (List ℕ)) (σ : List ℕ) : Prop :=
  ∃ x v more, σ = x :: v :: more ∧ [x, v] ∈ E ∧ ∀ w ∈ σ, w < C.N

theorem toFS_erase_subset (σ : List ℕ) (u : ℕ) : C.toFS (σ.erase u) ⊆ C.toFS σ := by
  intro i hi; rw [Cfg.mem_toFS] at hi ⊢; exact List.mem_of_mem_erase hi

theorem mem_facesOf {F : List (List ℕ)} {t : List ℕ} :
    t ∈ facesOf F → ∃ σ ∈ F, ∃ u, t = σ.erase u := by
  simp only [facesOf, List.mem_flatMap, List.mem_map]
  rintro ⟨σ, hσ, u, -, rfl⟩; exact ⟨σ, hσ, u, rfl⟩

theorem clique_sound (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {E : List (List ℕ)}
    (hE : Rep C 1 E (DualAlpha.Spec.level (memT C) (nearB C) 1)) {σ : List ℕ} (hσ : CliqueOK C E σ)
    {hf : HintFn} {b : Bool} (h : C.decideAccH (mkTrunc C) hf (cliqueSet (anbArr C (ballArr C (mkTrunc C)) (edgeSet E))
      (ballArr C (mkTrunc C)) σ) σ = some b) : (b = true ↔ alphaMem C.pt C.rad (C.toFS σ)) := by
  obtain ⟨x, v, more, rfl, hxv, hN⟩ := hσ
  have hx : x < C.N := hN x List.mem_cons_self
  have hvN : v < C.N := hN v (by simp)
  set anb := anbArr C (ballArr C (mkTrunc C)) (edgeSet E)
  set ball := ballArr C (mkTrunc C)
  have h' : C.decideAccH (mkTrunc C) hf (cliqueSet anb ball (x :: v :: more))
      ((⟨x, hx⟩ : Fin C.N).val :: (v :: more)) = some b := h
  have hl : qpFeasible C.pt C.rad ⟨x, hx⟩ (C.toFS ((⟨x, hx⟩ : Fin C.N).val :: (v :: more)))
      {z | z.val ∈ (cliqueSet anb ball (x :: v :: more)).filter
        (fun z => !((v :: more).contains z) && z != x)} →
      alphaMem C.pt C.rad (C.toFS ((⟨x, hx⟩ : Fin C.N).val :: (v :: more))) := by
    intro hq
    have hτσ : C.toFS [x, v] ⊆ C.toFS ((⟨x, hx⟩ : Fin C.N).val :: (v :: more)) := by
      intro i hi; rw [Cfg.mem_toFS] at hi ⊢; simp only [List.mem_cons, List.not_mem_nil,
        or_false] at hi ⊢; tauto
    have hAσ : C.toFS more ⊆ C.toFS ((⟨x, hx⟩ : Fin C.N).val :: (v :: more)) := by
      intro i hi; rw [Cfg.mem_toFS] at hi ⊢; simp [hi]
    have hτm : alphaMem C.pt C.rad (C.toFS [x, v]) := alpha_of_level hd hn (hE.sound _ hxv)
    refine qp_lift (p := C.pt) (r := C.rad) (x := ⟨x, hx⟩) (τ := C.toFS [x, v])
      (A := C.toFS more) (Cfg.mem_toFS.2 (by simp)) hτσ hτm hAσ ?_ hq
    intro j hj hA hjσ
    have hjs : j.val ∉ x :: v :: more := fun h' => hjσ (Cfg.mem_toFS.2 h')
    simp only [List.mem_cons, not_or] at hjs
    obtain ⟨hjx, hjv, hjm⟩ := hjs
    have ax : j.val ∈ anb.getD x [] :=
      mem_anb_of hd hn hE (u := ⟨x, hx⟩) (fun h' => hjx (by rw [h']))
        (hj _ (Cfg.mem_toFS.2 (by simp)))
    have av : j.val ∈ anb.getD v [] :=
      mem_anb_of hd hn hE (u := ⟨v, hvN⟩) (fun h' => hjv (by rw [h']))
        (hj _ (Cfg.mem_toFS.2 (by simp)))
    have hinit : j.val ∈ interS (anb.getD x []) (anb.getD v []) := by
      rw [interS_eq (anbArr_sorted C _ x) (anbArr_sorted C _ v), List.mem_filter]
      exact ⟨ax, decide_eq_true av⟩
    obtain ⟨-, hmem⟩ := foldl_interS (fun u => ball.getD u []) (ballArr_sorted C) more
      (interS (anb.getD x []) (anb.getD v []))
      (by rw [interS_eq (anbArr_sorted C _ x) (anbArr_sorted C _ v)];
          exact (anbArr_sorted C _ x).filter _)
    have hball : ∀ w ∈ more, j.val ∈ ball.getD w [] := by
      intro w hw
      have hwN : w < C.N := hN w (by simp [hw])
      exact mem_ball_of_dist (w := ⟨w, hwN⟩) hd hn (fun h' => hjm (by rw [h']; exact hw))
        (hA _ (Cfg.mem_toFS.2 hw))
    show j.val ∈ List.filter _ _
    rw [List.mem_filter]
    refine ⟨hmem j.val hinit hball, ?_⟩
    simp [hjx, hjv, hjm]
  exact decideAccH_sound hd hn hl h'

theorem up_clique_ok {E : List (List ℕ)} {F : List (List ℕ)} (hF : ∀ σ ∈ F, CliqueOK C E σ) :
    ∀ σ ∈ up (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) F, CliqueOK C E σ := by
  intro σ hσ
  obtain ⟨τ, hτ, v, hv, -, rfl, -⟩ := (mem_up (anbArr_sorted C _)).1 hσ
  obtain ⟨x, v', more, rfl, hxv, hN⟩ := hF τ hτ
  refine ⟨x, v', more ++ [v], by simp, hxv, fun w hw => ?_⟩
  simp only [List.mem_cons, List.mem_append, List.mem_singleton, List.not_mem_nil, or_false] at hw
  rcases hw with (rfl | rfl | hw) | rfl
  · exact hN _ List.mem_cons_self
  · exact hN _ (by simp)
  · exact hN _ (by simp [hw])
  · set l := (x :: v' :: more).getLast?.getD 0
    by_cases hl : l < C.N
    · rw [anbArr_getD C _ hl, List.mem_filter, List.mem_range] at hv; exact hv.1
    · simp [anbArr, parMap_eq, Array.getD, hl] at hv

theorem mem_filterPar {keep : List ℕ → Bool} {l : List (List ℕ)} {σ : List ℕ}
    (h : σ ∈ filterPar keep l) : σ ∈ l := by
  simp only [filterPar, parMap_eq] at h
  obtain ⟨p, hp, hpt⟩ := List.mem_filterMap.1 h
  split_ifs at hpt
  cases hpt
  exact (List.of_mem_zip hp).1

/-- Every look-ahead level consists of cliques whose first edge is an alpha edge, **whatever the
untrusted filter `keep` answers**. -/
theorem pseudo_ok_from {E : List (List ℕ)} (keep : List ℕ → Bool) (stop : ℕ → ℕ → ℕ → Bool) :
    ∀ (n d : ℕ) (F : List (List ℕ)), (∀ σ ∈ F, CliqueOK C E σ) →
      ∀ cl ∈ pseudoFrom (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) keep stop d n F,
        ∀ σ ∈ cl, CliqueOK C E σ := by
  intro n
  induction n with
  | zero => intro d F _ cl hcl; simp [pseudoFrom] at hcl
  | succ n ih =>
    intro d F hF cl hcl
    have hG0 := up_clique_ok (C := C) hF
    have hG : ∀ σ ∈ (if n == 0 then up (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) F
        else filterPar keep (up (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) F)), CliqueOK C E σ := by
      intro σ hσ
      split_ifs at hσ
      · exact hG0 σ hσ
      · exact hG0 σ (mem_filterPar hσ)
    simp only [pseudoFrom] at hcl
    by_cases hc : stop d (up (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) F).length F.length = true
    · rw [if_pos hc] at hcl; simp at hcl
    · rw [if_neg hc] at hcl
      rcases List.mem_cons.1 hcl with rfl | hcl
      · exact hG
      · exact ih _ _ hG cl hcl

theorem topLevel_sound (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {E : List (List ℕ)} {hf : HintFn}
    (hE : Rep C 1 E (DualAlpha.Spec.level (memT C) (nearB C) 1)) {cl above : List (List ℕ)}
    (hcl : ∀ σ ∈ cl, CliqueOK C E σ) (hab : ∀ σ ∈ above, alphaMem C.pt C.rad (C.toFS σ)) :
    PairSound C (topLevel C (mkTrunc C) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) (ballArr C (mkTrunc C)) hf cl above).1 ∧
      ∀ σ ∈ (topLevel C (mkTrunc C) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) (ballArr C (mkTrunc C)) hf cl above).2,
        alphaMem C.pt C.rad (C.toFS σ) := by
  set f := fun σ => C.decideAccH (mkTrunc C) hf (cliqueSet (anbArr C (ballArr C (mkTrunc C)) (edgeSet E))
    (ballArr C (mkTrunc C)) σ) σ
  have hface : ∀ t, t ∈ facesOf above → alphaMem C.pt C.rad (C.toFS t) := by
    intro t ht
    obtain ⟨σ, hσ, u, rfl⟩ := mem_facesOf ht
    exact alphaMem_face (toFS_erase_subset σ u) (hab σ hσ)
  -- a pair of the zipped verdicts
  have hzip : ∀ (l : List (List ℕ)) (p : List ℕ × Option Bool), p ∈ l.zip (parMap f l) →
      p.1 ∈ l ∧ p.2 = f p.1 := by
    intro l p hp
    rw [parMap_eq] at hp
    induction l with
    | nil => simp at hp
    | cons a l ih =>
      rw [List.map_cons, List.zip_cons_cons, List.mem_cons] at hp
      rcases hp with rfl | hp
      · exact ⟨List.mem_cons_self, rfl⟩
      · obtain ⟨h1, h2⟩ := ih hp; exact ⟨List.mem_cons_of_mem _ h1, h2⟩
  have hacc : ∀ t, t ∈ ((cl.filter fun σ => !(Std.HashSet.ofList (facesOf above)).contains σ).zip
      (parMap f (cl.filter fun σ => !(Std.HashSet.ofList (facesOf above)).contains σ))).filterMap
      (fun p => if p.2 == some true then some p.1 else none) → alphaMem C.pt C.rad (C.toFS t) := by
    intro t ht
    obtain ⟨p, hp, hpt⟩ := List.mem_filterMap.1 ht
    obtain ⟨hp1, hp2⟩ := hzip _ p hp
    split_ifs at hpt with hc
    cases hpt
    have hc' : f p.1 = some true := by rw [← hp2]; simpa using hc
    exact (clique_sound hd hn hE (hcl _ (List.mem_filter.1 hp1).1) hc').1 rfl
  refine ⟨fun t => ⟨fun h => ?_, fun h => ?_⟩, fun σ hσ => ?_⟩
  · simp only [topLevel] at h
    rw [Std.HashSet.contains_insertMany_list, Bool.or_eq_true, Std.HashSet.contains_ofList,
      List.contains_iff_mem, List.contains_iff_mem] at h
    rcases h with h | h
    · exact hface t h
    · exact hacc t h
  · simp only [topLevel] at h
    rw [Std.HashSet.contains_ofList, List.contains_iff_mem] at h
    obtain ⟨p, hp, hpt⟩ := List.mem_filterMap.1 h
    obtain ⟨hp1, hp2⟩ := hzip _ p hp
    split_ifs at hpt with hc
    cases hpt
    have hc' : f p.1 = some false := by rw [← hp2]; simpa using hc
    have := (clique_sound hd hn hE (hcl _ (List.mem_filter.1 hp1).1) hc')
    simpa using this
  · simp only [topLevel, List.mem_append, List.mem_filter] at hσ
    rcases hσ with h | ⟨-, h⟩
    · exact hacc σ h
    · rw [Std.HashSet.contains_ofList, List.contains_iff_mem] at h; exact hface σ h

theorem topDownGo_sound (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {E : List (List ℕ)} {hf : HintFn}
    (hE : Rep C 1 E (DualAlpha.Spec.level (memT C) (nearB C) 1)) :
    ∀ (cls : List (List (List ℕ))) (above : List (List ℕ)),
      (∀ cl ∈ cls, ∀ σ ∈ cl, CliqueOK C E σ) → (∀ σ ∈ above, alphaMem C.pt C.rad (C.toFS σ)) →
      ∀ p ∈ topDownGo C (mkTrunc C) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) (ballArr C (mkTrunc C)) hf cls above,
        PairSound C p := by
  intro cls
  induction cls with
  | nil => intro _ _ _ p hp; simp [topDownGo] at hp
  | cons cl rest ih =>
    intro above hcl hab p hp
    have hl := topLevel_sound hd hn hE (hf := hf) (hcl cl List.mem_cons_self) hab (cl := cl)
    simp only [topDownGo, List.mem_cons] at hp
    rcases hp with rfl | hp
    · exact hl.1
    · exact ih _ (fun c hc => hcl c (List.mem_cons_of_mem _ hc)) hl.2 p hp

theorem pairSound_getD {l : List (Std.HashSet (List ℕ) × Std.HashSet (List ℕ))}
    (hl : ∀ p ∈ l, PairSound C p) (i : ℕ) : PairSound C (l.getD i (∅, ∅)) := by
  rw [List.getD_eq_getElem?_getD]
  cases h : l[i]? with
  | none => exact pairSound_empty C
  | some p => exact hl p (List.mem_of_getElem? h)

/-- **The top-down pass is sound**: every known verdict is the truth. -/
theorem topDown_sound (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {E : List (List ℕ)}
    (hE : Rep C 1 E (DualAlpha.Spec.level (memT C) (nearB C) 1)) (hf : HintFn) (maxDim : ℕ) (keep : List ℕ → Bool) :
    KnownSound C (topDown C (mkTrunc C) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) (ballArr C (mkTrunc C)) hf
      (edgeSet E) E maxDim keep) := by
  intro k
  have hE0 : ∀ σ ∈ E, CliqueOK C E σ := by
    intro σ hσ
    obtain ⟨hs, hl, hN⟩ := hE.good σ hσ
    match σ, hl with
    | [x, v], _ => exact ⟨x, v, [], rfl, hσ, hN⟩
  have hsets : ∀ p ∈ topDownGo C (mkTrunc C) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) (ballArr C (mkTrunc C)) hf
      (pseudoFrom (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) keep (fun d g f => decide (64 * (E.length + C.N) < g) ||
          (decide (maxDim < d) && decide (f < g))) 2 (max (maxDim - 1) (C.m - 1)) E).reverse [],
      PairSound C p :=
    topDownGo_sound hd hn hE _ [] (fun cl hcl σ hσ =>
      pseudo_ok_from _ _ _ _ E hE0 cl (List.mem_reverse.1 hcl) σ hσ) (by simp)
  unfold topDown
  dsimp only
  generalize hsetsE : (topDownGo C (mkTrunc C) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) (ballArr C (mkTrunc C)) hf
      (pseudoFrom (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) keep (fun d g f => decide (64 * (E.length + C.N) < g) ||
          (decide (maxDim < d) && decide (f < g))) 2 (max (maxDim - 1) (C.m - 1)) E).reverse
      []).reverse = sets
  have hsets' : ∀ p ∈ sets, PairSound C p := by
    intro p hp; rw [← hsetsE, List.mem_reverse] at hp; exact hsets p hp
  have hall : ∀ p ∈ (Array.range (maxDim + 1)).map (fun k =>
      if 2 ≤ k then sets.getD (k - 2) (∅, ∅) else (∅, ∅)), PairSound C p := by
    intro p hp
    rw [Array.mem_map] at hp
    obtain ⟨j, -, rfl⟩ := hp
    split_ifs
    · exact pairSound_getD hsets' _
    · exact pairSound_empty C
  rw [Array.getD_eq_getD_getElem?]
  cases h : ((Array.range (maxDim + 1)).map (fun k =>
      if 2 ≤ k then sets.getD (k - 2) (∅, ∅) else (∅, ∅)))[k]? with
  | none => exact pairSound_empty C
  | some p => exact hall p (Array.mem_of_getElem? h)

theorem decideKnown_sound (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {k : ℕ} {F E : List (List ℕ)}
    (hF : Rep C (k + 1) F (DualAlpha.Spec.level (memT C) (nearB C) (k + 1)))
    (hE : Rep C 1 E (DualAlpha.Spec.level (memT C) (nearB C) 1)) {K : Known} (hK : KnownSound C K) :
    ∀ s ∈ up (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) F, ∀ b,
      C.decideKnown (mkTrunc C) K (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) (ballArr C (mkTrunc C)) s = some b →
        (b = true ↔ alphaMem C.pt C.rad (C.toFS s)) := by
  intro s hs b h
  simp only [Cfg.decideKnown] at h
  split_ifs at h with h1 h2
  · cases h; simpa using (hK _ s).1 h1
  · cases h; simpa using (hK _ s).2 h2
  · exact decideHi_sound hd hn hF hE s hs b h

/-! ## The chain and the build -/

theorem chain_rep (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {E : List (List ℕ)}
    (hE : Rep C 1 E (DualAlpha.Spec.level (memT C) (nearB C) 1)) {K : Known} (hK : KnownSound C K) :
    ∀ (n k : ℕ) (F : List (List ℕ)) (cs ls : List (List (List ℕ))),
      Rep C (k + 1) F (DualAlpha.Spec.level (memT C) (nearB C) (k + 1)) →
      chain (C.decideKnown (mkTrunc C) K (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) (ballArr C (mkTrunc C)))
        (edgeSet E) (anbArr C (ballArr C (mkTrunc C)) (edgeSet E)) n F = some (cs, ls) →
      cs.length = n ∧ ls.length = n ∧ ∀ i < n,
        Rep C (k + 2 + i) (cs.getD i []) (DualAlpha.Spec.cand (memT C) (nearB C) (k + 2 + i)) ∧
        Rep C (k + 2 + i) (ls.getD i []) (DualAlpha.Spec.level (memT C) (nearB C) (k + 2 + i)) := by
  intro n
  induction n with
  | zero =>
    intro k F cs ls _ h
    simp only [chain, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp
  | succ n ih =>
    intro k F cs ls hF h
    simp only [chain, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at h
    obtain ⟨Lk, hLk, r, hr, hcl⟩ := h
    simp only [Prod.mk.injEq] at hcl
    obtain ⟨rfl, rfl⟩ := hcl
    have hc := up_rep hd hn hF hE
    have hl : Rep C (k + 2) Lk (DualAlpha.Spec.level (memT C) (nearB C) (k + 2)) :=
      hc.filterDec (decideKnown_sound hd hn hF hE hK) hLk
    obtain ⟨h1, h2, h3⟩ := ih (k + 1) Lk r.1 r.2 hl (by rw [hr])
    refine ⟨by simp [h1], by simp [h2], fun i hi => ?_⟩
    cases i with
    | zero => exact ⟨by simpa using hc, by simpa using hl⟩
    | succ i =>
      have := h3 i (by omega)
      have e : k + 1 + 2 + i = k + 2 + (i + 1) := by omega
      rw [e] at this
      simpa using this

/-- **Every level and candidate list the compiled build returns represents the
specification** (`DualAlpha.Spec.level` / `DualAlpha.Spec.cand` with the true alpha oracle). -/
theorem build_rep (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {maxDim : ℕ} {L : Levels}
    (h : build C maxDim = some L) : ∀ k ≤ maxDim,
      Rep C k (L.acc.getD k []) (DualAlpha.Spec.level (memT C) (nearB C) k) ∧
      Rep C k (L.cand.getD k []) (DualAlpha.Spec.cand (memT C) (nearB C) k) := by
  have h0 := level0_rep C
  have h0c : Rep C 0 (DualAlpha.level0 C) (DualAlpha.Spec.cand (memT C) (nearB C) 0) := by
    have : DualAlpha.Spec.cand (memT C) (nearB C) 0 = DualAlpha.Spec.level (memT C) (nearB C) 0 := by
      ext σ
      simp only [DualAlpha.Spec.cand, DualAlpha.Spec.level, DualAlpha.Spec.level0, Finset.mem_filter,
        Finset.mem_image, Finset.mem_univ, true_and, memT, decide_eq_true_eq]
      constructor
      · rintro ⟨x, rfl⟩; exact ⟨⟨x, rfl⟩, alphaMem_singleton C x⟩
      · rintro ⟨h, -⟩; exact h
    rw [this]; exact h0
  simp only [build] at h
  split_ifs at h with hm
  · simp only [Option.pure_def, Option.some.injEq] at h
    subst h
    intro k hk
    have : k = 0 := by omega
    subst this
    exact ⟨h0, h0c⟩
  · simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at h
    obtain ⟨L1, hL1, r, hr, rfl⟩ := h
    have hc1 := edgeCands_rep C
    have hl1 : Rep C 1 L1 (DualAlpha.Spec.level (memT C) (nearB C) 1) :=
      hc1.filterDec (decideEdge_sound hd hn _) hL1
    obtain ⟨-, -, h3⟩ := chain_rep hd hn hl1 (topDown_sound hd hn hl1 _ maxDim _) (maxDim - 1) 0 L1
      r.1 r.2 hl1 (by rw [hr])
    intro k hk
    match k with
    | 0 => exact ⟨h0, h0c⟩
    | 1 => exact ⟨hl1, hc1⟩
    | j + 2 =>
      have := h3 j (by omega)
      simp only [Nat.zero_add] at this
      rw [Nat.add_comm 2 j] at this
      exact ⟨by simpa using this.2, by simpa using this.1⟩

/-- **The compiled program computes the alpha complex.** If `build` returns (it never refuses:
no budget; `none` only for an undecided verdict, never observed), its level `k ≤ maxDim`, read as
Finsets, is exactly the set of `k`-simplices of `Alpha(p, r)` — through
`DualAlpha.Spec.delta_alpha_exact` — and it is a strictly lexicographic list without duplicates. -/
theorem build_exact (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {maxDim : ℕ} {L : Levels}
    (h : build C maxDim = some L) {k : ℕ} (hk : k ≤ maxDim) (σ : Finset (Fin C.N)) :
    σ ∈ ((L.acc.getD k []).map C.toFS).toFinset ↔ σ.card = k + 1 ∧ alphaMem C.pt C.rad σ := by
  rw [(build_rep hd hn h k hk).1.toFinset]
  exact delta_alpha_exact (oracleCorrect C) (nearCovers hd hn) k σ

theorem build_sorted (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {maxDim : ℕ} {L : Levels}
    (h : build C maxDim = some L) {k : ℕ} (hk : k ≤ maxDim) :
    (L.acc.getD k []).Pairwise (· < ·) ∧ ∀ s ∈ L.acc.getD k [], Good C k s :=
  ⟨(build_rep hd hn h k hk).1.sorted, (build_rep hd hn h k hk).1.good⟩

end DualAlpha
