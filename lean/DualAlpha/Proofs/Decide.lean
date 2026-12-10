import DualAlpha.Proofs.Cert
import DualAlpha.Exec.Delta

/-!
# The decider is sound (`decideWith_sound`)

`Cfg.decideWith Z s` returns `some true` only through a passing `checkAccept`, `some false` only
through a passing `checkReject`. With a constraint set `Z` containing every alpha neighbour of
the smallest vertex (`CoversAlpha`), a returned verdict **is** alpha membership:

* accept: `checkAccept_sound` gives the QP over `Z`; `DualAlpha.Spec.qp_restrict_alpha` lifts it to all
  constraints; `DualAlpha.Spec.alphaMem_iff_qp` turns it into membership;
* reject: `checkReject_sound` (no hypothesis on `Z` needed).

`ball_covers` and `anb_covers` (in `DualAlpha.Proofs.Levels`) discharge `CoversAlpha` for the two
constraint sets the code uses (the exact `2r`-ball — `DualAlpha.Spec.alphaMem_local` — and the alpha
neighbours read off the exact edge level).
-/

namespace DualAlpha

open DualAlpha.Spec

variable {C : Cfg}

theorem alphaMem_singleton (C : Cfg) (x : Fin C.N) : alphaMem C.pt C.rad {x} := by
  refine ⟨C.pt x, fun v hv => ?_⟩
  rw [Finset.mem_singleton.1 hv]
  exact ⟨by simpa using C.rad_nonneg, fun z => by simp⟩

theorem toFS_singleton (C : Cfg) (x : Fin C.N) : C.toFS [x.val] = {x} := by
  ext i; simp [Fin.ext_iff]

theorem verdict_true (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {s : List ℕ} {x : Fin C.N}
    {Z : List ℕ} {ko : Option Cert} (h : C.verdict s x Z ko = some true) :
    qpFeasible C.pt C.rad x (C.toFS s) {z | z.val ∈ Z} := by
  cases ko with
  | none => cases h
  | some k =>
    simp only [Cfg.verdict] at h
    split_ifs at h with h1 h2
    · exact checkAccept_sound hd hn h1
    · simp at h

theorem verdict_false (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {s : List ℕ} {x : Fin C.N}
    (hx : x.val ∈ s) {Z : List ℕ} {ko : Option Cert} (h : C.verdict s x Z ko = some false) :
    ¬ alphaMem C.pt C.rad (C.toFS s) := by
  cases ko with
  | none => cases h
  | some k =>
    simp only [Cfg.verdict] at h
    split_ifs at h with h1 h2
    · simp at h
    · exact checkReject_sound hd hn hx h2

/-- `Z` contains every alpha neighbour of `x` (other than `x`). -/
def CoversAlpha (C : Cfg) (x : Fin C.N) (Z : List ℕ) : Prop :=
  ∀ j : Fin C.N, alphaMem C.pt C.rad {x, j} → j = x ∨ j.val ∈ Z

theorem qp_insert_self {ι E : Type*} [PseudoMetricSpace E] {p : ι → E} {r : ℝ} {x : ι}
    {σ : Finset ι} {Z : Set ι} (h : qpFeasible p r x σ Z) : qpFeasible p r x σ (insert x Z) := by
  obtain ⟨y, h1, h2, h3⟩ := h
  refine ⟨y, h1, h2, fun z hz => ?_⟩
  rcases hz with rfl | hz
  · exact le_rfl
  · exact h3 z hz

/-- **Soundness of the decider**: a verdict of `decideWith Z (x :: rest)` is alpha membership of
the simplex, when `Z` covers the alpha neighbours of `x`. -/
theorem decideWith_sound (hd : 0 < C.r2d) (hn : 0 ≤ C.r2n) {Z : List ℕ} {x : Fin C.N}
    {rest : List ℕ} (hZ : CoversAlpha C x Z) {b : Bool}
    (h : C.decideWith Z (x.val :: rest) = some b) :
    (b = true ↔ alphaMem C.pt C.rad (C.toFS (x.val :: rest))) := by
  cases rest with
  | nil =>
    simp only [Cfg.decideWith, Option.some.injEq] at h
    subst h
    simp only [true_iff, toFS_singleton]
    exact alphaMem_singleton C x
  | cons y ys =>
    have key : ∃ ko, C.verdict (x.val :: y :: ys) x.val Z ko = some b := by
      simp only [Cfg.decideWith] at h
      split at h
      · next b' hb => exact ⟨_, hb.trans h⟩
      · exact ⟨_, h⟩
    obtain ⟨ko, hko⟩ := key
    have hxs : x ∈ C.toFS (x.val :: y :: ys) := Cfg.mem_toFS.2 List.mem_cons_self
    cases b with
    | false =>
      simp only [Bool.false_eq_true, false_iff]
      exact verdict_false hd hn List.mem_cons_self hko
    | true =>
      simp only [true_iff]
      have hq := qp_insert_self (verdict_true hd hn hko)
      rw [alphaMem_iff_qp hxs]
      refine (qp_restrict_alpha C.rad_nonneg hxs ?_).1 hq
      intro j hj
      rcases hZ j hj with rfl | hj'
      · exact Set.mem_insert _ _
      · exact Set.mem_insert_of_mem _ hj'

end DualAlpha
