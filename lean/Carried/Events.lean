import Mathlib
import Carried.Delta

/-!
# The lens-independent event classification is a partition

The formal counterpart of the origin repository's event classifier,
`classify_or_invalid` and `event_mask` (rule of 9 Dec 2026). An edge that changed between
`A_{l-1}` and `A_l` (`glue`: inserted, `tear`: deleted) is
* a **TabPFN gluing**: `d_{l-1} > 2 r^D_{l-1}` and `d_l ≤ 2 r^D_l`;
* a **TabPFN tear**: `d_{l-1} ≤ 2 r^D_{l-1}` and `d_l > 2 r^D_l`;
* **unexplained** otherwise; and every event of a state whose radii are not valid is **invalid**.

Distances and thresholds live in any linear order `α` (`ℚ` for an exact executable version; the
thresholds `tPrev = 2 r^D_{l-1}`, `tCur = 2 r^D_l`). Everything here is computable.

* `classify_partition` — exactly one of the three classes; `tabpfnMask`/`unexplainedMask` are
  disjoint, exhaustive on valid states, both false on invalid ones (`masks_*`).
* `glue_tear_exclusive` — the two TabPFN rules exclude each other on the same pair; with
  `Carried.record_inserted_disjoint_deleted` an edge is never both a gluing and a tear.
* `far_split` — **the far criterion composes**: for any predicate `far` applied on top, the far
  events of a valid state split into far-TabPFN + far-unexplained (counts add up).
* `far_of_adj` — the graph form of notebook 3's far criterion (`≥ hops` apart or disconnected in
  the other complex's 1-skeleton) never marks an edge of that skeleton as far (`hops ≥ 2`).
-/

namespace Carried

/-- The kind of a changed edge. -/
inductive EdgeKind
  | glue
  | tear
  deriving DecidableEq, Repr

/-- The class of an event. -/
inductive EventClass
  | tabpfn
  | unexplained
  | invalid
  deriving DecidableEq, Repr

variable {α : Type*} [LinearOrder α]

/-- The threshold crossing of the original-space distance. -/
def crosses (kind : EdgeKind) (tPrev tCur dPrev dCur : α) : Prop :=
  match kind with
  | .glue => tPrev < dPrev ∧ dCur ≤ tCur
  | .tear => dPrev ≤ tPrev ∧ tCur < dCur

instance (kind : EdgeKind) (tPrev tCur dPrev dCur : α) :
    Decidable (crosses kind tPrev tCur dPrev dCur) := by
  cases kind <;> unfold crosses <;> infer_instance

/-- `classify_or_invalid`, one event. -/
def classifyEvent (valid : Bool) (kind : EdgeKind) (tPrev tCur dPrev dCur : α) : EventClass :=
  if valid then (if crosses kind tPrev tCur dPrev dCur then .tabpfn else .unexplained)
  else .invalid

/-- `event_mask(..., "tabpfn")` -/
def tabpfnMask (valid : Bool) (kind : EdgeKind) (tPrev tCur dPrev dCur : α) : Bool :=
  valid && decide (crosses kind tPrev tCur dPrev dCur)

/-- `event_mask(..., "unexplained")` -/
def unexplainedMask (valid : Bool) (kind : EdgeKind) (tPrev tCur dPrev dCur : α) : Bool :=
  valid && !decide (crosses kind tPrev tCur dPrev dCur)

variable (valid : Bool) (kind : EdgeKind) (tPrev tCur dPrev dCur : α)

theorem classify_tabpfn_iff :
    classifyEvent valid kind tPrev tCur dPrev dCur = .tabpfn ↔
      valid = true ∧ crosses kind tPrev tCur dPrev dCur := by
  unfold classifyEvent; split_ifs <;> simp_all

theorem classify_unexplained_iff :
    classifyEvent valid kind tPrev tCur dPrev dCur = .unexplained ↔
      valid = true ∧ ¬ crosses kind tPrev tCur dPrev dCur := by
  unfold classifyEvent; split_ifs <;> simp_all

theorem classify_invalid_iff :
    classifyEvent valid kind tPrev tCur dPrev dCur = .invalid ↔ valid = false := by
  unfold classifyEvent; split_ifs <;> simp_all

/-- **Partition**: every event is in exactly one class. -/
theorem classify_partition :
    (classifyEvent valid kind tPrev tCur dPrev dCur = .tabpfn ∨
      classifyEvent valid kind tPrev tCur dPrev dCur = .unexplained ∨
      classifyEvent valid kind tPrev tCur dPrev dCur = .invalid) ∧
    ¬ (classifyEvent valid kind tPrev tCur dPrev dCur = .tabpfn ∧
      classifyEvent valid kind tPrev tCur dPrev dCur = .unexplained) := by
  unfold classifyEvent; split_ifs <;> simp

/-- The masks are disjoint. -/
theorem masks_disjoint :
    ¬ (tabpfnMask valid kind tPrev tCur dPrev dCur = true ∧
      unexplainedMask valid kind tPrev tCur dPrev dCur = true) := by
  simp [tabpfnMask, unexplainedMask]; tauto

/-- On a valid state the masks are exhaustive (`unexplained = ~tabpfn`). -/
theorem masks_exhaustive (h : valid = true) :
    tabpfnMask valid kind tPrev tCur dPrev dCur = true ∨
      unexplainedMask valid kind tPrev tCur dPrev dCur = true := by
  simp [tabpfnMask, unexplainedMask, h]; tauto

/-- On an invalid state both masks are false. -/
theorem masks_invalid (h : valid = false) :
    tabpfnMask valid kind tPrev tCur dPrev dCur = false ∧
      unexplainedMask valid kind tPrev tCur dPrev dCur = false := by
  simp [tabpfnMask, unexplainedMask, h]

/-- The masks agree with the class. -/
theorem tabpfnMask_iff :
    tabpfnMask valid kind tPrev tCur dPrev dCur = true ↔
      classifyEvent valid kind tPrev tCur dPrev dCur = .tabpfn := by
  rw [classify_tabpfn_iff]; simp [tabpfnMask]

/-- A TabPFN gluing and a TabPFN tear exclude each other on the same pair. -/
theorem glue_tear_exclusive :
    ¬ (crosses .glue tPrev tCur dPrev dCur ∧ crosses .tear tPrev tCur dPrev dCur) := by
  simp only [crosses]
  rintro ⟨⟨h1, -⟩, h2, -⟩
  exact absurd h2 (not_le.2 h1)

/-- **The far criterion composes**: on a valid state the far events split into far TabPFN events
and far unexplained events. -/
theorem far_split {ι : Type*} (Ev : Finset ι) (far : ι → Prop) [DecidablePred far]
    (kind : ι → EdgeKind) (tP tC : α) (dP dC : ι → α) :
    (Ev.filter far).card =
      ((Ev.filter far).filter (fun e => crosses (kind e) tP tC (dP e) (dC e))).card +
      ((Ev.filter far).filter (fun e => ¬ crosses (kind e) tP tC (dP e) (dC e))).card :=
  (Finset.card_filter_add_card_filter_not _).symm

/-- Filters commute: far-then-TabPFN equals TabPFN-then-far. -/
theorem far_filter_comm {ι : Type*} (Ev : Finset ι) (far tab : ι → Prop) [DecidablePred far]
    [DecidablePred tab] :
    (Ev.filter far).filter tab = (Ev.filter tab).filter far := Finset.filter_comm _ _ _

/-- Notebook 3's far criterion on a graph `G` (the other complex's 1-skeleton): disconnected, or
at least `hops` apart. -/
def far {V : Type*} (G : SimpleGraph V) (hops : ℕ) (u v : V) : Prop :=
  ¬ G.Reachable u v ∨ hops ≤ G.dist u v

/-- An edge of the other skeleton is never far (for `hops ≥ 2`). -/
theorem far_of_adj {V : Type*} {G : SimpleGraph V} {hops : ℕ} (hh : 2 ≤ hops) {u v : V}
    (h : G.Adj u v) : ¬ far G hops u v := by
  rintro (h1 | h2)
  · exact h1 h.reachable
  · rw [SimpleGraph.dist_eq_one_iff_adj.2 h] at h2; omega

end Carried
