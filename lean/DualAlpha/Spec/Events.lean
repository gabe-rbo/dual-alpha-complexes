import Mathlib
import DualAlpha.Spec.Delta

/-!
# Classifying the edge events of a delta step is a partition

An edge that changed between `A_{l-1}` and `A_l` (`glue`: inserted, `tear`: deleted) is
* a **crossing gluing**: `d_{l-1} > t_{l-1}` and `d_l ≤ t_l`;
* a **crossing tear**: `d_{l-1} ≤ t_{l-1}` and `d_l > t_l`;
* **unexplained** otherwise; and every event of a step whose thresholds are not valid is **invalid**.

Here `d_l` is a reference distance of the pair (e.g. in a fixed ambient space) and `t_l = 2 r_l`
the candidate threshold of step `l`. Distances and thresholds live in any linear order `α` (`ℚ`
for an exact executable version; `tPrev = t_{l-1}`, `tCur = t_l`). Everything here is computable.

* `classify_partition` — exactly one of the three classes; `crossingMask`/`unexplainedMask` are
  disjoint, exhaustive on valid steps, both false on invalid ones (`masks_*`).
* `glue_tear_exclusive` — the two crossing rules exclude each other on the same pair; with
  `DualAlpha.Spec.record_inserted_disjoint_deleted` an edge is never both a gluing and a tear.
* `far_split` — **the far criterion composes**: for any predicate `far` applied on top, the far
  events of a valid step split into far-crossing + far-unexplained (counts add up).
* `far_of_adj` — the graph form of a far criterion (`≥ hops` apart or disconnected in
  the other complex's 1-skeleton) never marks an edge of that skeleton as far (`hops ≥ 2`).
-/

namespace DualAlpha.Spec

/-- The kind of a changed edge. -/
inductive EdgeKind
  | glue
  | tear
  deriving DecidableEq, Repr

/-- The class of an event. -/
inductive EventClass
  | crossing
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

/-- The class of one event. -/
def classifyEvent (valid : Bool) (kind : EdgeKind) (tPrev tCur dPrev dCur : α) : EventClass :=
  if valid then (if crosses kind tPrev tCur dPrev dCur then .crossing else .unexplained)
  else .invalid

/-- Mask of the crossing events. -/
def crossingMask (valid : Bool) (kind : EdgeKind) (tPrev tCur dPrev dCur : α) : Bool :=
  valid && decide (crosses kind tPrev tCur dPrev dCur)

/-- Mask of the unexplained events. -/
def unexplainedMask (valid : Bool) (kind : EdgeKind) (tPrev tCur dPrev dCur : α) : Bool :=
  valid && !decide (crosses kind tPrev tCur dPrev dCur)

variable (valid : Bool) (kind : EdgeKind) (tPrev tCur dPrev dCur : α)

theorem classify_crossing_iff :
    classifyEvent valid kind tPrev tCur dPrev dCur = .crossing ↔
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
    (classifyEvent valid kind tPrev tCur dPrev dCur = .crossing ∨
      classifyEvent valid kind tPrev tCur dPrev dCur = .unexplained ∨
      classifyEvent valid kind tPrev tCur dPrev dCur = .invalid) ∧
    ¬ (classifyEvent valid kind tPrev tCur dPrev dCur = .crossing ∧
      classifyEvent valid kind tPrev tCur dPrev dCur = .unexplained) := by
  unfold classifyEvent; split_ifs <;> simp

/-- The masks are disjoint. -/
theorem masks_disjoint :
    ¬ (crossingMask valid kind tPrev tCur dPrev dCur = true ∧
      unexplainedMask valid kind tPrev tCur dPrev dCur = true) := by
  simp [crossingMask, unexplainedMask]; tauto

/-- On a valid step the masks are exhaustive (`unexplained = ¬crossing`). -/
theorem masks_exhaustive (h : valid = true) :
    crossingMask valid kind tPrev tCur dPrev dCur = true ∨
      unexplainedMask valid kind tPrev tCur dPrev dCur = true := by
  simp [crossingMask, unexplainedMask, h]; tauto

/-- On an invalid step both masks are false. -/
theorem masks_invalid (h : valid = false) :
    crossingMask valid kind tPrev tCur dPrev dCur = false ∧
      unexplainedMask valid kind tPrev tCur dPrev dCur = false := by
  simp [crossingMask, unexplainedMask, h]

/-- The masks agree with the class. -/
theorem crossingMask_iff :
    crossingMask valid kind tPrev tCur dPrev dCur = true ↔
      classifyEvent valid kind tPrev tCur dPrev dCur = .crossing := by
  rw [classify_crossing_iff]; simp [crossingMask]

/-- A crossing gluing and a crossing tear exclude each other on the same pair. -/
theorem glue_tear_exclusive :
    ¬ (crosses .glue tPrev tCur dPrev dCur ∧ crosses .tear tPrev tCur dPrev dCur) := by
  simp only [crosses]
  rintro ⟨⟨h1, -⟩, h2, -⟩
  exact absurd h2 (not_le.2 h1)

/-- **The far criterion composes**: on a valid step the far events split into far crossing events
and far unexplained events. -/
theorem far_split {ι : Type*} (Ev : Finset ι) (far : ι → Prop) [DecidablePred far]
    (kind : ι → EdgeKind) (tP tC : α) (dP dC : ι → α) :
    (Ev.filter far).card =
      ((Ev.filter far).filter (fun e => crosses (kind e) tP tC (dP e) (dC e))).card +
      ((Ev.filter far).filter (fun e => ¬ crosses (kind e) tP tC (dP e) (dC e))).card :=
  (Finset.card_filter_add_card_filter_not _).symm

/-- Filters commute: far-then-crossing equals crossing-then-far. -/
theorem far_filter_comm {ι : Type*} (Ev : Finset ι) (far tab : ι → Prop) [DecidablePred far]
    [DecidablePred tab] :
    (Ev.filter far).filter tab = (Ev.filter tab).filter far := Finset.filter_comm _ _ _

/-- A far criterion on a graph `G` (the other complex's 1-skeleton): disconnected, or
at least `hops` apart. -/
def far {V : Type*} (G : SimpleGraph V) (hops : ℕ) (u v : V) : Prop :=
  ¬ G.Reachable u v ∨ hops ≤ G.dist u v

/-- An edge of the other skeleton is never far (for `hops ≥ 2`). -/
theorem far_of_adj {V : Type*} {G : SimpleGraph V} {hops : ℕ} (hh : 2 ≤ hops) {u v : V}
    (h : G.Adj u v) : ¬ far G hops u v := by
  rintro (h1 | h2)
  · exact h1 h.reachable
  · rw [SimpleGraph.dist_eq_one_iff_adj.2 h] at h2; omega

end DualAlpha.Spec
