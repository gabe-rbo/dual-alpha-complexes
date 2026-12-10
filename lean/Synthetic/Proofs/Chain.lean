import Synthetic.Proofs.Record
import Synthetic.Exec.Chain

/-!
# The parallel chain is the sequential iteration of `deltaStep` (`chainPar_eq`)

The chain mode builds the complexes of a window of states as tasks and records them in order
(`chainPar`). Since a task's value is its function's value (`Task.get (Task.spawn f) = f ()`, the
logical model of `Task`) and `deltaStep C maxDim prev = deltaStepOf C maxDim (build C maxDim) prev`
(`deltaStep_eq`), its result is `chainSeq`: `deltaStep` state after state, the previous complex
as the next `prev`. So `deltaStep_spec` holds for every state of the compiled chain.
-/

namespace Synthetic

theorem deltaStep_eq (C : Cfg) (maxDim : ℕ) (prev : Array (List (List ℕ))) :
    deltaStep C maxDim prev = deltaStepOf C maxDim (build C maxDim) prev := rfl

theorem spawnBuild_get (maxDim : ℕ) (C : Cfg) :
    (spawnBuild maxDim C).2.get = build C maxDim := rfl

theorem refill_map (maxDim : ℕ) (Ws rest : List Cfg) :
    refill maxDim (Ws.map (spawnBuild maxDim)) rest = (Ws ++ rest.take 1).map (spawnBuild maxDim) := by
  simp [refill]

/-- The invariant of `chainGo`: with the window `Ws` (built by `spawnBuild`) and the waiting
states `rest`, it continues the sequential chain over `Ws ++ rest`. -/
theorem chainGo_eq {β : Type} (f : β → Levels → List Rec → β) (maxDim : ℕ) :
    ∀ (n : ℕ) (Ws rest : List Cfg), Ws.length + 2 * rest.length ≤ n → (Ws = [] → rest = []) →
    ∀ (cur : Except String (Levels × List Rec)) (b : β) (i : ℕ),
    chainGo f maxDim (Ws.map (spawnBuild maxDim)) rest cur b i =
      match cur with
      | .error e => (b, i, some e)
      | .ok (L, recs) => chainSeq f maxDim (Ws ++ rest) (nextPrev maxDim L) (f b L recs) (i + 1) := by
  intro n
  induction n with
  | zero =>
    intro Ws rest hn hW cur b i
    have h1 : Ws = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst h1
    rw [hW rfl]
    rw [chainGo.eq_def]
    rcases cur with e | ⟨L, recs⟩ <;> simp [chainSeq]
  | succ n ih =>
    intro Ws rest hn hW cur b i
    rw [chainGo.eq_def]
    rcases cur with e | ⟨L, recs⟩
    · rfl
    · cases Ws with
      | nil => rw [hW rfl]; simp [chainSeq]
      | cons C Ws' =>
        simp only [List.map_cons]
        have key := ih (Ws' ++ rest.take 1) (rest.drop 1)
          (by simp only [List.length_append, List.length_take, List.length_drop, List.length_cons] at hn ⊢; omega)
          (by intro h; simp only [List.append_eq_nil_iff, List.take_eq_nil_iff] at h
              rcases h.2 with h | h
              · omega
              · simp [h])
          (deltaStepOf C maxDim (build C maxDim) (nextPrev maxDim L)) (f b L recs) (i + 1)
        show chainGo f maxDim (refill maxDim (Ws'.map (spawnBuild maxDim)) rest) (rest.drop 1)
          (deltaStepOf C maxDim (build C maxDim) (nextPrev maxDim L)) (f b L recs) (i + 1) = _
        rw [refill_map]
        refine key.trans ?_
        rw [List.append_assoc, List.take_append_drop, List.cons_append, chainSeq, ← deltaStep_eq]
        rfl

/-- **The parallel chain is the sequential chain**, for every window and every fold. -/
theorem chainPar_eq {β : Type} (f : β → Levels → List Rec → β) (maxDim W : ℕ) (Cs : List Cfg)
    (prev : Array (List (List ℕ))) (b : β) :
    chainPar f maxDim W Cs prev b = chainSeq f maxDim Cs prev b 0 := by
  unfold chainPar
  cases Cs with
  | nil => simp [chainSeq]
  | cons C Cs' =>
    have hw : max W 1 = (max W 1 - 1) + 1 := by omega
    rw [hw]
    simp only [List.take_succ_cons, List.drop_succ_cons, List.map_cons]
    rw [refill_map]
    rw [chainGo_eq f maxDim _ _ _ le_rfl (by
      intro h; simp only [List.append_eq_nil_iff, List.take_eq_nil_iff] at h
      rcases h.2 with h | h
      · omega
      · simp [h])]
    simp only [spawnBuild]
    rw [show deltaStepOf C maxDim (Task.spawn (prio := .dedicated) fun _ => build C maxDim).get prev
      = deltaStep C maxDim prev from rfl]
    conv_rhs => rw [chainSeq]
    rcases deltaStep C maxDim prev with e | ⟨L, recs⟩
    · rfl
    · simp only
      rw [List.append_assoc, List.take_append_drop, List.take_append_drop]

end Synthetic
