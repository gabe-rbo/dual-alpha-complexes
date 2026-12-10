import Mathlib
import DualAlpha.Spec.Delta
import DualAlpha.Spec.Alpha
import DualAlpha.Spec.Chain
import DualAlpha.Spec.Events
import DualAlpha.Spec.Sorted

/-!
# Model instances: the hypotheses are satisfiable, the procedure runs

* `ripsMem` / `ripsNear` — a **computable** oracle on rational points (`Fin N → ℚ`, the
  Vietoris–Rips predicate truncated at a cardinality) that satisfies `FaceClosed` and `Local`:
  the delta theorems are not vacuous, and `level`, `deltaStep` compile and run (`#eval` below).
* `alpha_model_edge`, `alpha_model_not_edge` — a concrete alpha configuration on the line.
* `DualAlpha.Spec.oracle_assumptions_satisfiable` (in `Alpha`) and `DualAlpha.Spec.secantBound_id` (in `Chain`)
  cover the remaining hypotheses.
-/

namespace DualAlpha.Spec

/-- A computable oracle: rational points on a line, Rips at scale `s`, at most `c` vertices. -/
def ripsMem {N : ℕ} (q : Fin N → ℚ) (s : ℚ) (c : ℕ) (σ : Finset (Fin N)) : Bool :=
  decide (σ.card ≤ c ∧ ∀ u ∈ σ, ∀ v ∈ σ, |q u - q v| ≤ s)

def ripsNear {N : ℕ} (q : Fin N → ℚ) (s : ℚ) (u v : Fin N) : Bool := decide (|q u - q v| ≤ s)

theorem ripsMem_faceClosed {N : ℕ} (q : Fin N → ℚ) (s : ℚ) (c : ℕ) :
    FaceClosed (ripsMem q s c) := by
  intro σ τ _ hsub h
  simp only [ripsMem, decide_eq_true_eq] at h ⊢
  exact ⟨(Finset.card_le_card hsub).trans h.1, fun u hu v hv => h.2 u (hsub hu) v (hsub hv)⟩

theorem ripsMem_local {N : ℕ} (q : Fin N → ℚ) (s : ℚ) (c : ℕ) :
    Local (ripsMem q s c) (ripsNear q s) := by
  intro σ h u hu v hv _
  simp only [ripsMem, decide_eq_true_eq] at h
  simp [ripsNear, h.2 u hu v hv]

/-- Five points on a line. -/
def demoPts : Fin 5 → ℚ := ![0, 1, 2, 5, 6]

/-- The model's level `k` is the from-scratch complex (an instance of `level_eq_spec`). -/
theorem demo_exact (k : ℕ) :
    level (ripsMem demoPts 1 3) (ripsNear demoPts 1) k = spec (ripsMem demoPts 1 3) k :=
  level_eq_spec (ripsMem_faceClosed _ _ _) (ripsMem_local _ _ _) k

-- The procedure runs (compiled code): the edges and triangles of the model.
#eval (level (ripsMem demoPts 1 3) (ripsNear demoPts 1) 1).card   -- 3 edges: 01, 12, 34
#eval (level (ripsMem demoPts 2 3) (ripsNear demoPts 2) 2).card   -- 1 triangle: 012
#eval ((deltaStep (ripsMem demoPts 2 3) (ripsNear demoPts 2) 2 100
    (fun k => level (ripsMem demoPts 1 3) (ripsNear demoPts 1) k)).map
    (fun R => ((R 1).inserted.card, (R 1).deleted.card, (R 2).inserted.card)))
#eval (deltaStep (ripsMem demoPts 2 3) (ripsNear demoPts 2) 2 5 (fun _ => ∅)).isSome  -- false: budget
#eval isinSorted [1, 2, 2, 5, 7] [2, 3, 7]

/-! ## A concrete alpha configuration: `0, 1, 3` on the line at `r = 1/2`. -/

def alphaPts : Fin 3 → ℝ := ![0, 1, 3]

theorem alpha_model_edge : alphaMem alphaPts (1 / 2) {0, 1} := by
  refine ⟨1 / 2, fun v hv => ?_⟩
  simp only [Finset.mem_insert, Finset.mem_singleton] at hv
  rcases hv with rfl | rfl <;>
  · refine ⟨by norm_num [alphaPts, Real.dist_eq, abs_of_pos], fun z => ?_⟩
    fin_cases z <;> norm_num [alphaPts, Real.dist_eq, abs_of_pos, abs_of_neg]

theorem alpha_model_not_edge : ¬ alphaMem alphaPts (1 / 2) {1, 2} := by
  intro h
  have := alphaMem_local h (u := 1) (v := 2) (by simp) (by simp)
  norm_num [alphaPts, Real.dist_eq] at this

end DualAlpha.Spec
