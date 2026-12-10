import Mathlib
import DualAlpha.Spec.Alpha

/-!
# The alpha complex is invariant under similarities (`alphaMem_smul`)

The executable works on the integer configuration `c = p / 2^E` at radius `r / 2^E` (every
float64 is a dyadic rational, `src/dualalpha/verified/binding.py`). This lemma says that is the same
complex as the float64 input's: scaling all points and the radius by `c > 0` does not change
membership.
-/

namespace DualAlpha

open DualAlpha.Spec

theorem alphaMem_smul {ι E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {p : ι → E}
    {r c : ℝ} (hc : 0 < c) {σ : Finset ι} :
    alphaMem (fun i => c • p i) (c * r) σ ↔ alphaMem p r σ := by
  have key : ∀ (y : E) (i : ι), dist y (c • p i) = c * dist (c⁻¹ • y) (p i) := by
    intro y i
    conv_lhs => rw [show y = c • (c⁻¹ • y) by rw [smul_smul, mul_inv_cancel₀ hc.ne', one_smul]]
    rw [dist_smul₀, Real.norm_of_nonneg hc.le]
  constructor
  · rintro ⟨y, hy⟩
    refine ⟨c⁻¹ • y, fun v hv => ?_⟩
    obtain ⟨h1, h2⟩ := hy v hv
    refine ⟨?_, fun z => ?_⟩
    · rw [key] at h1; exact le_of_mul_le_mul_left h1 hc
    · have := h2 z; rw [key, key] at this; exact le_of_mul_le_mul_left this hc
  · rintro ⟨y, hy⟩
    refine ⟨c • y, fun v hv => ?_⟩
    obtain ⟨h1, h2⟩ := hy v hv
    simp only [dist_smul₀, Real.norm_of_nonneg hc.le]
    exact ⟨mul_le_mul_of_nonneg_left h1 hc.le, fun z => mul_le_mul_of_nonneg_left (h2 z) hc.le⟩

end DualAlpha
