/-!
# The exact data of a point configuration (runtime; Lean core only)

Everything in `DualAlpha/Exec/` imports only Lean core (no Mathlib), so the executable links only
against the Lean runtime. The theorems about these very definitions live in `DualAlpha/Proofs/`
(which import Mathlib and `DualAlpha.Spec`); proofs are erased by the compiler.

**Exact input.** A float64 configuration is a configuration of dyadic rationals. The Python side
(`src/dualalpha/verified/`) writes every coordinate as an integer `c` with one common exponent `E`
(`p = c · 2^E` exactly) and the squared radius as a fraction `r² / 4^E = r2n / r2d`. The alpha
complex is invariant under the similarity `p ↦ 2^{-E} p`, `r ↦ 2^{-E} r`
(`DualAlpha.alphaMem_smul`), so the complex of the integer configuration is the complex of the
float64 input. No `Float` enters any verified computation.
-/

namespace DualAlpha

/-- A configuration of `N` integer points in `ℤ^m` (row-major in `xs`) and the squared radius
`r² = r2n / r2d` (`r2d > 0`). -/
structure Cfg where
  N : Nat
  m : Nat
  xs : Array Int
  r2n : Int
  r2d : Int
  /-- The same coordinates as doubles, for the untrusted float hint only (never read by any
  verified computation; any value is allowed). -/
  xf : FloatArray := FloatArray.empty
deriving Inhabited

/-- `Σ_{a < n} f a` (by recursion; `n = m` is small). -/
@[specialize] def sumTo (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumTo f n + f n

namespace Cfg

/-- Coordinate `a` of point `i` (`0` outside the array: the proofs are about exactly this
function, so a malformed array is still handled — as the configuration it encodes). -/
@[inline] def c (C : Cfg) (i a : Nat) : Int := C.xs.getD (i * C.m + a) 0

/-- Coordinate `a` of `q_j = p_j − p_x`. -/
@[inline] def q (C : Cfg) (x j a : Nat) : Int := C.c j a - C.c x a

/-- `⟨q_i, q_j⟩` (relative to `x`). -/
def dq (C : Cfg) (x i j : Nat) : Int := sumTo (fun a => C.q x i a * C.q x j a) C.m

/-- `‖p_j − p_x‖²`. -/
def sq (C : Cfg) (x j : Nat) : Int := C.dq x j j

/-- **Exact `2r`-nearness**: `‖p_u − p_v‖² ≤ (2r)²`, i.e. `r2d · ‖p_v − p_u‖² ≤ 4 · r2n`. -/
def near (C : Cfg) (u v : Nat) : Bool := decide (C.r2d * C.sq u v ≤ 4 * C.r2n)

/-- The `2r`-neighbours of `x` (every `j ≠ x` within `2r`), increasing. -/
def ball (C : Cfg) (x : Nat) : List Nat :=
  (List.range C.N).filter (fun j => j != x && C.near x j)

end Cfg

end DualAlpha
