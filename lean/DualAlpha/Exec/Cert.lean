import DualAlpha.Exec.Basic

/-!
# Exact certificates for one QP verdict (runtime; the verified part of the decider)

For a simplex `σ` with smallest vertex `x` and a constraint set `Z`, the QP of
`DualAlpha.Spec.qpFeasible` asks for `y` with `‖y − p_x‖ ≤ r`, equidistant from `σ`, and at least as
close to `x` as to every `z ∈ Z`. In the variable `e = y − p_x`, with `q_j = p_j − p_x`:
`2⟨e, q_v⟩ = ‖q_v‖²` (`v ∈ σ`), `2⟨e, q_z⟩ ≤ ‖q_z‖²` (`z ∈ Z`), `‖e‖² ≤ r²`.

A **certificate** is a list of integer coefficients `c_j` on vertices and a denominator
`den > 0`; it defines `E = Σ c_j q_j ∈ ℤ^m` and `e = E / den`.

* `checkAccept` — `e` is a witness: every constraint holds exactly (cleared of denominators).
  Sound by `DualAlpha.Spec.qp_of_witness` (`DualAlpha.checkAccept_sound`).
* `checkReject` — the multipliers `μ_j = −c_j / den` (free on `σ`, `≥ 0` elsewhere) have a dual
  value `−‖Σ μ q‖² − Σ μ ‖q‖² = (den · Σ c_j ‖q_j‖² − ‖E‖²) / den²` above `r²`. Sound for ANY
  coefficients by weak duality, `DualAlpha.Spec.not_qp_of_dual` (`DualAlpha.checkReject_sound`).

Both are integer arithmetic only (`Int`, arbitrary precision): `O((|σ| + |Z|) · m)` per check.
How the certificate was found (`DualAlpha.Solver`) is irrelevant to soundness.
-/

namespace DualAlpha

/-- A certificate: `(vertex, coefficient)` pairs and a common denominator. -/
structure Cert where
  coef : List (Nat × Int)
  den : Int
deriving Inhabited, Repr

namespace Cfg

/-- Coordinate `a` of `E = Σ c_j q_j`. -/
def evec (C : Cfg) (x : Nat) (coef : List (Nat × Int)) (a : Nat) : Int :=
  (coef.map (fun p => p.2 * C.q x p.1 a)).sum

/-- `E` as an array (computed once per check). -/
def eArr (C : Cfg) (x : Nat) (coef : List (Nat × Int)) : Array Int :=
  ((List.range C.m).map (C.evec x coef)).toArray

/-- `⟨q_j, E⟩`. -/
def dotE (C : Cfg) (x : Nat) (E : Array Int) (j : Nat) : Int :=
  sumTo (fun a => C.q x j a * E.getD a 0) C.m

/-- `‖E‖²`. -/
def normE (C : Cfg) (E : Array Int) : Int := sumTo (fun a => E.getD a 0 * E.getD a 0) C.m

/-- **Acceptance check** (a witness point): `den > 0`; `2⟨q_v, E⟩ = den ‖q_v‖²` for every vertex
`v` of `s`; `2⟨q_z, E⟩ ≤ den ‖q_z‖²` for every `z ∈ Z`; `r2d ‖E‖² ≤ r2n den²`. -/
def checkAccept (C : Cfg) (s : List Nat) (x : Nat) (Z : List Nat) (k : Cert) : Bool :=
  let E := C.eArr x k.coef
  decide (0 < k.den) &&
  s.all (fun v => 2 * C.dotE x E v == k.den * C.sq x v) &&
  Z.all (fun z => decide (2 * C.dotE x E z ≤ k.den * C.sq x z)) &&
  decide (C.r2d * C.normE E ≤ C.r2n * (k.den * k.den))

/-- **Rejection check** (weak duality): `den > 0`; the coefficient vertices are distinct, `< N`,
and every coefficient on a vertex outside `s` is `≤ 0`;
`r2n den² < r2d (den Σ c_j ‖q_j‖² − ‖E‖²)`. -/
def checkReject (C : Cfg) (s : List Nat) (x : Nat) (k : Cert) : Bool :=
  let E := C.eArr x k.coef
  decide (0 < k.den) &&
  decide (k.coef.map Prod.fst).Nodup &&
  k.coef.all (fun p => decide (p.1 < C.N) && (s.contains p.1 || decide (p.2 ≤ 0))) &&
  decide (C.r2n * (k.den * k.den) <
    C.r2d * (k.den * (k.coef.map (fun p => p.2 * C.sq x p.1)).sum - C.normE E))

end Cfg

end DualAlpha
