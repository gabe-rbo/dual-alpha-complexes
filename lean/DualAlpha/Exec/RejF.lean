import DualAlpha.Exec.Trunc

/-!
# The machine-integer filter of the rejection check (runtime; Lean core only)

`checkReject` (weak duality) evaluates `r2n den² < r2d (den Σ c_j ‖q_j‖² − ‖Σ c_j q_j‖²)` on the
exact ~100-bit coordinates: every operation is a GMP allocation. With **small** coefficients
(`|c_j| ≤ 2^10`, `den ≤ 2^10`, at most 16 of them, `m ≤ 16`) the same inequality is first
evaluated on the **coarse coordinates** `q̂ = ct2_j − ct2_x` (`ct2 = ⌊c / U⌋`, `U = 2^(w+s)`,
`|q̂| ≤ 2^15` checked) in `Int64` with a proved error bound
(`DualAlpha.rejF_sound`: with `q = U q̂ + δ`, `|δ| < U`,
`den Σ c_j ‖q_j‖² − ‖E‖² ≥ U² (den Â − Q̂ − den Err₁ − Err₂)`), and `r²` in coarse units rounded
down (`rho`). A passing filter is a passing `checkReject` (`checkRejectF_sound`); otherwise the
caller runs the exact check.
-/

namespace DualAlpha

namespace Trunc

/-- `q̂_j,a = ct2[v·m + a] − ct2[x·m + a]` (an `Int`; small when the guards pass). -/
@[inline] def qh (T : Trunc) (m x v a : Nat) : Int := T.ct2.getD (v * m + a) 0 - T.ct2.getD (x * m + a) 0

/-- The guards: sizes and magnitudes under which no `Int64` operation of `rejF` can overflow. -/
def rejGuard (T : Trunc) (m x : Nat) (vs : Array Nat) (cs : Array Int) (den : Int) : Bool :=
  decide (m ≤ 16) && decide (vs.size ≤ 16) && decide (cs.size = vs.size) &&
  decide (0 < den) && decide (den ≤ 2 ^ 10) && decide (0 ≤ T.rho) && decide (T.rho ≤ 2 ^ 30) &&
  cs.all (fun c => decide (c.natAbs ≤ 2 ^ 10)) &&
  (List.range vs.size).all (fun j => (List.range m).all (fun a =>
    decide ((T.qh m x (vs.getD j 0) a).natAbs ≤ 2 ^ 15)))

/-- **The filter** (`Int64`): `den² (ρ + 1) + Err₂ + den Err₁ ≤ den Â − Q̂`, where
`Â = Σ_j c_j ‖q̂_j‖²`, `Ê_a = Σ_j c_j q̂_j,a`, `Q̂ = ‖Ê‖²`, `S = Σ_j |c_j|`,
`Err₁ = Σ_j |c_j| Σ_a (2|q̂_j,a| + 1)`, `Err₂ = Σ_a (2|Ê_a| S + S²)`. -/
def rejF (T : Trunc) (m x : Nat) (vs : Array Nat) (cs : Array Int) (den : Int) : Bool :=
  if T.rejGuard m x vs cs den then
    let n := vs.size
    let c := fun (j : Nat) => Int64.ofInt (cs.getD j 0)
    let q := fun (j a : Nat) => Int64.ofInt (T.qh m x (vs.getD j 0) a)
    let A := sum64 (fun j => c j * sum64 (fun a => q j a * q j a) m 0) n 0
    let Eh := fun (a : Nat) => sum64 (fun j => c j * q j a) n 0
    let Q2 := sum64 (fun a => Eh a * Eh a) m 0
    let S := sum64 (fun j => abs64 (c j)) n 0
    let Err1 := sum64 (fun j => abs64 (c j) * sum64 (fun a => 2 * abs64 (q j a) + 1) m 0) n 0
    let Err2 := sum64 (fun a => 2 * abs64 (Eh a) * S + S * S) m 0
    let d := Int64.ofInt den
    d * d * (Int64.ofInt T.rho + 1) + Err2 + d * Err1 ≤ d * A - Q2
  else false

end Trunc

/-- **Rejection check through the filter**: the structural conditions of `checkReject`
(exactly), then `rejF` on the coefficients. Implies `checkReject` (`checkRejectF_sound`). -/
def Cfg.checkRejectF (C : Cfg) (T : Trunc) (s : List Nat) (x : Nat) (k : Cert) : Bool :=
  decide (0 < k.den) &&
  decide (k.coef.map Prod.fst).Nodup &&
  k.coef.all (fun p => decide (p.1 < C.N) && (s.contains p.1 || decide (p.2 ≤ 0))) &&
  T.rejF C.m x (k.coef.map Prod.fst).toArray (k.coef.map Prod.snd).toArray k.den

end DualAlpha
