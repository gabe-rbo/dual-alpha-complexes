import Synthetic.Exec.Cert

/-!
# Truncated coordinates and the proved machine-integer filters (runtime; Lean core only)

The exact coordinates `c` are big integers (~60–110 bits for the pilot items: one common exponent
for every float64). Almost every comparison the alpha complex needs is decided with a wide margin,
so it is first evaluated on **truncated coordinates** `ct = c / 2^w` (floor), which fit in a few
dozen bits, in `Int64` arithmetic (native machine words: no allocation, no GMP), together with a
**proved error bound**. Only a comparison whose margin is below the bound is evaluated exactly in
`Int` (big integers).

* `Trunc` / `mkTrunc` — the truncation `ct`, the shift `w`, the bit bound `B` and a runtime flag
  `ok` (every `|ct| < 2^B` and `m` small enough that no `Int64` operation below can overflow:
  `Synthetic.mkTrunc_valid`);
* `nearF` — the exact `2r` test (`Cfg.near`) through the filter: **`nearF_eq`**: `nearF = near`;
* `slackGe0` — `0 ≤ den ‖q_z‖² − 2⟨E, q_z⟩` (one inequality of an acceptance certificate) through the
  filter: **`slackGe0_iff`**.

The bounds are elementary (`Synthetic/Proofs/Trunc.lean`): with `c = 2^w ct + ρ`, `0 ≤ ρ < 2^w`,
`d = c_u − c_v = 2^w d' + δ` with `|δ| < 2^w`, so `|d² − 4^w d'²| < 4^w (2|d'| + 1)`; the slack
bound is the same expansion for `‖q‖² − 2⟨e, q⟩`.
-/

namespace Synthetic

/-- Truncated coordinates: `ct[i] = xs[i] / 2^w` (floor). `ok`: every `|ct[i]| < 2^B` and
`B = bitBound m` (so every `Int64` expression of the filters stays below `2^62`). -/
structure Trunc where
  w : Nat
  B : Nat
  ct : Array Int
  ok : Bool
  /-- `⌊4 r2n / (r2d 4^w)⌋`, clamped to `[0, 2^62]` (the `2r` threshold in truncated units). -/
  R64 : Int64
  /-- `2^w` -/
  pw : Int := (2 : Int) ^ w
  /-- the extra shift of the rejection filter's coarse coordinates -/
  s : Nat := 0
  /-- coarse coordinates `ct2[i] = xs[i] / 2^(w+s)` (floor) -/
  ct2 : Array Int := #[]
  /-- `⌊r2n / (r2d 4^(w+s))⌋`: `r²` in coarse units, rounded down -/
  rho : Int := 0
deriving Inhabited

/-- The largest `B` with `m · 2^(2B+4) ≤ 2^61`: `B = (57 − ⌈log₂ m⌉) / 2`. -/
def bitBound (m : Nat) : Nat := (57 - (Nat.log2 m + 1)) / 2

/-- Build the truncation of a configuration. -/
def mkTrunc (C : Cfg) : Trunc :=
  let B := bitBound C.m
  let mx : Nat := C.xs.foldl (fun a v => max a v.natAbs) 0
  let bits := Nat.log2 mx + 1
  let w := bits - B
  let ct := C.xs.map (· / (2 : Int) ^ w)
  let ok := decide (C.m < 2 ^ 16) && ct.all (fun v => decide (v.natAbs < 2 ^ B)) &&
    decide (0 < C.r2d) && decide (0 ≤ C.r2n)
  let R : Int := 4 * C.r2n / (C.r2d * (4 : Int) ^ w)
  let R64 : Int64 := if R < 2 ^ 62 then Int64.ofInt R else Int64.ofInt (2 ^ 62)
  -- the rejection filter: coarse units with `2r ≈ 2^14` (any `s` is sound; only speed depends on it)
  let sh := (Nat.log2 R.toNat + 1) / 2 - 14
  let U : Int := (2 : Int) ^ (w + sh)
  { w := w, B := B, ct := ct, ok := ok, R64 := R64, pw := (2 : Int) ^ w,
    s := sh, ct2 := C.xs.map (· / U), rho := C.r2n / (C.r2d * (U * U)) }

namespace Trunc

/-- Truncated coordinate `a` of point `i`, as a machine integer. -/
@[inline] def t (T : Trunc) (m i a : Nat) : Int64 := Int64.ofInt (T.ct.getD (i * m + a) 0)

/-- `acc + Σ_{a<n} f a` in `Int64` (tail recursive; specialised at each use, so `f` is inlined
and nothing is boxed). Exact while the partial sums stay in range (`sum64_toInt`). -/
@[specialize] def sum64 (f : Nat → Int64) : Nat → Int64 → Int64
  | 0, acc => acc
  | n + 1, acc => sum64 f n (acc + f n)

/-- `|a|` for a machine integer. -/
@[inline] def abs64 (a : Int64) : Int64 := if a < 0 then -a else a

/-- `ct_u,a − ct_v,a` -/
@[inline] def dd (T : Trunc) (m u v a : Nat) : Int64 := T.t m u a - T.t m v a

/-- `Σ_{a<n} (ct_u,a − ct_v,a)²` -/
@[inline] def dsq (T : Trunc) (m u v n : Nat) : Int64 :=
  sum64 (fun a => T.dd m u v a * T.dd m u v a) n 0

/-- `Σ_{a<n} (2 |ct_u,a − ct_v,a| + 1)`: the error bound of `dsq`, in units of `4^w`. -/
@[inline] def derr (T : Trunc) (m u v n : Nat) : Int64 :=
  sum64 (fun a => 2 * abs64 (T.dd m u v a) + 1) n 0

/-- The filter's verdict on `near u v`: `some b` only when it is certain. -/
@[inline] def nearApprox (T : Trunc) (m u v : Nat) : Option Bool :=
  if T.ok then
    let s := T.dsq m u v m
    let e := T.derr m u v m
    if s + e ≤ T.R64 then some true
    else if T.R64 < s - e then some false
    else none
  else none

/-- `Σ_{a<n} (q'_a² − 2 f'_a q'_a)` with `q' = ct_z − ct_x` and `f'` given (`Int64`). -/
@[inline] def slackA (T : Trunc) (m x z : Nat) (f : Array Int64) (n : Nat) : Int64 :=
  sum64 (fun a => T.dd m z x a * T.dd m z x a - 2 * f.getD a 0 * T.dd m z x a) n 0

/-- `Σ_{a<n} (4|q'_a| + 2|f'_a| + 3)`, the error bound of `slackA`. -/
@[inline] def slackE (T : Trunc) (m x z : Nat) (f : Array Int64) (n : Nat) : Int64 :=
  sum64 (fun a => 4 * abs64 (T.dd m z x a) + 2 * abs64 (f.getD a 0) + 3) n 0

end Trunc

/-- **The `2r` test through the filter.** Equal to `C.near u v` (`Synthetic.nearF_eq`). -/
@[inline] def Cfg.nearF (C : Cfg) (T : Trunc) (u v : Nat) : Bool :=
  match T.nearApprox C.m u v with
  | some b => b
  | none => C.near u v

/-- The `2r`-ball of `x` through the filter (equal to `C.ball x`). -/
def Cfg.ballF (C : Cfg) (T : Trunc) (x : Nat) : List Nat :=
  (List.range C.N).filter (fun j => j != x && C.nearF T x j)

/-- The scaled witness `f' = ⌊E / (den 2^w)⌋` as machine integers, when every `|f'_a| < 2^(B+1)`
(else `none`: the slack filter is then not used for this certificate). -/
def Trunc.fOf (T : Trunc) (m : Nat) (E : Array Int) (den : Int) : Option (Array Int64) :=
  if T.ok && decide (0 < den) then
    let D := den * T.pw
    let f := (Array.range m).map fun a => E.getD a 0 / D
    if f.all (fun v => decide (v.natAbs < 2 ^ (T.B + 1))) then some (f.map Int64.ofInt) else none
  else none

/-- **One acceptance inequality**, `0 ≤ den ‖q_z‖² − 2⟨E, q_z⟩` (`q = p − p_x`), first through
the filter (`fo = T.fOf …`), else exactly. Equal to the exact test (`Synthetic.slackGe0_iff`). -/
@[inline] def Cfg.slackGe0 (C : Cfg) (T : Trunc) (fo : Option (Array Int64)) (x : Nat)
    (E : Array Int) (den : Int) (z : Nat) : Bool :=
  let exact := fun (_ : Unit) => decide (2 * C.dotE x E z ≤ den * C.sq x z)
  match fo with
  | some f =>
    let A := T.slackA C.m x z f C.m
    let e := T.slackE C.m x z f C.m
    if e ≤ A then true else exact ()
  | none => exact ()

end Synthetic
