import DualAlpha.Exec.Hint
import DualAlpha.Exec.Trunc
import DualAlpha.Exec.RejF

/-!
# The fast exact decider (runtime; Lean core only)

`Cfg.decideFast T Z s` decides alpha membership of `s = x :: rest` with constraint set `Z`:

1. **untrusted search** — `hintF` (float dual active set): a working set, multipliers, a float
   minimiser (pushed slightly into the interior of the Voronoi face);
2. **an exact certificate built from it, without any rational solve of the working set**:
   * reject: the float multipliers rounded to integers (`roundCert`), checked by `checkReject`
     (weak duality: ANY multipliers of the right signs are a valid certificate when the check
     passes — `checkReject_sound`);
   * accept: a witness on the affine hull of the equalities, exactly: the float point rounded to
     integers on `m − k` coordinates and the remaining `k = |rest|` coordinates solved exactly by
     Cramer's rule on a `k × k` minor (`witnessE`, `k ≤ 4`), checked by `checkAcceptW`
     (the `k` Cramer rows exactly — they imply the `m`-dimensional equalities; the norm and each
     Voronoi inequality through proved `Int64` filters, `normOK` / `slackGe0`, exactly when the
     filter is not certain) — `checkAcceptW_sound`;
3. if the certificate does not pass (a near tie, a degenerate minor, a wrong hint), **the exact
   path of the first version** (`decideWith`: the working set solved in `Rat`, then the exact
   rational active set) on the same constraint set.

A verdict is therefore always an exact certificate check (`decideFast_sound`). The constraint set
passed by the levels (`DualAlpha.Delta`) is already restricted by two proved lemmas (the link of
the facet, `DualAlpha.Spec.qp_restrict_link`, and the common `2r` ball, `DualAlpha.qp_restrict_common`).
-/

namespace DualAlpha

/-! ## Untrusted numerics -/

/-- A float as a nearby integer (any result is acceptable: only speed depends on it). -/
def fToInt (f : Float) : Int :=
  if f.isNaN || f.isInf then 0
  else
    let (mant, ex) := f.frExp
    let neg := mant < 0
    let mi : Int := ((if neg then -mant else mant).scaleB 53).toUInt64.toNat
    let k := ex - 53
    let v : Int := if k ≥ 0 then mi <<< k.toNat else mi >>> (-k).toNat
    if neg then -v else v

/-- Determinant by fraction-free (Bareiss) elimination with row swaps. -/
def detBareiss (n : Nat) (M0 : Array (Array Int)) : Int := Id.run do
  if n == 0 then return 1
  let mut M := M0
  let mut sign : Int := 1
  let mut prev : Int := 1
  for k in [0:n - 1] do
    if (M[k]!)[k]! == 0 then
      let mut piv := n
      for i in [k + 1:n] do
        if piv == n && (M[i]!)[k]! != 0 then piv := i
      if piv == n then return 0
      let t := M[k]!
      M := M.set! k M[piv]!
      M := M.set! piv t
      sign := -sign
    let rk := M[k]!
    let pk := rk[k]!
    for i in [k + 1:n] do
      let ri := M[i]!
      let fi := ri[k]!
      let mut row := ri
      for j in [k + 1:n] do
        row := row.set! j ((ri[j]! * pk - fi * rk[j]!) / prev)
      M := M.set! i row
    prev := pk
  return sign * (M[n - 1]!)[n - 1]!

/-- Fraction-free (Bareiss) solve of `M y = δ · rhs` with `δ = det M` (Cramer numerators
`y_i = det M_i`): forward elimination on `[M | rhs]`, then exact back substitution. `none` if
`M` is singular. Untrusted (the caller's equality check is exact). -/
def solveBareiss (n : Nat) (M0 : Array (Array Int)) (rhs : Array Int) : Option (Array Int × Int) :=
  Id.run do
  if n == 0 then return some (#[], 1)
  let mut M := (Array.range n).map fun i => (M0[i]!).push rhs[i]!
  let mut sign : Int := 1
  let mut prev : Int := 1
  for k in [0:n] do
    if (M[k]!)[k]! == 0 then
      let mut piv := n
      for i in [k + 1:n] do
        if piv == n && (M[i]!)[k]! != 0 then piv := i
      if piv == n then return none
      let t := M[k]!
      M := M.set! k M[piv]!
      M := M.set! piv t
      sign := -sign
    let rk := M[k]!
    let pk := rk[k]!
    for i in [k + 1:n] do
      let ri := M[i]!
      let fi := ri[k]!
      let mut row := ri
      for j in [k + 1:n + 1] do
        row := row.set! j ((ri[j]! * pk - fi * rk[j]!) / prev)
      M := M.set! i row
    prev := pk
  -- U y = c with U[i][i] the leading principal minors (up to the row swaps); det = U[n-1][n-1]
  let det := (M[n - 1]!)[n - 1]!
  let mut y : Array Int := Array.replicate n 0
  for ii in [0:n] do
    let i := n - 1 - ii
    let ri := M[i]!
    let mut acc : Int := ri[n]! * det
    for j in [i + 1:n] do
      acc := acc - ri[j]! * y[j]!
    y := y.set! i (acc / ri[i]!)
  -- row swaps change the sign of det, not the solution: y = det(U) · x; det(M) = sign · det(U)
  return some (y.map (· * sign), sign * det)

/-- Columns of a well-conditioned `k × k` minor of the `k × m` float matrix `A` (complete
pivoting; untrusted). -/
def pickCols (k m : Nat) (A0 : FloatArray) : Array Nat := Id.run do
  let mut A := A0
  let mut used : Array Bool := Array.replicate m false
  let mut cols : Array Nat := #[]
  let mut rowsDone : Array Bool := Array.replicate k false
  for _ in [0:k] do
    let mut bi := k
    let mut bj := m
    let mut best : Float := -1
    for i in [0:k] do
      if !rowsDone[i]! then
        for j in [0:m] do
          if !used[j]! then
            let v := (A[i * m + j]!).abs
            if v > best then
              best := v; bi := i; bj := j
    if bi == k || bj == m then return cols
    used := used.set! bj true
    rowsDone := rowsDone.set! bi true
    cols := cols.push bj
    let p := A[bi * m + bj]!
    if p != 0 then
      for i in [0:k] do
        if i != bi then
          let f := A[i * m + bj]! / p
          for j in [0:m] do
            A := A.set! (i * m + j) (A[i * m + j]! - f * A[bi * m + j]!)
  return cols

/-! ## Cached difference vectors -/

/-- `q_v = p_v − p_x` as an array (computed once per use site). -/
def Cfg.qvec (C : Cfg) (x v : Nat) : Array Int := (Array.range C.m).map (C.q x v)

/-- `Σ_{a<m} u_a v_a`. -/
def dotA (m : Nat) (u v : Array Int) : Int := sumTo (fun a => u.getD a 0 * v.getD a 0) m

/-- **A witness description** for `s = x :: rest`: the float point rounded to integers (`u`),
the columns `J` of a `k × k` minor and Cramer numerators `y` with common denominator `δ`. The
witness it denotes is `e = E / (2δ)` with `E_a = 2δ·u'_a + Σ_i [J_i = a] y_i`, where `u'` is `u`
with the coordinates in `J` set to `0` (`Wit.E`). -/
structure Wit where
  u : Array Int
  J : Array Nat
  y : Array Int
  δ : Int
deriving Inhabited

/-- `u'_a`: `u_a` outside `J`, `0` on `J`. -/
@[inline] def Wit.uz (W : Wit) (a : Nat) : Int := if W.J.contains a then 0 else W.u.getD a 0

/-- `E_a = 2δ u'_a + Σ_i [J_i = a] y_i`. -/
def Wit.Ec (W : Wit) (a : Nat) : Int :=
  2 * W.δ * W.uz a + sumTo (fun i => if W.J.getD i 0 == a then W.y.getD i 0 else 0) W.J.size

/-- The numerator vector `E` (length `m`); the denominator is `2δ`. -/
def Wit.E (W : Wit) (m : Nat) : Array Int := (Array.range m).map W.Ec

/-- **An exact witness candidate** on the affine hull of `rest`'s equalities
(`2⟨q_v, e⟩ = ‖q_v‖²`): coordinates outside the chosen minor `J` are the float point `e`
rounded to integers (`u`), the `k` coordinates in `J` solve `M e_J = rhs / 2` by Cramer
(`M = (q_v,a)_{v ∈ rest, a ∈ J}`, `rhs_v = ‖q_v‖² − 2 ⟨q_v, u'⟩`) — Bareiss gives the numerators
`y` and `δ = det M` (sign normalised to `δ > 0`). Untrusted: `checkAcceptW` checks it (only the
`k × k` system `M y = δ rhs`, not the `m`-dimensional equalities: `checkAcceptW_sound`). -/
def witnessE (C : Cfg) (x : Nat) (rest : List Nat) (e : FloatArray) : Option Wit :=
  let m := C.m
  let S := rest.toArray
  let k := S.size
  let u : Array Int := (Array.range m).map fun a => fToInt ((if a < e.size then e[a]! else 0))
  if k == 0 then some { u := u, J := #[], y := #[], δ := 1 }
  else
    let Af : FloatArray := Id.run do
      let mut f := FloatArray.emptyWithCapacity (k * m)
      for v in S do
        for a in [0:m] do
          f := f.push (C.xf[v * m + a]! - C.xf[x * m + a]!)
      return f
    let J := pickCols k m Af
    if J.size != k then none
    else
      let inJ : Array Bool := Id.run do
        let mut b := Array.replicate m false
        for a in J do b := b.set! a true
        return b
      let qS : Array (Array Int) := S.map fun v => C.qvec x v
      let rhs : Array Int := qS.map fun qv => Id.run do
        let mut acc : Int := 0
        for a in [0:m] do
          acc := acc + qv[a]! * qv[a]!
        for a in [0:m] do
          if !inJ[a]! then acc := acc - 2 * qv[a]! * u[a]!
        return acc
      let M : Array (Array Int) := qS.map fun qv => J.map fun a => qv[a]!
      match solveBareiss k M rhs with
      | none => none
      | some (ys, δ) =>
      if δ == 0 then none
      else if δ < 0 then some { u := u, J := J, y := ys.map (- ·), δ := -δ }
      else some { u := u, J := J, y := ys, δ := δ }

/-- A rejection certificate from float multipliers: `c_j = −round(λ_j 2^K)`, `den = 2^K`,
`λ ≥ 0` enforced on the inequalities (`j ∉ rest`), `|c_j| ≲ 2^bits`. Untrusted: `checkReject`
checks it. -/
def roundCert (rest : List Nat) (W : Array Nat) (lam : FloatArray) (bits : Int := 50) : Cert :=
  let mxl := lam.foldl (fun a l => max a l.abs) 0
  let K : Nat := if mxl > 0 then (bits - mxl.frExp.2).toNat else bits.toNat
  let coef := (List.range W.size).filterMap fun i =>
    let j := W[i]!
    let l0 := lam[i]!
    let l := if rest.contains j then l0 else (if l0 < 0 then 0 else l0)
    let c := -(fToInt (l.scaleB (K : Int)))
    if c == 0 then none else some (j, c)
  { coef := coef, den := (1 : Int) <<< K }

/-! ## The exact acceptance check with an explicit witness vector -/

/-- `Σ_{a<m} (|f_a| + 1)²` in `Int64`: with `f = ⌊E / (den 2^w)⌋`, an upper bound of
`‖E‖² / (den² 4^w)`. -/
@[inline] def Trunc.normS (T : Trunc) (m : Nat) (f : Array Int64) : Int64 :=
  Trunc.sum64 (fun a => (Trunc.abs64 (f.getD a 0) + 1) * (Trunc.abs64 (f.getD a 0) + 1)) m 0

/-- **The norm inequality** `r2d ‖E‖² ≤ r2n den²` of an acceptance certificate, first through the
filter (`4 Σ (|f_a| + 1)² ≤ R64`, machine integers), else exactly (`normOK_sound`). -/
@[inline] def Cfg.normOK (C : Cfg) (T : Trunc) (fo : Option (Array Int64)) (E : Array Int)
    (den : Int) : Bool :=
  let exact := fun (_ : Unit) => decide (C.r2d * C.normE E ≤ C.r2n * (den * den))
  match fo with
  | some f => if 4 * T.normS C.m f ≤ T.R64 then true else exact ()
  | none => exact ()

/-- **Acceptance check of a witness description** `W` for `s = x :: rest`: `δ > 0`, every
`J_i < m`; for each `v ∈ rest` the Cramer row `Σ_i q_v,J_i y_i = δ (‖q_v‖² − 2⟨q_v, u'⟩)` (this
is the equality `2⟨q_v, E⟩ = 2δ ‖q_v‖²`, `checkAcceptW_sound`, at `k` products instead of
`2m` products of much larger numbers); the norm through `normOK`; every Voronoi inequality
through `slackGe0`. -/
def Cfg.checkAcceptW (C : Cfg) (T : Trunc) (x : Nat) (rest Z : List Nat) (W : Wit) : Bool :=
  let m := C.m
  let uz := (Array.range m).map W.uz
  decide (0 < W.δ) && W.J.all (· < m) &&
  rest.all (fun v =>
    let qv := C.qvec x v
    sumTo (fun i => qv.getD (W.J.getD i 0) 0 * W.y.getD i 0) W.J.size ==
      W.δ * (dotA m qv qv - 2 * dotA m qv uz)) &&
  (let E := W.E m
   let den := 2 * W.δ
   let fo := T.fOf m E den
   C.normOK T fo E den && Z.all (fun z => C.slackGe0 T fo x E den z))

/-- `checkReject` with each coefficient vertex's `q` computed once (`checkRejectQ_eq`). -/
def Cfg.checkRejectQ (C : Cfg) (s : List Nat) (x : Nat) (k : Cert) : Bool :=
  let qs := k.coef.map fun p => (p.2, C.qvec x p.1)
  let E := (Array.range C.m).map fun a => (qs.map fun t => t.1 * t.2.getD a 0).sum
  decide (0 < k.den) &&
  decide (k.coef.map Prod.fst).Nodup &&
  k.coef.all (fun p => decide (p.1 < C.N) && (s.contains p.1 || decide (p.2 ≤ 0))) &&
  decide (C.r2n * (k.den * k.den) <
    C.r2d * (k.den * (qs.map (fun t => t.1 * dotA C.m t.2 t.2)).sum - dotA C.m E E))

/-! ## The decider of the first version (the exact fallback) -/

/-- Check a proposed certificate: `some true` only through `checkAccept`, `some false` only
through `checkReject`. -/
def Cfg.verdict (C : Cfg) (s : List Nat) (x : Nat) (Z : List Nat) : Option Cert → Option Bool
  | none => none
  | some k =>
    if C.checkAccept s x Z k then some true
    else if C.checkReject s x k then some false
    else none

/-- **The exact decider** for `s = x :: rest` (strictly increasing) with constraint set `Z`:
a certificate from the float hint's working set (`giHintF`, `certOfW`), else from the exact
rational solver (`giHint`); a verdict only through `verdict` (the exact checks); `none` =
undecided (never observed; the caller reports it). Singletons are members without a QP. -/
def Cfg.decideWith (C : Cfg) (Z : List Nat) (s : List Nat) : Option Bool :=
  match s with
  | [] => some true
  | [_] => some true
  | x :: rest =>
    let cons := (rest ++ Z.filter (fun z => !rest.contains z && z != x)).toArray
    match C.verdict s x Z ((giHintF C x cons rest.length).bind (certOfW C x cons)) with
    | some b => some b
    | none => C.verdict s x Z (giHint C x cons rest.length)

/-! ## The decider -/

/-- A source of untrusted float hints: `x`, `rest`, the constraint set `Zc` ↦ a hint for the QP
of `x :: rest` over `rest ++ Zc`. Any function is allowed (`decideFastH_sound`). -/
abbrev HintFn := Nat → List Nat → List Nat → Option Hint

/-- The default hint source: a fresh float context per QP. -/
def defaultHint (C : Cfg) : HintFn := fun x rest Zc => hintF C x (rest ++ Zc).toArray rest.length

/-- The fast path on a given hint: a verdict only through `checkReject` / `checkAcceptW`;
`none` otherwise. -/
def Cfg.fastVerdictH (C : Cfg) (T : Trunc) (x : Nat) (rest Zc : List Nat) (s : List Nat)
    (ho : Option Hint) : Option Bool :=
  match ho with
  | none => none
  | some h =>
    if h.reject then
      -- small coefficients first, through the machine-integer filter; then the exact check
      if C.checkRejectF T s x (roundCert rest h.W h.lam 9) then some false
      else if C.checkRejectQ s x (roundCert rest h.W h.lam) then some false else none
    else
      match witnessE C x rest h.e with
      | some W => if C.checkAcceptW T x rest Zc W then some true else none
      | none => none

/-- **The fast exact decider** for `s = x :: rest` (strictly increasing) with constraint set `Z`
and hint source `hf`: the fast path, else the exact path of `decideWith` on the same
constraints. -/
def Cfg.decideFastH (C : Cfg) (T : Trunc) (hf : HintFn) (Z : List Nat) (s : List Nat) :
    Option Bool :=
  match s with
  | [] => some true
  | [_] => some true
  | x :: rest =>
    let Zc := Z.filter (fun z => !rest.contains z && z != x)
    match C.fastVerdictH T x rest Zc s (hf x rest Zc) with
    | some b => some b
    | none => C.decideWith Zc s

/-- **The top-down decider**: `decideFastH`, except that a clique the (untrusted) float hint
**rejects** is left undecided (`none`, no certificate is built). In the top-down pass a rejected
verdict is only ever used when the clique is a candidate of the bottom-up chain, which decides
every candidate without a known verdict anyway (`decideKnown`); most rejected cliques of a
look-ahead level are not candidates (a facet is not a member), and their exact rejection
certificates are the expensive ones (ill-conditioned working sets: the exact fallback). Every
verdict it does return is one of `decideFastH` (`decideAccH_some`). -/
def Cfg.decideAccH (C : Cfg) (T : Trunc) (hf : HintFn) (Z : List Nat) (s : List Nat) :
    Option Bool :=
  match s with
  | [] => some true
  | [_] => some true
  | x :: rest =>
    let Zc := Z.filter (fun z => !rest.contains z && z != x)
    let ho := hf x rest Zc
    if (ho.map Hint.reject).getD false then none
    else
      match C.fastVerdictH T x rest Zc s ho with
      | some b => some b
      | none => C.decideWith Zc s

/-- The fast exact decider with the default hint source. -/
def Cfg.decideFast (C : Cfg) (T : Trunc) (Z : List Nat) (s : List Nat) : Option Bool :=
  C.decideFastH T (defaultHint C) Z s

/-! ## Sorted-list intersection -/

/-- `a ∩ b` for strictly increasing lists, by a merge walk (`interS_eq`: `= a.filter (· ∈ b)`). -/
def interGo : @& List Nat → @& List Nat → List Nat → List Nat
  | [], _, acc => acc.reverse
  | _ :: _, [], acc => acc.reverse
  | a :: as, b :: bs, acc =>
    if a < b then interGo as (b :: bs) acc
    else if a = b then interGo as bs (a :: acc)
    else interGo (a :: as) bs acc
termination_by as bs => as.length + bs.length

def interS (a b : List Nat) : List Nat := interGo a b []

end DualAlpha
