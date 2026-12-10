import DualAlpha.Exec.Cert

/-!
# Finding certificates: the exact dual active set (untrusted search)

A port of `src/dualalpha/alpha.py::exact_decide` (Goldfarb–Idnani dual active set, the same
algorithm as the batched float solver) to exact rationals (`Rat`, core Lean). In the scaling used
here: `B = 2 G` (`G` the Gram matrix of the `q_j`), `U_j = −‖q_j‖²`, `c1 = r²`; the dual is
`D(λ) = Σ λ U − ½ λᵀ B λ = −Σ λ_j ‖q_j‖² − ‖e‖²` with `e = −Σ λ_j q_j`, and at the optimum
`D = ‖e*‖²`.

**Nothing here is trusted.** The solver only proposes a `Cert`; the caller checks it with
`checkAccept` / `checkReject` (whose soundness is proved). Each exit of the algorithm yields a
certificate that the checks accept when the algorithm is right:

* optimal (`r ≤ 0` on every constraint): the multipliers are KKT, `e` is feasible — accept if
  `D ≤ r²`, reject otherwise (dual value `= D`);
* the dual passed `r²`: reject with the current multipliers (weak duality);
* inconsistent equalities (`q_j` dependent on the working set, `U_j` not): a Farkas ray, scaled
  so the dual value passes `r²`;
* an empty Voronoi face (no blocking constraint, `z2 = 0`): the dual is unbounded along the
  step direction, scaled likewise.

The constraint index space is `cons` (vertex ids): the first `neq` are the equalities (`σ ∖ {x}`),
the rest inequalities. `none` = the iteration limit was hit or a singular system appeared.
-/

namespace DualAlpha

/-- Gauss–Jordan on a square rational system; `none` if singular. -/
def gaussSolve (A : Array (Array Rat)) (b : Array Rat) : Option (Array Rat) := Id.run do
  let n := b.size
  let mut M : Array (Array Rat) := (Array.range n).map fun i => (A.getD i #[]).push (b.getD i 0)
  for c in [0:n] do
    let mut piv := n
    for i in [c:n] do
      if piv == n && (M.getD i #[]).getD c 0 != 0 then piv := i
    if piv == n then return none
    if piv != c then
      let t := M.getD c #[]
      M := M.set! c (M.getD piv #[])
      M := M.set! piv t
    let rowc0 := M.getD c #[]
    let inv := 1 / rowc0.getD c 0
    let rowc := rowc0.map (· * inv)
    M := M.set! c rowc
    for i in [0:n] do
      if i != c then
        let rowi := M.getD i #[]
        let f := rowi.getD c 0
        if f != 0 then
          M := M.set! i ((rowi.zip rowc).map fun (a, bb) => a - f * bb)
  return some ((Array.range n).map fun i => (M.getD i #[]).getD n 0)

/-- Integer dot product of two arrays of length `m`. -/
@[inline] def dotI (u v : Array Int) : Int := Id.run do
  let mut s : Int := 0
  for i in [0:u.size] do
    s := s + u.getD i 0 * v.getD i 0
  return s

/-- A certificate from multipliers `lam` (indexed like `cons`): `den` = lcm of the
denominators, `c_j = −λ_j · den`. -/
def certOfLam (cons : Array Nat) (lam : Array Rat) : Cert := Id.run do
  let mut den : Nat := 1
  for l in lam do
    if l != 0 then den := Nat.lcm den l.den
  let mut coef : List (Nat × Int) := []
  for i in [0:lam.size] do
    let l := lam.getD i 0
    if l != 0 then
      coef := (cons.getD i 0, -(l.num * ((den / l.den : Nat) : Int))) :: coef
  return { coef := coef.reverse, den := den }

/-- The exact dual active set for vertex `x`, constraints `cons` (first `neq` equalities).
Returns a proposed certificate (to be checked). -/
def giHint (C : Cfg) (x : Nat) (cons : Array Nat) (neq : Nat) : Option Cert := Id.run do
  let n := cons.size
  let m := C.m
  let Q : Array (Array Int) := cons.map fun j => (Array.range m).map fun a => C.q x j a
  let sqv : Array Int := Q.map fun u => dotI u u
  let B : Nat → Nat → Rat := fun i j => ((2 * dotI (Q.getD i #[]) (Q.getD j #[]) : Int) : Rat)
  let U : Nat → Rat := fun i => ((-(sqv.getD i 0) : Int) : Rat)
  let c1 : Rat := mkRat C.r2n C.r2d.toNat
  let solveW : Array Nat → Array Rat → Option (Array Rat) := fun W rhs =>
    if W.isEmpty then some #[] else gaussSolve (W.map fun a => W.map fun b => B a b) rhs
  -- the dual value of a multiplier vector
  let dualOf : Array Rat → Rat := fun lam => Id.run do
    let mut s : Rat := 0
    let mut ev : Array Rat := Array.replicate m 0
    for i in [0:n] do
      let l := lam.getD i 0
      if l != 0 then
        s := s - l * (sqv.getD i 0 : Rat)
        let qi := Q.getD i #[]
        ev := (Array.range m).map fun a => ev.getD a 0 - l * (qi.getD a 0 : Rat)
    let mut ne : Rat := 0
    for a in [0:m] do
      ne := ne + ev.getD a 0 * ev.getD a 0
    return s - ne
  let mut lam : Array Rat := Array.replicate n 0
  let mut W : Array Nat := #[]
  let mut implied : Array Bool := Array.replicate n false
  -- phase 1: the equalities
  for j in [0:neq] do
    match solveW W (W.map fun w => B w j) with
    | none => return none
    | some rj =>
      let mut acc : Rat := B j j
      let mut accU : Rat := U j
      for a in [0:W.size] do
        acc := acc - rj.getD a 0 * B (W.getD a 0) j
        accU := accU - rj.getD a 0 * U (W.getD a 0)
      if acc == 0 then
        if accU != 0 then
          -- Farkas ray: λ_j = T, λ_W = −T rj; the dual value is T · accU
          let mag : Rat := (if c1 > 0 then c1 else 0) / (if accU > 0 then accU else -accU) + 1
          let T : Rat := if accU > 0 then mag else -mag
          let mut l2 : Array Rat := Array.replicate n 0
          l2 := l2.set! j T
          for a in [0:W.size] do
            l2 := l2.set! (W.getD a 0) (-(T * rj.getD a 0))
          return some (certOfLam cons l2)
        implied := implied.set! j true
      else
        W := W.push j
  match solveW W (W.map U) with
  | none => return none
  | some l =>
    for a in [0:W.size] do
      lam := lam.set! (W.getD a 0) (l.getD a 0)
  let limit := 50 * (n + m + 10)
  for _ in [0:limit] do
    -- den, E = den · e (integers)
    let mut den : Nat := 1
    for w in W do
      den := Nat.lcm den (lam.getD w 0).den
    let mut E : Array Int := Array.replicate m 0
    for w in W do
      let l := lam.getD w 0
      let nw : Int := l.num * ((den / l.den : Nat) : Int)
      if nw != 0 then
        let qw := Q.getD w #[]
        E := (Array.range m).map fun a => E.getD a 0 - nw * qw.getD a 0
    let mut sl : Rat := 0
    for w in W do
      sl := sl + (lam.getD w 0) * (sqv.getD w 0 : Rat)
    let dual : Rat := -sl - mkRat (dotI E E) (den * den)
    if dual > c1 then return some (certOfLam cons lam)
    -- the most violated constraint: den · r_i = 2⟨q_i, E⟩ − den ‖q_i‖²
    let mut p := n
    let mut best : Int := 0
    for i in [0:n] do
      if !(W.contains i) && !(implied.getD i false) then
        let v : Int := 2 * dotI (Q.getD i #[]) E - (den : Int) * sqv.getD i 0
        if v > best then
          p := i
          best := v
    if p == n then return some (certOfLam cons lam)
    let mut resid : Rat := mkRat best den
    let mut added := false
    for _ in [0:W.size + 2] do
      if !added then
        match solveW W (W.map fun w => B w p) with
        | none => return none
        | some rr =>
          let mut z2 : Rat := B p p
          for a in [0:W.size] do
            z2 := z2 - rr.getD a 0 * B (W.getD a 0) p
          let t2 : Option Rat := if z2 > 0 then some (resid / z2) else none
          let mut t1 : Option Rat := none
          let mut blk : Nat := n
          for a in [0:W.size] do
            let w := W.getD a 0
            let ra := rr.getD a 0
            if w ≥ neq && ra > 0 then
              let qv := lam.getD w 0 / ra
              match t1 with
              | none => t1 := some qv; blk := w
              | some t1v => if qv < t1v then t1 := some qv; blk := w
          match t1, t2 with
          | none, none =>
            -- the dual is unbounded along d (d_p = 1, d_W = −rr): scale past r²
            let dcur := dualOf lam
            let gap := c1 - dcur
            let T : Rat := (if gap > 0 then gap / resid else 0) + 1
            let mut l2 := lam
            l2 := l2.set! p (l2.getD p 0 + T)
            for a in [0:W.size] do
              let w := W.getD a 0
              l2 := l2.set! w (l2.getD w 0 - T * rr.getD a 0)
            return some (certOfLam cons l2)
          | _, _ =>
            let useT2 : Bool := match t1, t2 with
              | some a, some b => !(a < b)
              | none, some _ => true
              | _, none => false
            let t : Rat := if useT2 then t2.getD 0 else t1.getD 0
            for a in [0:W.size] do
              let w := W.getD a 0
              lam := lam.set! w (lam.getD w 0 - t * rr.getD a 0)
            lam := lam.set! p (lam.getD p 0 + t)
            resid := resid - t * z2
            if useT2 then
              W := W.push p
              added := true
            else
              lam := lam.set! blk 0
              W := W.erase blk
    if !added then return none
  return none

end DualAlpha
