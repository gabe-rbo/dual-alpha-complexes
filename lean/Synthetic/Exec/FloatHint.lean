import Synthetic.Exec.Solver

/-!
# A float64 screening hint (untrusted, no contract)

The same dual active set as `giHint`, in `Float` (IEEE double, compiled to C `double`). It
returns only a **working set** `W` (indices into `cons`). The exact path then solves the
equality system of `W` in rationals (`B_WW λ_W = U_W`, a `|W| × |W|` system, `|W| ≤ m`),
builds the certificate (`certOfLam`) and checks it exactly (`checkAccept` / `checkReject`).

`Float` never enters a verified computation: this function has **no precondition and no
postcondition**. Whatever it returns — a wrong set, garbage from a NaN, nothing — the verdict is
either a certificate that passed the exact check, or the exact solver runs (`Synthetic.decideWith`
falls back to `giHint`). Its only role is speed: when it is right (almost always), the exact
work per simplex is one small rational solve plus an `O(|Z| · m)` integer check.
-/

namespace Synthetic

/-- Float constants (top level: evaluated once, not by `Float.ofScientific` at every use). -/
def fTiny : Float := 1e-300
def fTol : Float := 1e-11
def fNine : Float := 1e-9
def fPiv : Float := 1e-14
def fNudge : Float := 1e-6


/-- An integer as the nearest-ish double (fast for any size; `Float.ofInt` goes through the
slow exact model above `2^53`). Accuracy is irrelevant to correctness. -/
def toF (v : Int) : Float :=
  let n := v.natAbs
  if n < 9007199254740992 then Float.ofInt v
  else
    let k := n.log2 - 52
    let f := Float.scaleB (Float.ofNat (n >>> k)) (k : Int)
    if v < 0 then -f else f

/-- Float Gauss–Jordan (partial pivoting); `none` if a pivot is ~0. -/
def gaussSolveF (A : Array FloatArray) (b : FloatArray) : Option FloatArray := Id.run do
  let n := b.size
  let mut M : Array FloatArray := (Array.range n).map fun i =>
    ((A.getD i FloatArray.empty).push (b.get! i))
  for c in [0:n] do
    let mut piv := c
    let mut best : Float := 0
    for i in [c:n] do
      let v := ((M.getD i FloatArray.empty).get! c).abs
      if v > best then
        piv := i
        best := v
    if best ≤ fTiny then return none
    if piv != c then
      let t := M.getD c FloatArray.empty
      M := M.set! c (M.getD piv FloatArray.empty)
      M := M.set! piv t
    let rowc0 := M.getD c FloatArray.empty
    let inv := 1 / rowc0.get! c
    let mut rowc := rowc0
    for j in [0:n + 1] do
      rowc := rowc.set! j (rowc.get! j * inv)
    M := M.set! c rowc
    for i in [0:n] do
      if i != c then
        let rowi0 := M.getD i FloatArray.empty
        let f := rowi0.get! c
        if f != 0 then
          let mut rowi := rowi0
          for j in [0:n + 1] do
            rowi := rowi.set! j (rowi.get! j - f * rowc.get! j)
          M := M.set! i rowi
  let mut out := FloatArray.emptyWithCapacity n
  for i in [0:n] do
    out := out.push ((M.getD i FloatArray.empty).get! n)
  return some out

/-- The float dual active set; returns the final working set (or `none`). -/
def giHintF (C : Cfg) (x : Nat) (cons : Array Nat) (neq : Nat) : Option (Array Nat) := Id.run do
  let n := cons.size
  let m := C.m
  -- coordinates relative to x, in floats, from the cached doubles `C.xf` (no big integers);
  -- if the cache is missing, from the integers
  let fc : Nat → Nat → Float := fun i a =>
    if C.xf.size == C.N * m then C.xf.get! (i * m + a) else toF (C.c i a)
  let Q0 : Array FloatArray := cons.map fun j => Id.run do
    let mut f := FloatArray.emptyWithCapacity m
    for a in [0:m] do
      f := f.push (fc j a - fc x a)
    return f
  let mut mx : Float := fTiny
  for u in Q0 do
    for i in [0:u.size] do
      if (u.get! i).abs > mx then mx := (u.get! i).abs
  let Q : Array FloatArray := Q0.map fun (u : FloatArray) => Id.run do
    let mut f := u
    for i in [0:u.size] do
      f := f.set! i (u.get! i / mx)
    return f
  let dotF : FloatArray → FloatArray → Float := fun u v => Id.run do
    let mut s : Float := 0
    for i in [0:u.size] do
      s := s + u.get! i * v.get! i
    return s
  let sqv : FloatArray := Id.run do
    let mut f := FloatArray.emptyWithCapacity n
    for u in Q do
      f := f.push (dotF u u)
    return f
  let B : Nat → Nat → Float := fun i j =>
    2 * dotF (Q.getD i FloatArray.empty) (Q.getD j FloatArray.empty)
  let U : Nat → Float := fun i => -(sqv.get! i)
  let c1 : Float := (toF C.r2n / toF C.r2d) / (mx * mx)
  let mut scale : Float := fTiny
  for i in [0:n] do
    if sqv.get! i > scale then scale := sqv.get! i
  let tol : Float := fTol * scale
  let solveW : Array Nat → FloatArray → Option FloatArray := fun W rhs =>
    if W.isEmpty then some FloatArray.empty
    else gaussSolveF (W.map fun a => Id.run do
      let mut f := FloatArray.emptyWithCapacity W.size
      for b in W do
        f := f.push (B a b)
      return f) rhs
  let rhsOf : Array Nat → (Nat → Float) → FloatArray := fun W g => Id.run do
    let mut f := FloatArray.emptyWithCapacity W.size
    for w in W do
      f := f.push (g w)
    return f
  let mut lam : FloatArray := FloatArray.mk (Array.replicate n 0)
  let mut W : Array Nat := #[]
  let mut implied : Array Bool := Array.replicate n false
  for j in [0:neq] do
    match solveW W (rhsOf W fun w => B w j) with
    | none => return none
    | some rj =>
      let mut acc : Float := B j j
      for a in [0:W.size] do
        acc := acc - rj.get! a * B (W.getD a 0) j
      if acc ≤ tol then implied := implied.set! j true
      else W := W.push j
  match solveW W (rhsOf W U) with
  | none => return none
  | some l =>
    for a in [0:W.size] do
      lam := lam.set! (W.getD a 0) (l.get! a)
  let limit := 50 * (n + m + 10)
  for _ in [0:limit] do
    let mut e : FloatArray := FloatArray.mk (Array.replicate m 0)
    let mut sl : Float := 0
    for w in W do
      let l := lam.get! w
      sl := sl + l * sqv.get! w
      let qw := Q.getD w FloatArray.empty
      for a in [0:m] do
        e := e.set! a (e.get! a - l * qw.get! a)
    let dual := -sl - dotF e e
    if dual > c1 * (1 + fNine) then return some W
    let mut p := n
    let mut best : Float := tol
    for i in [0:n] do
      if !(W.contains i) && !(implied.getD i false) then
        let v := 2 * dotF (Q.getD i FloatArray.empty) e - sqv.get! i
        if v > best then
          p := i
          best := v
    if p == n then return some W
    let mut resid : Float := best
    let mut added := false
    for _ in [0:W.size + 2] do
      if !added then
        match solveW W (rhsOf W fun w => B w p) with
        | none => return none
        | some rr =>
          let mut z2 : Float := B p p
          for a in [0:W.size] do
            z2 := z2 - rr.get! a * B (W.getD a 0) p
          let hasT2 := z2 > tol
          let t2 : Float := if hasT2 then resid / z2 else 0
          let mut hasT1 := false
          let mut t1 : Float := 0
          let mut blk : Nat := n
          for a in [0:W.size] do
            let w := W.getD a 0
            let ra := rr.get! a
            if w ≥ neq && ra > fPiv then
              let qv := lam.get! w / ra
              if !hasT1 || qv < t1 then
                hasT1 := true
                t1 := qv
                blk := w
          if !hasT1 && !hasT2 then return some W
          let useT2 := hasT2 && (!hasT1 || !(t1 < t2))
          let t := if useT2 then t2 else t1
          for a in [0:W.size] do
            let w := W.getD a 0
            lam := lam.set! w (lam.get! w - t * rr.get! a)
          lam := lam.set! p (lam.get! p + t)
          resid := resid - t * z2
          if useT2 then
            W := W.push p
            added := true
          else
            lam := lam.set! blk 0
            W := W.erase blk
    if !added then return none
  return none

/-- The exact certificate of a working set: `λ_W` from `B_WW λ_W = U_W` in rationals. -/
def certOfW (C : Cfg) (x : Nat) (cons : Array Nat) (W : Array Nat) : Option Cert := do
  let m := C.m
  let Q : Array (Array Int) := W.map fun i => (Array.range m).map fun a => C.q x (cons.getD i 0) a
  let A : Array (Array Rat) := Q.map fun u => Q.map fun v => ((2 * dotI u v : Int) : Rat)
  let b : Array Rat := Q.map fun u => ((-(dotI u u) : Int) : Rat)
  let l ← if W.isEmpty then some #[] else gaussSolve A b
  let mut lam : Array Rat := Array.replicate cons.size 0
  for a in [0:W.size] do
    lam := lam.set! (W.getD a 0) (l.getD a 0)
  return certOfLam cons lam

end Synthetic
