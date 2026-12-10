import DualAlpha.Exec.FloatHint

/-!
# The float64 dual active set, second version (untrusted, no contract)

The same Goldfarb–Idnani dual active set as `giHintF`, rewritten for speed: flat `FloatArray`s,
tail-recursive kernels over unboxed `Float`s, and it returns the multipliers as well as the
working set. **Nothing it returns is trusted** (no pre- or postcondition): the caller turns its
output into a certificate whose exact check is proved sound (`DualAlpha.decideFast_sound`); when
that check fails, the exact path runs.

Output: `Hint` = the working set `W` (indices into `cons`), the multipliers `lam` of `W` (same
order; `λ ≥ 0` on inequalities), the float minimiser `e` (in the integer coordinate units of
`Cfg`), and the float verdict (`reject`: the dual value passed `r²`).
-/

namespace DualAlpha

structure Hint where
  W : Array Nat
  lam : FloatArray
  e : FloatArray
  reject : Bool
deriving Inhabited

namespace HintK

/-- `a[i]` (`0` out of bounds), with a machine-word index. -/
@[inline] def fgetU (a : FloatArray) (i : USize) : Float :=
  if h : i.toNat < a.size then a.uget i h else 0

/-- `acc + Σ_{t<n} u[iu+t] · v[iv+t]` with machine-word indices. -/
def dotU (u v : FloatArray) (iu iv : USize) : Nat → Float → Float
  | 0, acc => acc
  | n + 1, acc => dotU u v (iu + 1) (iv + 1) n (acc + fgetU u iu * fgetU v iv)

/-- `Σ_{a<n} u[iu+a] · v[iv+a]` -/
@[inline] def dot (u : FloatArray) (iu : Nat) (v : FloatArray) (iv : Nat) (n : Nat) (acc : Float) :
    Float :=
  dotU u v iu.toUSize iv.toUSize n acc

/-- `e := e − l · Q[row]` (in place when `e` is unique). -/
def axpy (e : FloatArray) (l : Float) (Q : FloatArray) (base : Nat) : Nat → FloatArray → FloatArray
  | 0, acc => acc
  | n + 1, acc => axpy e l Q base n (acc.set! n (acc.get! (n) - l * Q.get! (base + n)))

/-- The most violated inactive constraint: `argmax_i 2⟨q_i, e⟩ − ‖q_i‖²` over `i ∉ W`, not
implied, above `tol`. Returns `n` when none. -/
def mostViolated (Q sq e : FloatArray) (off : Array Nat) (m : Nat) (inW : ByteArray) :
    Nat → Nat → Nat → Float → Nat × Float
  | 0, _, p, best => (p, best)
  | k + 1, i, p, best =>
    if inW.get! (i) != 0 then mostViolated Q sq e off m inW k (i + 1) p best
    else
      let v := 2 * dot Q (off[i]!) e 0 m 0 - sq.get! (i)
      if v > best then mostViolated Q sq e off m inW k (i + 1) i v
      else mostViolated Q sq e off m inW k (i + 1) p best

/-- `Q[i·m + a] = xf[cons[i]·m + a] − xf[x·m + a]`, pushed in order (tail recursive). -/
def fillQ (xf : FloatArray) (cons : Array Nat) (x m : Nat) (n : Nat) : Nat → FloatArray → FloatArray
  | 0, acc => acc
  | t + 1, acc =>
    let idx := n * m - (t + 1)
    let i := idx / m
    let a := idx % m
    fillQ xf cons x m n t (acc.push (xf.get! (cons[i]! * m + a) - xf.get! (x * m + a)))

/-- `max(acc, max_{i<n} |v[i]|)` -/
def maxAbs (v : FloatArray) : Nat → Float → Float
  | 0, acc => acc
  | i + 1, acc => let a := (v.get! (i)).abs; maxAbs v i (if a > acc then a else acc)

/-- `v[i] *= s` for `i < n` (in place when unique). -/
def scaleIn (s : Float) : Nat → FloatArray → FloatArray
  | 0, v => v
  | i + 1, v => scaleIn s i (v.set! i (v.get! (i) * s))

/-- the squared row norms of `Q`, pushed in order -/
def fillSq (Q : FloatArray) (m n : Nat) : Nat → FloatArray → FloatArray
  | 0, acc => acc
  | t + 1, acc => let i := n - (t + 1); fillSq Q m n t (acc.push (dot Q (i * m) Q (i * m) m 0))

/-- the `(k+1) × (k+1)` matrix of `G` (`k × k`) with a new last row/column `col` and corner `d`. -/
def gramPush (G : FloatArray) (k : Nat) (col : FloatArray) (d : Float) : FloatArray := Id.run do
  let mut out := FloatArray.emptyWithCapacity ((k + 1) * (k + 1))
  for i in [0:k] do
    for j in [0:k] do
      out := out.push (G.get! (i * k + j))
    out := out.push (col.get! (i))
  for j in [0:k] do
    out := out.push (col.get! (j))
  out := out.push d
  return out

/-- `G` (`k × k`) without row and column `r`. -/
def gramDrop (G : FloatArray) (k r : Nat) : FloatArray := Id.run do
  let mut out := FloatArray.emptyWithCapacity ((k - 1) * (k - 1))
  for i in [0:k] do
    if i != r then
      for j in [0:k] do
        if j != r then out := out.push (G.get! (i * k + j))
  return out

/-- `e · s` (first `m` entries) -/
def scaled (e : FloatArray) (s : Float) (m : Nat) : FloatArray := Id.run do
  let mut f := FloatArray.emptyWithCapacity m
  for a in [0:m] do f := f.push (e.get! (a) * s)
  return f

end HintK

/-- Dense Gauss–Jordan with partial pivoting on a flat `n × n` matrix and right-hand side;
`none` if a pivot is ~0. -/
def gaussFlat (n : Nat) (A0 : FloatArray) (b0 : FloatArray) : Option FloatArray := Id.run do
  let mut A := A0
  let mut b := b0
  for c in [0:n] do
    let mut piv := c
    let mut best : Float := 0
    for i in [c:n] do
      let v := (A.get! (i * n + c)).abs
      if v > best then
        piv := i
        best := v
    if best ≤ fTiny then return none
    if piv != c then
      for j in [0:n] do
        let t := A.get! (c * n + j)
        A := A.set! (c * n + j) (A.get! (piv * n + j))
        A := A.set! (piv * n + j) t
      let t := b.get! (c)
      b := b.set! c (b.get! (piv))
      b := b.set! piv t
    let inv := 1 / A.get! (c * n + c)
    for i in [0:n] do
      if i != c then
        let f := A.get! (i * n + c) * inv
        if f != 0 then
          for j in [c:n] do
            A := A.set! (i * n + j) (A.get! (i * n + j) - f * A.get! (c * n + j))
          b := b.set! i (b.get! (i) - f * b.get! (c))
  let mut out := FloatArray.emptyWithCapacity n
  for i in [0:n] do
    out := out.push (b.get! (i) / A.get! (i * n + i))
  return some out

/-- **A float context** for a vertex `x`: the rows `q_j = (xf_j − xf_x) / mx` of a list of
points (flat, `m` per row), their squared norms, and the scale `mx`. Untrusted. -/
structure FCtx where
  Q : FloatArray
  sq : FloatArray
  mx : Float
deriving Inhabited

/-- The float context of `x` over the points `pts` (in this order). -/
def mkFCtx (C : Cfg) (x : Nat) (pts : Array Nat) : FCtx := Id.run do
  let m := C.m
  let n := pts.size
  let mut Q := FloatArray.emptyWithCapacity (n * m)
  let mut mx : Float := fTiny
  for j in pts do
    for a in [0:m] do
      let d := C.xf.get! (j * m + a) - C.xf.get! (x * m + a)
      let ad := d.abs
      if ad > mx then mx := ad
      Q := Q.push d
  let inv := 1 / mx
  Q := HintK.scaleIn inv (n * m) Q
  let sq := HintK.fillSq Q m n n (FloatArray.emptyWithCapacity n)
  return { Q := Q, sq := sq, mx := mx }

/-- **The float dual active set** for vertex `x`, constraints `cons` (first `neq` equalities),
whose float rows are the rows `pos[i]` of the context `K`. Untrusted. -/
def hintCore (C : Cfg) (K : FCtx) (cons pos : Array Nat) (neq : Nat) : Option Hint := Id.run do
  let n := cons.size
  let m := C.m
  if pos.size != n then return none
  let Q := K.Q
  let mx := K.mx
  let off : Array Nat := pos.map (· * m)
  let sq : FloatArray := Id.run do
    let mut f := FloatArray.emptyWithCapacity n
    for p in pos do f := f.push (K.sq.get! p)
    return f
  let scale := HintK.maxAbs sq n fTiny
  let tol : Float := fTol * scale
  let c1 : Float := (toF C.r2n / toF C.r2d) / (mx * mx)
  let B := fun (i j : Nat) => 2 * HintK.dot Q (off[i]!) Q (off[j]!) m 0
  -- the Gram matrix of the working set is kept (`GW`, `|W| × |W|`), updated on every push / drop
  let solveG := fun (k : Nat) (GW : FloatArray) (rhs : FloatArray) =>
    if k == 0 then some FloatArray.empty else gaussFlat k GW rhs
  let mut W : Array Nat := #[]
  let mut GW : FloatArray := FloatArray.empty
  let mut lamW : FloatArray := FloatArray.empty
  let mut inW : ByteArray := ByteArray.mk (Array.replicate n 0)
  -- phase 1: the equalities (dependent ones are implied: marked, not added)
  for j in [0:neq] do
    let rhs := Id.run do
      let mut f := FloatArray.emptyWithCapacity W.size
      for w in W do f := f.push (B w j)
      return f
    match solveG W.size GW rhs with
    | none => return none
    | some rj =>
      let bjj := B j j
      let mut acc : Float := bjj
      for a in [0:W.size] do
        acc := acc - rj.get! (a) * rhs.get! (a)
      inW := inW.set! j 1
      if acc > tol then
        GW := HintK.gramPush GW W.size rhs bjj
        W := W.push j
  let rhsU := Id.run do
    let mut f := FloatArray.emptyWithCapacity W.size
    for w in W do f := f.push (-(sq.get! (w)))
    return f
  match solveG W.size GW rhsU with
  | none => return none
  | some l => lamW := l
  let limit := 4 * (n + m + 10)
  for _ in [0:limit] do
    -- e = −Σ λ_w q_w, dual = −Σ λ ‖q‖² − ‖e‖²
    let mut e : FloatArray := FloatArray.mk (Array.replicate m 0)
    let mut sl : Float := 0
    for a in [0:W.size] do
      let l := lamW.get! (a)
      sl := sl + l * sq.get! (W[a]!)
      e := HintK.axpy e l Q (off[W[a]!]!) m e
    let dual := -sl - HintK.dot e 0 e 0 m 0
    if dual > c1 * (1 + fNine) then
      return some { W := W.map (cons[·]!), lam := lamW, e := HintK.scaled e mx m, reject := true }
    let (p, best) := HintK.mostViolated Q sq e off m inW n 0 n tol
    if p == n then
      -- accept: push e slightly into the interior of the active inequalities (⟨q_w, d⟩ = −1 on
      -- them, 0 on the equalities), so that rounding cannot violate them
      if W.any (· ≥ neq) then
        let t := Id.run do
          let mut f := FloatArray.emptyWithCapacity W.size
          for w in W do f := f.push (if w ≥ neq then -2 else 0)
          return f
        match solveG W.size GW t with
        | some α =>
          let mut e2 := e
          for a in [0:W.size] do
            e2 := HintK.axpy e2 (-(fNudge * α.get! (a))) Q (off[W[a]!]!) m e2
          e := e2
        | none => pure ()
      return some { W := W.map (cons[·]!), lam := lamW, e := HintK.scaled e mx m, reject := false }
    -- the step: add p (possibly after dropping blocking inequalities)
    let mut resid : Float := best
    let mut lp : Float := 0
    let mut added := false
    for _ in [0:W.size + 2] do
      if !added then
        let rhs := Id.run do
          let mut f := FloatArray.emptyWithCapacity W.size
          for w in W do f := f.push (B w p)
          return f
        match solveG W.size GW rhs with
        | none => return none
        | some rr =>
          let bpp := B p p
          let mut z2 : Float := bpp
          for a in [0:W.size] do
            z2 := z2 - rr.get! (a) * rhs.get! (a)
          let hasT2 := z2 > tol
          let t2 : Float := if hasT2 then resid / z2 else 0
          let mut hasT1 := false
          let mut t1 : Float := 0
          let mut blk : Nat := W.size
          for a in [0:W.size] do
            let ra := rr.get! (a)
            if W[a]! ≥ neq && ra > fPiv then
              let qv := lamW.get! (a) / ra
              if !hasT1 || qv < t1 then
                hasT1 := true
                t1 := qv
                blk := a
          if !hasT1 && !hasT2 then
            -- unbounded dual along the step: infeasible face (the violated constraint `p` is in
            -- the span of `W` and nothing blocks). The dual rises by `t · resid` (to first order)
            -- along the ray `λ_W − t·rr`, `λ_p = lp + t`: return a point far along it, so that the
            -- rounded multipliers are a Farkas-type rejection certificate (`roundCert`; the exact
            -- check decides, the exact path runs if it fails). Untrusted: any output is allowed.
            let t : Float := 4 * (c1 + dual.abs) / (if resid > fTiny then resid else fTiny) + 1
            let mut lr := FloatArray.emptyWithCapacity (W.size + 1)
            for a in [0:W.size] do
              lr := lr.push (lamW.get! (a) - t * rr.get! (a))
            lr := lr.push (lp + t)
            return some { W := (W.push p).map (cons[·]!), lam := lr, e := HintK.scaled e mx m,
                          reject := true }
          let useT2 := hasT2 && (!hasT1 || !(t1 < t2))
          let t := if useT2 then t2 else t1
          for a in [0:W.size] do
            lamW := lamW.set! a (lamW.get! (a) - t * rr.get! (a))
          resid := resid - t * z2
          lp := lp + t
          if useT2 then
            GW := HintK.gramPush GW W.size rhs bpp
            W := W.push p
            lamW := lamW.push lp
            inW := inW.set! p 1
            added := true
          else
            -- drop the blocking constraint
            inW := inW.set! W[blk]! 0
            GW := HintK.gramDrop GW W.size blk
            let mut W2 : Array Nat := #[]
            let mut l2 : FloatArray := FloatArray.empty
            for a in [0:W.size] do
              if a != blk then
                W2 := W2.push W[a]!
                l2 := l2.push (lamW.get! (a))
            W := W2
            lamW := l2
    if !added then return none
  return none

/-- The float dual active set for `x` and `cons` (a fresh context over `cons`). Untrusted. -/
def hintF (C : Cfg) (x : Nat) (cons : Array Nat) (neq : Nat) : Option Hint :=
  if C.xf.size != C.N * C.m then none
  else hintCore C (mkFCtx C x cons) cons (Array.range cons.size) neq

end DualAlpha
