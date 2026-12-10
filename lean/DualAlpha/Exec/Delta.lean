import Std.Data.HashSet
import DualAlpha.Exec.Fast

/-!
# The exact alpha complex and one delta step `A_{l−1} → A_l` (runtime)

The executable refinement of `DualAlpha.Spec.level` / `DualAlpha.Spec.deltaStep` (no budget: the unbounded `spec`). Simplices are strictly increasing `List Nat`; each level is
a `List` of simplices which is **lexicographically strictly sorted by construction**
(`DualAlpha.levelL_sorted`), so

* no lexsort and no deduplication anywhere (`lazy_generation_injective`: each coface is generated
  once, from `τ = σ ∖ {max σ}`; generating `τ ++ [v]` over a sorted `F` and increasing `v` is
  already lexicographic);
* the bookkeeping (`deleted / kept / inserted`, QP-test counts) is one linear merge-walk per set
  operation (`isinS`, the executable `DualAlpha.Spec.isinSorted`).

Work the proofs let the code skip:
* vertices are always members (no QP: `alphaMem` of a singleton);
* edge candidates are only the exact `2r` pairs (`alphaMem_local`), and their QP constraints only
  the `2r`-ball of the smaller vertex (`qp_restrict_2r`);
* a `k ≥ 2` candidate is generated only from a surviving facet and kept only if all its facets
  survived (`cand_eq`, face closure): a simplex with a deleted facet never reaches a QP;
* for `k ≥ 2` the QP constraints are only the alpha neighbours of the smallest vertex
  (`qp_restrict_alpha`), read off the exact edge level.

Verdicts are computed in parallel chunks (`Task.spawn`, pure: `parMap_eq`).
-/

namespace DualAlpha

open Std

/-! ## Parallel map (semantically `List.map`) -/

/-- `l` cut into pieces of length `n` (`n > 0`). -/
def chunks (n : Nat) (l : List α) : List (List α) :=
  if h : 0 < n ∧ l ≠ [] then
    l.take n :: chunks n (l.drop n)
  else if l = [] then [] else [l]
termination_by l.length
decreasing_by
  simp only [List.length_drop]
  have : 0 < l.length := List.length_pos_iff.2 h.2
  omega

/-- `List.map f l`, evaluated in parallel chunks of `n` elements. -/
def parMap (f : α → β) (l : List α) (n : Nat := 256) : List β :=
  let ts := (chunks n l).map fun c => Task.spawn (fun _ => c.map f)
  ts.flatMap Task.get

/-- Keep the simplices the decider accepts; `none` if any verdict is undecided. -/
def filterDec (d : List Nat → Option Bool) (l : List (List Nat)) : Option (List (List Nat)) :=
  let vs := parMap d l
  if vs.all Option.isSome then
    some ((l.zip vs).filterMap fun p => if p.2 == some true then some p.1 else none)
  else none

/-! ## Candidates -/

/-- The `2r`-balls of all vertices (exact: `nearF = near`), computed in parallel. -/
def ballArr (C : Cfg) (T : Trunc) : Array (List Nat) := (parMap (C.ballF T) (List.range C.N) 16).toArray

/-- Edge candidates: `[u, v]`, `u < v`, `v` in the exact `2r`-ball of `u`; lexicographic. -/
def edgeCands (C : Cfg) (ball : Array (List Nat)) : List (List Nat) :=
  (List.range C.N).flatMap fun u => ((ball.getD u []).filter (fun v => decide (u < v))).map
    fun v => [u, v]

/-- The edge set as a hash set. -/
def edgeSet (E : List (List Nat)) : HashSet (List Nat) := HashSet.ofList E

/-- Alpha neighbours of every vertex, from the edge set, increasing: only the vertex's `2r`-ball
is scanned (an alpha edge is a `2r` pair: `anb_covers`), not all `N` vertices. -/
def anbArr (C : Cfg) (ball : Array (List Nat)) (Es : HashSet (List Nat)) : Array (List Nat) :=
  (parMap (fun u => (ball.getD u []).filter fun v =>
      Es.contains (if u < v then [u, v] else [v, u])) (List.range C.N) 16).toArray

/-- `l.filter p` (`filterB_eq`), walking `l` **borrowed**: `l` is typically shared between tasks
(a neighbour list), and a borrowed walk touches no reference count (no atomic operations). -/
def filterGo (p : Nat → Bool) : @& List Nat → List Nat → List Nat
  | [], acc => acc.reverse
  | a :: as, acc => filterGo p as (if p a then a :: acc else acc)

@[inline] def filterB (p : Nat → Bool) (l : List Nat) : List Nat := filterGo p l []

/-- The vertices that extend `τ` to a clique of the alpha-edge graph one dimension up: the alpha
neighbours `v > last τ` of `last τ` that are alpha neighbours of every vertex of `τ` — one merge
walk per vertex over the increasing neighbour lists (`interS`), no hashing (`mem_upCands`). -/
def upCands (anb : Array (List Nat)) (τ : List Nat) : List Nat :=
  let w := τ.getLast?.getD 0
  τ.dropLast.foldl (fun acc u => interS acc (anb.getD u []))
    (filterB (fun v => decide (w < v)) (anb.getD w []))

/-- **The lazy cofaces** (`DualAlpha.Spec.lazyCofaces`): every `τ ∈ F` extended by an alpha neighbour
`v` of its last vertex with `v > last τ` adjacent to all of `τ` (`upCands`), kept when every facet
is in `F`. Generated in lexicographic order (no sort, no dedup). (`_Es`: the edge set, no longer
read: adjacency is read off the sorted neighbour lists.) -/
def up (_Es : HashSet (List Nat)) (anb : Array (List Nat)) (F : List (List Nat)) :
    List (List Nat) :=
  let Fs := HashSet.ofList F
  (parMap (fun τ => ((upCands anb τ).map fun v => τ ++ [v]).filter
      fun σ => σ.all fun u => Fs.contains (σ.erase u)) F 64).flatten

/-! ## The levels -/

/-- The result of a build: candidates and accepted simplices per dimension `0 … maxDim`. -/
structure Levels where
  cand : List (List (List Nat))
  acc : List (List (List Nat))

/-- The link constraint set of `s = τ ++ [w]` (dimension `≥ 2`): the common alpha neighbours of
the facet `τ` (`DualAlpha.Spec.qp_restrict_link`, `link_subset_common`), within `2r` of `w`
(`DualAlpha.qp_restrict_common`). -/
def linkSet (anb ball : Array (List Nat)) (s : List Nat) : List Nat :=
  let τ := s.dropLast
  let w := s.getLast?.getD 0
  let common := τ.tail.foldl (fun acc u => interS acc (anb.getD u [])) (anb.getD (s.headD 0) [])
  interS common (ball.getD w [])

/-- The decider for dimension `≥ 2`. -/
def Cfg.decideHi (C : Cfg) (T : Trunc) (anb ball : Array (List Nat)) (s : List Nat) :
    Option Bool :=
  C.decideFast T (linkSet anb ball s) s

/-- **Untrusted**: the float context of every vertex over its `2r`-ball (the ball as an array,
and its rows `q_j`, squared norms and scale, computed once per vertex instead of once per edge
QP), in parallel. -/
def ballCtx (C : Cfg) (ball : Array (List Nat)) : Array (Array Nat × FCtx) :=
  (parMap (fun u => let b := (ball.getD u []).toArray; (b, mkFCtx C u b)) (List.range C.N) 16).toArray

/-- Untrusted: the position of `z` in the increasing array `a` (binary search, `f` steps). -/
def binGo (a : Array Nat) (z : Nat) : Nat → Nat → Nat → Nat
  | 0, lo, _ => lo
  | f + 1, lo, hi =>
    if lo < hi then
      let mid := (lo + hi) / 2
      if a[mid]! < z then binGo a z f (mid + 1) hi else binGo a z f lo mid
    else lo

/-- Untrusted: the merge walk of `posMerge` from position `i` (`f` steps at most). -/
def posGo (a : @& Array Nat) : Nat → Nat → @& List Nat → Array Nat → Array Nat
  | 0, _, _, out => out
  | f + 1, i, z :: zs, out =>
    if i < a.size then
      if a[i]! == z then posGo a f (i + 1) zs (out.push i) else posGo a f (i + 1) (z :: zs) out
    else out
  | _ + 1, _, [], out => out

/-- Untrusted: the positions in the increasing array `a` of the increasing list `q ⊆ a`
(one merge walk; shorter if `q ⊄ a`). -/
@[inline] def posMerge (a : Array Nat) (q : List Nat) (acc : Array Nat) : Array Nat :=
  posGo a a.size 0 q acc

/-- The hint source of the edges: the float rows of `x`'s ball context (`ballCtx`), selected by
position. Untrusted (any answer is allowed: `decideFastH_sound`). -/
def edgeHint (C : Cfg) (ctx : Array (Array Nat × FCtx)) : HintFn := fun x rest Zc =>
  if C.xf.size != C.N * C.m then none
  else
    let bk := ctx.getD x default
    let cons := (rest ++ Zc).toArray
    let bs := fun (acc : Array Nat) (v : Nat) => acc.push (binGo bk.1 v 64 0 bk.1.size)
    let p0 := rest.foldl bs #[]
    -- short `Zc` (the look-ahead filter): binary searches; long (edges): one merge walk
    let pos := if 16 * Zc.length < bk.1.size then Zc.foldl bs p0 else posMerge bk.1 Zc p0
    hintCore C bk.2 cons pos rest.length

/-- The decider for edges `[u, v]`: constraints = the common exact `2r`-ball of `u` and `v`
(`qp_restrict_2r` for `u`, `qp_restrict_common` for `v`); float hints from the ball contexts. -/
def Cfg.decideEdge (C : Cfg) (T : Trunc) (ball : Array (List Nat))
    (ctx : Array (Array Nat × FCtx)) (s : List Nat) : Option Bool :=
  C.decideFastH T (edgeHint C ctx)
    (interS (ball.getD (s.headD 0) []) (ball.getD (s.getLast?.getD 0) [])) s

/-- The next `n` levels above `F`: `(candidates, accepted)` per dimension. -/
def chain (d : List Nat → Option Bool) (Es : HashSet (List Nat)) (anb : Array (List Nat)) :
    Nat → List (List Nat) → Option (List (List (List Nat)) × List (List (List Nat)))
  | 0, _ => some ([], [])
  | n + 1, F => do
    let ck := up Es anb F
    let Lk ← filterDec d ck
    let r ← chain d Es anb n Lk
    return (ck :: r.1, Lk :: r.2)

/-! ## The top-down pass (faces of members are members: `DualAlpha.Spec.alphaMem_face`) -/

/-- The cliques of the alpha-edge graph one dimension up (`up` without the facet filter). -/
def cliquesUp (Es : HashSet (List Nat)) (anb : Array (List Nat)) (F : List (List Nat)) :
    List (List Nat) :=
  F.flatMap fun τ =>
    let w := τ.getLast?.getD 0
    ((anb.getD w []).filter fun v => decide (w < v) && τ.all fun u => Es.contains [u, v]).map
      fun v => τ ++ [v]

/-- The constraint set of a clique `s = x :: v :: more` whose facets are not known members: the
common alpha neighbours of the edge `{x, v}` (a member: `qp_restrict_link`), within `2r` of every
other vertex (`qp_restrict_common`). -/
def cliqueSet (anb ball : Array (List Nat)) (s : List Nat) : List Nat :=
  match s with
  | x :: v :: more =>
    more.foldl (fun acc u => interS acc (ball.getD u [])) (interS (anb.getD x []) (anb.getD v []))
  | _ => []

/-- Every facet of every simplex of `F`. -/
def facesOf (F : List (List Nat)) : List (List Nat) :=
  F.flatMap fun σ => σ.map fun u => σ.erase u

/-- Known verdicts per dimension: `(accepted, rejected)` hash sets. -/
abbrev Known := Array (HashSet (List Nat) × HashSet (List Nat))

/-- Untrusted: `l ∩ a` for the increasing array `a` (binary search per element of `l`). -/
def interArr (l : List Nat) (a : Array Nat) : List Nat :=
  l.filter fun z => let i := binGo a z 64 0 a.size; decide (i < a.size) && a[i]! == z

/-- **Untrusted**: does the float dual active set accept the clique `σ = x :: v :: more` with the
constraint set of `cliqueSet` (the common alpha neighbours of `{x, v}` within `2r` of `more`,
intersected here by binary search in the ball arrays of `ctx`)? The float rows come from `x`'s
ball context (`edgeHint`: every constraint is in `x`'s `2r`-ball). Any answer is allowed: it only
chooses which cliques the top-down pass looks at (`topDown_sound` holds for every choice). -/
def Cfg.floatAccepts (C : Cfg) (maxDim : Nat) (anb : Array (List Nat))
    (ctx : Array (Array Nat × FCtx)) (σ : List Nat) : Bool :=
  -- filtered: triangles, and the levels beyond `maxDim` (only their members are useful). Not the
  -- levels `3 … maxDim`: there almost every clique whose facets are accepted is accepted
  -- (measured: 0.6% / 0.05% rejected 3- / 4-simplex candidates on the largest test inputs), and
  -- the rare rejected one must be decided exactly anyway (it is a candidate of the chain)
  if 3 < σ.length && σ.length ≤ maxDim + 1 then true else
  match σ with
  | x :: v :: more =>
    let Z := more.foldl (fun acc u => interArr acc (ctx.getD u default).1)
      (interS (anb.getD x []) (anb.getD v []))
    let Zc := Z.filter (fun z => !more.contains z && z != x && z != v)
    match edgeHint C ctx x (v :: more) Zc with
    | some h => !h.reject
    | none => true
  | _ => true

/-- `l.filter keep`, with `keep` evaluated in parallel chunks. -/
def filterPar (keep : List Nat → Bool) (l : List (List Nat)) : List (List Nat) :=
  (l.zip (parMap keep l 512)).filterMap fun p => if p.2 then some p.1 else none

/-- **The look-ahead levels** of the next `n` dimensions above `F` (bottom first): level `j + 1`
is the lazy cofaces (`up`) of level `j`, restricted to the cliques the float hint accepts
(`keep`) — except the top level, which is decided exactly anyway. So, when the float hint is
right, level `j` is the alpha complex's level, and the top-down pass certifies exactly the
maximal simplices; a clique the float hint wrongly drops is decided by the bottom-up chain. A
level for which `stop d (size) (size below)` holds stops the look-ahead (the chain then decides the rest). Only soundness
of the known verdicts matters (`topDown_sound`): every element is a clique whose first edge is
an alpha edge, whatever `keep` says. -/
def pseudoFrom (Es : HashSet (List Nat)) (anb : Array (List Nat)) (keep : List Nat → Bool)
    (stop : Nat → Nat → Nat → Bool) : Nat → Nat → List (List Nat) → List (List (List Nat))
  | _, 0, _ => []
  | d, n + 1, F =>
    let G0 := up Es anb F
    if stop d G0.length F.length then []
    else
      let G := if n == 0 then G0 else filterPar keep G0
      G :: pseudoFrom Es anb keep stop (d + 1) n G

/-- One level of the top-down pass: the cliques `cl` of this dimension, the accepted cliques
`above` one dimension up. Returns `(accepted, rejected)` and the accepted list of this level. -/
def topLevel (C : Cfg) (T : Trunc) (anb ball : Array (List Nat)) (hf : HintFn)
    (cl above : List (List Nat)) :
    (HashSet (List Nat) × HashSet (List Nat)) × List (List Nat) :=
  let faces : HashSet (List Nat) := HashSet.ofList (facesOf above)
  let todo := cl.filter fun σ => !faces.contains σ
  let vs := parMap (fun σ => C.decideAccH T hf (cliqueSet anb ball σ) σ) todo
  let tv := todo.zip vs
  let acc := tv.filterMap fun p => if p.2 == some true then some p.1 else none
  let rej := tv.filterMap fun p => if p.2 == some false then some p.1 else none
  ((faces.insertMany acc, HashSet.ofList rej), acc ++ cl.filter fun σ => faces.contains σ)

/-- The top-down recursion over the clique lists, given top first. -/
def topDownGo (C : Cfg) (T : Trunc) (anb ball : Array (List Nat)) (hf : HintFn) :
    List (List (List Nat)) → List (List Nat) → List (HashSet (List Nat) × HashSet (List Nat))
  | [], _ => []
  | cl :: rest, above =>
    let r := topLevel C T anb ball hf cl above
    r.1 :: topDownGo C T anb ball hf rest r.2

/-- **The top-down pass**: the look-ahead levels of dimension `2 … max(maxDim, m)`
(`pseudoFrom`: cliques of the alpha-edge graph that the float hint accepts) — **beyond `maxDim`**:
a simplex of dimension `> maxDim` is never output, but one exact witness for it certifies all its
faces — decided from the top: a clique that is a facet of an accepted clique one dimension up is
accepted with no QP (`alphaMem_face`); the others are decided (`decideFast`, constraints
`cliqueSet`). So an exact witness is computed only for the maximal simplices of the whole alpha
complex (measured on the largest test inputs: 99.7% of the accepted 3-simplices are faces of
accepted 4-simplices, and 72 758 accepted 4-simplices are certified by 7 765 6-simplex,
3 150 5-simplex and 2 789 4-simplex witnesses). An undecided clique is left out (the bottom-up chain then decides
it). Index `k` of the result holds dimension `k`. Only soundness matters (`topDown_sound`): a
known verdict is the truth. -/
def topDown (C : Cfg) (T : Trunc) (anb ball : Array (List Nat)) (hf : HintFn) (Es : HashSet (List Nat))
    (L1 : List (List Nat)) (maxDim : Nat) (keep : List Nat → Bool) : Known :=
  -- stop a level of dimension `d` (sizes `g` above `f`): beyond `maxDim` when it grows (those
  -- levels are not output: only worth it while they shrink), and anywhere above a memory cap
  let stop := fun (d g f : Nat) => decide (64 * (L1.length + C.N) < g) || (decide (maxDim < d) && decide (f < g))
  let cls := pseudoFrom Es anb keep stop 2 (max (maxDim - 1) (C.m - 1)) L1
  -- `cls` may stop early: index the levels it has (dimension k ↦ position k − 2 from the bottom)
  let sets := (topDownGo C T anb ball hf cls.reverse []).reverse
  (Array.range (maxDim + 1)).map fun k => if 2 ≤ k then sets.getD (k - 2) (∅, ∅) else (∅, ∅)

/-- The decider of the chain: a known verdict, else `decideHi`. -/
def Cfg.decideKnown (C : Cfg) (T : Trunc) (K : Known) (anb ball : Array (List Nat))
    (s : List Nat) : Option Bool :=
  let kv := K.getD (s.length - 1) (∅, ∅)
  if kv.1.contains s then some true
  else if kv.2.contains s then some false
  else C.decideHi T anb ball s

/-- The vertices. -/
def level0 (C : Cfg) : List (List Nat) := (List.range C.N).map fun v => [v]

/-- Build `Alpha(p, r)` up to `maxDim`, exactly. `none`: some verdict undecided. -/
def build (C : Cfg) (maxDim : Nat) : Option Levels := do
  let L0 := level0 C
  if maxDim = 0 then return { cand := [L0], acc := [L0] }
  let T := mkTrunc C
  let ball := ballArr C T
  let c1 := edgeCands C ball
  let ctx := ballCtx C ball
  let L1 ← filterDec (C.decideEdge T ball ctx) c1
  let Es := edgeSet L1
  let anb := anbArr C ball Es
  let K := topDown C T anb ball (edgeHint C ctx) Es L1 maxDim (C.floatAccepts maxDim anb ctx)
  let r ← chain (C.decideKnown T K anb ball) Es anb (maxDim - 1) L1
  return { cand := L0 :: c1 :: r.1, acc := L0 :: L1 :: r.2 }

/-! ## The bookkeeping (merge-walk) -/

/-- The merge-walk (tail recursive): for each query of `as` (sorted), is it in `bs` (strictly
sorted)? (`DualAlpha.Spec.isinSorted`, `isinSorted_eq`.) -/
def isinGo : @& List (List Nat) → @& List (List Nat) → List Bool → List Bool
  | [], _, acc => acc.reverse
  | _ :: as, [], acc => isinGo as [] (false :: acc)
  | a :: as, b :: bs, acc =>
    if a < b then isinGo as (b :: bs) (false :: acc)
    else if a = b then isinGo as (b :: bs) (true :: acc)
    else isinGo (a :: as) bs acc
termination_by as bs => as.length + bs.length

def isinS (as bs : List (List Nat)) : List Bool := isinGo as bs []

/-- The record of one dimension (`DualAlpha.Spec.record`). -/
structure Rec where
  deleted : List (List Nat)
  kept : List (List Nat)
  inserted : List (List Nat)
  deletedWithoutQP : Nat
  deletedByQP : Nat
  keptTests : Nat
  insertTests : Nat

def keepIf (l : List (List Nat)) (m : List Bool) (b : Bool) : List (List Nat) :=
  (l.zip m).filterMap fun p => if p.2 == b then some p.1 else none

def record (prev cand new : List (List Nat)) : Rec :=
  let inNew := isinS prev new
  let inCand := isinS prev cand
  let candInPrev := isinS cand prev
  { deleted := keepIf prev inNew false
    kept := keepIf prev inNew true
    inserted := keepIf new (isinS new prev) false
    deletedWithoutQP := (inCand.filter (· == false)).length
    deletedByQP := ((inCand.zip inNew).filter (fun p => p.1 && !p.2)).length
    keptTests := (candInPrev.filter (· == true)).length
    insertTests := (candInPrev.filter (· == false)).length }

/-- Strictly increasing rows, entries `< N`, length `k + 1`, rows strictly lexicographic: the
precondition of the merge-walk, checked on `prev` (linear). -/
def wellFormed (N k : Nat) (rows : List (List Nat)) : Bool :=
  rows.all (fun s => s.length == k + 1 && s.all (· < N) &&
    (s.zip s.tail).all (fun p => decide (p.1 < p.2))) &&
  (rows.zip rows.tail).all (fun p => decide (p.1 < p.2))

/-- One delta step from a given build result `b` (the record against `prev`): `deltaStep` with
`b = build C maxDim` (`deltaStep_eq`). The chain mode computes the builds of all steps in
parallel (`chainPar`) and then this record, step after step. -/
def deltaStepOf (C : Cfg) (maxDim : Nat) (b : Option Levels) (prev : Array (List (List Nat))) :
    Except String (Levels × List Rec) :=
  if (List.range (maxDim + 1)).all (fun k => wellFormed C.N k (prev.getD k [])) then
    match b with
    | none => .error "undecided verdict"
    | some L => .ok (L, (List.range (maxDim + 1)).map fun k =>
        record (prev.getD k []) (L.cand.getD k []) (L.acc.getD k []))
  else .error "prev is not a list of strictly increasing rows in strictly lexicographic order"

/-- **One delta step**: the new complex (exact, from scratch — it does not depend on `prev`,
`DualAlpha.Spec.deltaStep_arrays_indep`) and its record against `prev`, per dimension `0 … maxDim`.
No budget. `.error` if `prev` is not well formed or a verdict is undecided. -/
def deltaStep (C : Cfg) (maxDim : Nat) (prev : Array (List (List Nat))) :
    Except String (Levels × List Rec) :=
  deltaStepOf C maxDim (build C maxDim) prev

end DualAlpha
