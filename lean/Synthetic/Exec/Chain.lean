import Synthetic.Exec.Delta

/-!
# The chain `A_0 → A_1 → … → A_S` with the builds in parallel (runtime)

The new complex of a state does not depend on `prev` (only its record does: `deltaStep` is
`deltaStepOf C maxDim (build C maxDim) prev`). So the chain mode starts the builds of the next
`W` states as tasks (`Task.spawn`, dedicated threads; every build is itself parallel inside) and
records the states in order as their builds finish, folding each result into the output (`f`, the
serialiser) as soon as it is recorded: at most `W` complexes are in flight.

`chainPar_eq`: the result is the sequential iteration `chainSeq` of `deltaStep`, state after
state, for every window `W` and every fold `f`.
-/

namespace Synthetic

/-- The previous complex for the next state: the accepted levels `0 … maxDim`. -/
def nextPrev (maxDim : Nat) (L : Levels) : Array (List (List Nat)) :=
  ((List.range (maxDim + 1)).map fun k => L.acc.getD k []).toArray

/-- **The chain, sequentially**: `deltaStep` from state to state (the previous state's complex is
the next `prev`), each result folded into `b` by `f`; stops at the first error. Returns the fold,
the number of states done, and the error, if any. -/
def chainSeq (f : β → Levels → List Rec → β) (maxDim : Nat) :
    List Cfg → Array (List (List Nat)) → β → Nat → β × Nat × Option String
  | [], _, b, i => (b, i, none)
  | C :: Cs, prev, b, i =>
    match deltaStep C maxDim prev with
    | .error e => (b, i, some e)
    | .ok (L, recs) => chainSeq f maxDim Cs (nextPrev maxDim L) (f b L recs) (i + 1)

/-- The build of a state, started as a task on a dedicated thread. -/
def spawnBuild (maxDim : Nat) (C : Cfg) : Cfg × Task (Option Levels) :=
  (C, Task.spawn (prio := .dedicated) fun _ => build C maxDim)

/-- The window minus its head, refilled with the build of the next waiting state. -/
def refill (maxDim : Nat) (ts : List (Cfg × Task (Option Levels))) (rest : List Cfg) :
    List (Cfg × Task (Option Levels)) :=
  ts ++ (rest.take 1).map (spawnBuild maxDim)

/-- The parallel chain from the result `cur` of the state just recorded: on success, fold it,
start the next waiting build (`refill`, an argument: it is evaluated before the next `get`),
record the next state of the window. -/
def chainGo (f : β → Levels → List Rec → β) (maxDim : Nat)
    (win : List (Cfg × Task (Option Levels))) (rest : List Cfg)
    (cur : Except String (Levels × List Rec)) (b : β) (i : Nat) : β × Nat × Option String :=
  match cur with
  | .error e => (b, i, some e)
  | .ok (L, recs) =>
    match win with
    | [] => (f b L recs, i + 1, none)
    | (C, t) :: ts =>
      chainGo f maxDim (refill maxDim ts rest) (rest.drop 1)
        (deltaStepOf C maxDim t.get (nextPrev maxDim L)) (f b L recs) (i + 1)
termination_by win.length + 2 * rest.length
decreasing_by
  simp only [refill, List.length_append, List.length_map, List.length_take, List.length_drop,
    List.length_cons]
  omega

/-- **The chain with the builds in parallel**: the builds of a window of `max W 1` states run as
tasks; the states are recorded in order. Equal to `chainSeq` (`chainPar_eq`). -/
def chainPar (f : β → Levels → List Rec → β) (maxDim W : Nat) (Cs : List Cfg)
    (prev : Array (List (List Nat))) (b : β) : β × Nat × Option String :=
  match (Cs.take (max W 1)).map (spawnBuild maxDim) with
  | [] => (b, 0, none)
  | (C, t) :: ts =>
    let rest := Cs.drop (max W 1)
    chainGo f maxDim (refill maxDim ts rest) (rest.drop 1) (deltaStepOf C maxDim t.get prev) b 0

end Synthetic
