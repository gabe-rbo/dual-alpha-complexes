import Synthetic.Exec.Chain

/-!
# `verified_alpha` — the command-line entry point

```
verified_alpha INPUT OUTPUT
```

INPUT (ASCII, whitespace separated integers):
`N m maxDim`, `r2n r2d`, the `N·m` coordinates (row-major, arbitrary-size integers), then for
`k = 0 … maxDim`: `n_k` followed by `n_k · (k+1)` vertex ids (the previous complex; `0` rows for
a from-scratch build).

OUTPUT (binary, little-endian int64): `magic = 0x41504c4156524556` ("VERVALPA"), `status`
(0 = ok, 1 = undecided, 2 = malformed prev, or a file that does not hold exactly the integers its counts announce), `maxDim`; then for each `k`:
`n_cand`, `n_new`, the new rows, `n_deleted`, rows, `n_kept`, rows, `n_inserted`, rows,
`deleted_without_qp`, `deleted_by_qp`, `kept_tests`, `insert_tests`.
-/

open Synthetic

def pushI64 (b : ByteArray) (i : Int) : ByteArray := Id.run do
  let u : UInt64 := if i ≥ 0 then i.toNat.toUInt64 else (18446744073709551616 - (-i).toNat).toUInt64
  let mut b := b
  for k in [0:8] do
    b := b.push ((u >>> (8 * k).toUInt64) &&& 0xff).toUInt8
  return b

def pushRows (b : ByteArray) (rows : List (List Nat)) : ByteArray := Id.run do
  let mut b := pushI64 b rows.length
  for s in rows do
    for v in s do
      b := pushI64 b v
  return b

def parseInts (s : String) : Except String (Array Int) := do
  let mut out : Array Int := #[]
  for tok in s.split (fun c => c == ' ' || c == '\n' || c == '\t' || c == '\r') do
    if tok.isEmpty then continue
    match tok.toString.toInt? with
    | some v => out := out.push v
    | none => throw s!"not an integer: {tok}"
  return out

/-- The exact size in bytes of `stepBytes` for one state (so its buffer is allocated once). -/
def stepSize (maxDim : Nat) (L : Levels) (recs : List Rec) : Nat := Id.run do
  let mut n := 0
  for k in [0:maxDim + 1] do
    let R := recs.getD k { deleted := [], kept := [], inserted := [], deletedWithoutQP := 0,
                           deletedByQP := 0, keptTests := 0, insertTests := 0 }
    n := n + 9 + (k + 1) * ((L.acc.getD k []).length + R.deleted.length + R.kept.length +
      R.inserted.length)
  return 8 * n

/-- The bytes of one delta step's result (the block format above). -/
def stepBytes (b0 : ByteArray) (maxDim : Nat) (L : Levels) (recs : List Rec) : ByteArray := Id.run do
  let mut b := b0
  for k in [0:maxDim + 1] do
    let R := recs.getD k { deleted := [], kept := [], inserted := [], deletedWithoutQP := 0,
                           deletedByQP := 0, keptTests := 0, insertTests := 0 }
    b := pushI64 b (L.cand.getD k []).length
    b := pushRows b (L.acc.getD k [])
    b := pushRows b R.deleted
    b := pushRows b R.kept
    b := pushRows b R.inserted
    b := pushI64 b R.deletedWithoutQP
    b := pushI64 b R.deletedByQP
    b := pushI64 b R.keptTests
    b := pushI64 b R.insertTests
  return b

/-- Read `maxDim + 1` row blocks (`n_k`, then `n_k · (k+1)` ids) starting at `pos`. A negative
count or id is malformed input (`false`): it is never read as `0` (`Int.toNat` would). -/
def readRows (g : Nat → Int) (maxDim : Nat) (pos0 : Nat) : Array (List (List Nat)) × Nat × Bool :=
  Id.run do
  let mut pos := pos0
  let mut ok := true
  let mut prev : Array (List (List Nat)) := #[]
  for k in [0:maxDim + 1] do
    if g pos < 0 then ok := false
    let nk := (g pos).toNat
    pos := pos + 1
    let mut rows : Array (List Nat) := Array.mkEmpty nk
    for _ in [0:nk] do
      let mut s : Array Nat := Array.mkEmpty (k + 1)
      for _ in [0:k + 1] do
        if g pos < 0 then ok := false
        s := s.push (g pos).toNat
        pos := pos + 1
      rows := rows.push s.toList
    prev := prev.push rows.toList
  return (prev, pos, ok)

def mkCfg (N m : Nat) (xs : Array Int) (r2n r2d : Int) : Cfg :=
  let C0 : Cfg := { N := N, m := m, xs := xs, r2n := r2n, r2d := r2d }
  { C0 with xf := ⟨C0.xs.map toF⟩ }

/-- Phase timings on stderr when `DUALALPHA_ENGINE_TIMING` is set (development; no effect on output). -/
def tick (msg : String) (t0 : Nat) : IO Nat := do
  let t ← IO.monoNanosNow
  if (← IO.getEnv "DUALALPHA_ENGINE_TIMING").isSome then
    IO.eprintln s!"[timing] {msg}: {(t - t0) / 1000000} ms"
  return t

/-- **Chain mode**: `CHAIN` (the integer 4848 = 0x12f0 marks it), `S maxDim N`, the rows of
`A_0`, then per state `m r2n r2d` and the `N · m` coordinates. Every state is one `deltaStep`
against the previous state's complex, which stays in memory (no re-reading, no re-sorting:
`build_sorted`). The builds of a window of states run in parallel (`chainPar`; window
`DUALALPHA_ENGINE_STATES`, default half the cores, clamped to `2 … 8`); the result is the sequential iteration of `deltaStep`
(`chainPar_eq`). Output: `magic, status, maxDim, S`, then per state the block of the
single-state format; on an error, `status` is `1` (undecided) or `2` (malformed) and the
number of states done follows. -/
def runChain (ints : Array Int) (out : String) : IO UInt32 := do
  let t ← IO.monoNanosNow
  let g := fun (i : Nat) => ints.getD i 0
  let S := (g 1).toNat
  let maxDim := (g 2).toNat
  let N := (g 3).toNat
  let (prev0, pos0, okRows) := readRows g maxDim 4
  if !okRows then
    let mut b := pushI64 ByteArray.empty 0x41504c4156524556
    b := pushI64 b 2
    b := pushI64 b maxDim
    b := pushI64 b 0
    IO.FS.writeBinFile out b
    IO.eprintln "state 0: negative row count or vertex id in prev"
    return 3
  let mut pos := pos0
  let mut cfgs : Array Cfg := #[]
  for _ in [0:S] do
    let m := (g pos).toNat
    let r2n := g (pos + 1)
    let r2d := g (pos + 2)
    let C := mkCfg N m (ints.extract (pos + 3) (pos + 3 + N * m)) r2n r2d
    pos := pos + 3 + N * m
    if C.r2d ≤ 0 || C.r2n < 0 then throw (IO.userError "need r2d > 0 and r2n ≥ 0")
    cfgs := cfgs.push C
  if pos != ints.size then
    -- a short (truncated) or overlong file: never read missing integers as `0` (`getD`)
    let mut b := pushI64 ByteArray.empty 0x41504c4156524556
    b := pushI64 b 2
    b := pushI64 b maxDim
    b := pushI64 b 0
    IO.FS.writeBinFile out b
    IO.eprintln s!"the input holds {ints.size} integers, its counts announce {pos}"
    return 3
  -- the window: `DUALALPHA_ENGINE_STATES`, else half the available cores (`nproc`), clamped to `2 … 8`
  -- (each build is itself parallel; at most `W` complexes are in memory at once)
  let nproc ← if S ≤ 2 then pure 4 else try
      let o ← IO.Process.output { cmd := "nproc" }
      pure ((o.stdout.toList.filter Char.isDigit |> String.ofList).toNat?.getD 4)
    catch _ => pure 4
  let W := ((← IO.getEnv "DUALALPHA_ENGINE_STATES").bind String.toNat?).getD (min 8 (max 2 (nproc / 2)))
  let t ← tick s!"{S} states parsed" t
  -- one buffer per state (allocated at its exact size), written one after the other: the
  -- output is never copied into one growing array (that held up to ~3x its size in memory)
  let (body, done, err) :=
    chainPar (fun (acc : Array ByteArray) L recs =>
        acc.push (stepBytes (ByteArray.emptyWithCapacity (stepSize maxDim L recs)) maxDim L recs))
      maxDim W cfgs.toList prev0 #[]
  let t ← tick s!"{done} states built and serialised" t
  match err with
  | some e =>
    let mut b := pushI64 ByteArray.empty 0x41504c4156524556
    b := pushI64 b (if e == "undecided verdict" then 1 else 2)
    b := pushI64 b maxDim
    b := pushI64 b done
    IO.FS.writeBinFile out b
    IO.eprintln s!"state {done}: {e}"
    return 3
  | none =>
    let mut b := pushI64 ByteArray.empty 0x41504c4156524556
    b := pushI64 b 0
    b := pushI64 b maxDim
    b := pushI64 b S
    IO.FS.withFile out .write fun h => do
      h.write b
      for c in body do h.write c
    let _ ← tick "written" t
    return 0

def run (inp out : String) : IO UInt32 := do
  let t0 ← IO.monoNanosNow
  let txt ← IO.FS.readFile inp
  let ints ← match parseInts txt with
    | .ok v => pure v
    | .error e => throw (IO.userError e)
  let _ ← tick "read and tokenised" t0
  if ints.getD 0 0 == 4848 then return ← runChain ints out
  let g := fun (i : Nat) => ints.getD i 0
  let N := (g 0).toNat
  let m := (g 1).toNat
  let maxDim := (g 2).toNat
  let C := mkCfg N m (ints.extract 5 (5 + N * m)) (g 3) (g 4)
  if C.r2d ≤ 0 || C.r2n < 0 then throw (IO.userError "need r2d > 0 and r2n ≥ 0")
  let (prev, endPos, okRows) := readRows g maxDim (5 + N * m)
  let mut b : ByteArray := ByteArray.empty
  b := pushI64 b 0x41504c4156524556
  if !okRows then
    b := pushI64 b 2
    b := pushI64 b maxDim
    IO.FS.writeBinFile out b
    IO.eprintln "negative row count or vertex id in prev"
    return 3
  if endPos != ints.size then
    -- a short (truncated) or overlong file: never read missing integers as `0` (`getD`)
    b := pushI64 b 2
    b := pushI64 b maxDim
    IO.FS.writeBinFile out b
    IO.eprintln s!"the input holds {ints.size} integers, its counts announce {endPos}"
    return 3
  match deltaStep C maxDim prev with
  | .error e =>
    b := pushI64 b (if e == "undecided verdict" then 1 else 2)
    b := pushI64 b maxDim
    IO.FS.writeBinFile out b
    IO.eprintln e
    return 3
  | .ok (L, recs) =>
    b := pushI64 b 0
    b := pushI64 b maxDim
    IO.FS.writeBinFile out (stepBytes b maxDim L recs)
    return 0

/-- **Persistent mode** (`verified_alpha --serve`): one request per line on stdin, `INPUT OUTPUT`
(the two paths of the one-shot form, separated by a tab or a space); for each, the run's exit
status is written as one line on stdout (`0` ok, `3` refused/undecided — the output file says
which —, `1` an I/O or parse error, whose message goes to stderr). Ends at end of input. Saves the
process start per item; the one-shot form is unchanged. -/
def serve (stdin : IO.FS.Stream) (stdout : IO.FS.Stream) : IO UInt32 := do
  -- a bounded loop (no `partial`): 2^62 requests
  for _ in [0:(2 : Nat) ^ 62] do
    let line ← stdin.getLine
    if line.isEmpty then break
    let mut parts : Array String := #[]
    for tok in line.split (fun c => c == ' ' || c == '\t' || c == '\n' || c == '\r') do
      if !tok.isEmpty then parts := parts.push tok.toString
    match parts.toList with
    | [inp, out] =>
      let code ← try run inp out catch e => do
        IO.eprintln s!"{e}"
        pure 1
      stdout.putStrLn s!"{code}"
    | _ =>
      IO.eprintln s!"bad request line: {parts.toList}"
      stdout.putStrLn "2"
    stdout.flush
  return 0

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--serve"] => serve (← IO.getStdin) (← IO.getStdout)
  | [inp, out] => run inp out
  | _ =>
    IO.eprintln "usage: verified_alpha INPUT OUTPUT | verified_alpha --serve"
    return 2
