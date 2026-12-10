# `lean/Synthetic/` — the alpha-complex engine: written in Lean, proved, compiled to C

The VERIFIED REFERENCE of the complexes stage (`DUALALPHA_ENGINE=lean`, opt in since 10 Dec 2026; the production path is the Python one, the default, faster on a GPU; `src/dualalpha/verified/engine.py`):
the alpha complex `A_0` of the certified input rows and the carried chain `A_0 → A_1 → … → A_l` with its
delta record, for every state of an item, in one process. The application logic is Lean code; Lean's
compiler emits the C; the proofs are about the very definitions that are compiled (erased at runtime).
The Python float path (`src/dualalpha/alpha.py`) stays as the readable reference, compared with the
engine only in the tests (`tests/test_engine.py`, `tests/test_verified_alpha.py`).

Findings, measurements and what changed in the pipeline: `docs/findings/lean_c_geometry_2026-12-09.md`
(and the first version, `docs/findings/verified_alpha_lean_2026-12-09.md`).

## Layout

| path | imports | what |
|---|---|---|
| `Exec/Basic.lean` | core | the exact input: integer coordinates (`p = c·2^E`), `r² = r2n/r2d`; `q`, `⟨·,·⟩`, the exact `2r` test |
| `Exec/Cert.lean` | core | the exact certificate checks of the first version: `checkAccept` (witness), `checkReject` (weak duality) |
| `Exec/Trunc.lean` | core | truncated coordinates `ct = ⌊c/2^w⌋` and the **`Int64` filters**: `nearF` (the `2r` test), `slackGe0` (one acceptance inequality); exact `Int` only when the filter's proved error bound does not decide |
| `Exec/Solver.lean`, `Exec/FloatHint.lean` | core | untrusted: the exact rational active set and the float working-set hint of the first version (the fallback) |
| `Exec/Hint.lean` | core | untrusted: the float dual active set v2 (flat arrays, multipliers, a minimiser pushed into the face interior) |
| `Exec/RejF.lean` | core | **the `Int64` filter of the rejection check** (`checkRejectF`): weak duality on coarse coordinates `ct2 = ⌊c / 2^(w+s)⌋` with small multipliers, proved error bound and no overflow |
| `Exec/Fast.lean` | core | **the fast decider**: witness description `(u, J, y, δ)` by Bareiss/Cramer on a `k × k` minor, checked by `checkAcceptW` (only the `k` Cramer rows exactly; norm and Voronoi inequalities through `Int64` filters); rejection through `checkRejectF`, else `checkRejectQ`; any hint source (`decideFastH`); fallback = the first version's exact path |
| `Exec/Delta.lean` | core + `Std.HashSet` | balls, per-vertex float contexts (`ballCtx`), edge candidates, alpha-neighbour lists (scanned over the `2r`-ball), constraint sets (`interS`, `linkSet`, `cliqueSet`), the lazy cofaces by merge walks (`upCands`, `up`), **the look-ahead top-down pass** (`pseudoFrom`, `topDown`, any filter `keep`), the levels, `build`, the merge-walk record, `deltaStepOf` / `deltaStep` |
| `Exec/Chain.lean` | core | **the chain with the builds in parallel**: `chainSeq` (the sequential iteration of `deltaStep`), `chainPar` (a window of builds as tasks, recorded in order, each result folded into the output at once) |
| `Main.lean` | core | the `verified_alpha` executable: one state, or a **chain** (`chainPar`; prev kept in memory); `--serve`: many requests per process |
| `Dev/Stats.lean`, `Dev/Prof.lean` | core | `tt_stats`, `tt_prof`: filter hit rates and phase profile (development only) |
| `Proofs/*.lean` | Mathlib, `Carried` | the theorems below; `Proofs/Axioms.lean` prints their axioms |

## What is proved

The specification is `Carried` (`Carried.level` / `cand` / `record`, the alpha membership `alphaMem`), with
the **true** oracle `memT σ = decide (alphaMem p r σ)` and the code's exact `2r` graph.

| theorem | statement |
|---|---|
| `sum64_toInt`, `bitBound_spec` | the tail-recursive `Int64` sums are the integer sums: no overflow is possible (`m · 2^(2B+4) ≤ 2^61`) |
| **`nearF_eq`** | the filtered `2r` test **is** the exact one (`|d² − 4^w d'²| ≤ 4^w(2|d'|+1)`, `sq_approx`) |
| **`slackGe0_iff`** | the filtered acceptance inequality **is** the exact one (`slack_coord`) |
| **`checkAcceptW_sound`** | a passing witness-description check is a witness of the QP: the `k` Cramer rows imply the `m`-dimensional equalities (`dotE_wit`), the norm passes the proved `Int64` filter (`normOK_sound`), the inequalities `slackGe0_iff` (`accept_of`) |
| **`checkRejectF_sound`**, `rej_math` | a passing `Int64` rejection filter is a passing `checkReject`: with `q = U q̂ + δ`, `|δ| < U`, `U² (den Â − Q̂ − den Err₁ − Err₂) ≤ den Σ c_j ‖q_j‖² − ‖E‖²`, and every `Int64` operation is exact under the runtime guards |
| `checkRejectQ_eq` | the cached rejection check is `checkReject` (hence `checkReject_sound`, weak duality) |
| **`qp_lift`** | restriction lemma: the link of a member face (`qp_restrict_link`) + the **common `2r` ball** (a point farther than `2r` from a vertex of `σ` can never be closer to a witness than `σ`) |
| `decideFastH_sound`, `decideFast_sound` | every verdict of the fast decider is alpha membership, **for any (untrusted) hint source** (every verdict is an exact check) |
| `decideEdge_sound`, `decideHi_sound` | the constraint sets used (`ball u ∩ ball v`; the facet's common alpha neighbours `∩ ball w`) lift |
| `clique_sound`, **`topDown_sound`**, `pseudo_ok_from`, `decideKnown_sound` | the look-ahead top-down pass: its levels (up to dimension `max(maxDim, m)`, chosen by an untrusted float filter and any stop rule) are cliques on an alpha edge; a clique that is a facet of an accepted clique is a member (`alphaMem_face`); every known verdict is the truth |
| **`decideAccH_sound`**, `decideAccH_some` | the top-down decider with the float hint: it declines (`none`) every clique the hint rejects (no certificate: the bottom-up chain decides the real candidates); every `some b` it returns is the truth for any hint (`decideAccH_some`: `some` comes from `decideFastH`); the hint is threaded through `topLevel`/`topDown` as a free `HintFn` (`clique_sound`, `topLevel_sound`) |
| `up_def` | the parallel `up` is the sequential `flatMap` |
| **`mem_upCands`**, `upCands_sorted` | the clique extensions of `τ` by merge walks over the sorted alpha-neighbour lists are exactly the vertices `v > last τ` adjacent to every vertex of `τ` (no edge-set hashing in `up`) |
| `edge_near`, `anbArr_getD` | an alpha edge is a `2r` pair, so the alpha-neighbour list of `u` is computed over `u`'s `2r`-ball only |
| `filterB_eq` | the borrowed (`@&`) filter is `List.filter` |
| **`chainPar_eq`** | the chain mode (builds of a window of states as tasks, any window, any fold of the results) **is** `chainSeq`, the sequential iteration of `deltaStep`; so `deltaStep_spec` holds for every state of the compiled chain |
| **`build_exact`** | `build C d = some L` ⇒ level `k ≤ d` read as Finsets is exactly `{σ : |σ| = k+1, alphaMem p r σ}` |
| `build_sorted` | each level is strictly lexicographic, of strictly increasing rows |
| `record_spec`, **`deltaStep_spec`** | the compiled record (deleted / kept / inserted rows and the four counts) is `Carried.record` of the specification, for any well-formed `prev` |
| `alphaMem_smul` | similarity invariance: the integer configuration has the float64 input's complex |

`#print axioms` (in `Proofs/Axioms.lean`, shown by `lake build Synthetic`): every theorem depends only on
`propext`, `Classical.choice`, `Quot.sound`. No `sorry`, no `native_decide`, no new axiom, no `@[extern]`,
no `implemented_by`.

## PROVED / TESTED / ASSUMED

| claim | status | where |
|---|---|---|
| the engine's level `k` is the alpha complex of the parsed configuration | **PROVED** | `build_exact` |
| the engine's delta record is `Carried.record` of the specification | **PROVED** | `deltaStep_spec` |
| the `Int64` filters never overflow and decide exactly | **PROVED** | `nearF_eq`, `slackGe0_iff`, `sum64_toInt`, `normOK_sound`, `checkRejectF_sound` |
| skipping the `m`-dimensional equalities of a witness (only the `k` Cramer rows are checked) | **PROVED** | `dotE_wit`, `checkAcceptW_sound` |
| the constraint-set restrictions and the (look-ahead) top-down shortcut are exact, whatever the float filter says | **PROVED** | `qp_lift`, `topDown_sound`, `pseudo_ok_from` |
| `prev` with a negative count or id | **REFUSED** by the I/O shell (status 2; `test_negative_prev_ids_are_refused`) |
| an input file that does not hold exactly the integers its counts announce (truncated / trailing) | **REFUSED** by the I/O shell (status 2; `test_truncated_or_overlong_input_is_refused`; before: missing integers were read as `0`, status 0) |
| `prev` given by Python is well formed (sorted rows, lexicographic) | **CHECKED at runtime** (O(n), `wellFormed`; proved sufficient: `wellFormed_sound`); refused otherwise |
| float64 → integer conversion (`dyadic_config`) is exact | **TESTED** bit for bit (`test_dyadic_config_is_exact`) |
| the engine's output equals the Python reference | **TESTED** on all pilot items (A_0 and 3-state chains, every field), random clouds in R², R³, R⁵, R⁷, exact ties; golden outputs byte for byte (`tests/golden/`) |
| the decider never stays undecided | **TESTED** (completeness not proved: `none` makes the run fail loudly, never observed; `test_undecided_status_raises`) |
| the Lean kernel, the Lean compiler and runtime (GMP `Int`, `Std.HashSet`, `Task`), the C compiler, the I/O shell (`Main.lean`) | **ASSUMED** (trusted base) |
| the float hints (`Hint.lean`, `FloatHint.lean`, `Solver.lean`), the float filter of the look-ahead (`floatAccepts`), the ball contexts (`ballCtx`, `edgeHint`) | **UNTRUSTED** — their output is always checked or only chooses what is checked; any output is allowed |

## Work the proofs let the program skip

| skipped | because |
|---|---|
| a rational solve of the working set (Rat Gauss with gcds) in the common case | any multipliers of the right signs are a valid rejection (`checkReject_sound`); any exact point is a witness (`checkAcceptE_sound`): float multipliers are rounded, the witness is solved on a `k × k` minor |
| big-integer arithmetic for the `2r` test and almost every acceptance inequality | `nearF_eq`, `slackGe0_iff` (machine integers with a proved error bound) |
| QP constraints outside the facet's link and the common `2r` ball | `qp_lift` |
| every QP of a clique that is a facet of an accepted clique: with the look-ahead up to dimension `max(maxDim, m)`, an exact witness is computed **only for the maximal simplices** of the whole alpha complex (S³/Q8 c0: 72 758 accepted 4-simplices, 102 381 3-simplices and 76 033 triangles certified by ~12 700 witnesses of dimension 4–8 instead of ~251 000) | `topDown_sound`, `pseudo_ok_from` (`alphaMem_face`) |
| the `m`-dimensional equalities and the big-integer norm of each witness | `dotE_wit` (Cramer rows), `normOK_sound` (`Int64` filter) |
| GMP arithmetic in 99% of the rejection certificates | `checkRejectF_sound` (`Int64` filter on coarse coordinates) |
| lexsorts, deduplication, `isin_rows` | `build_sorted`, `up_rep` (generation order), `isinS_eq` (merge walk) |
| re-reading / re-sorting `prev` between states | chain mode: `prev` is the previous output, sorted by `build_sorted` |
| the clique tests of `up` by edge-set lookups (allocating `[u, v]`, hashing) and the `N²` scan of the alpha-neighbour lists | `mem_upCands` (merge walks), `edge_near` (only the `2r`-ball) |
| waiting for state `l − 1` before building state `l` | `chainPar_eq`: the complex does not depend on `prev`; builds of a window run in parallel |
| the per-state parallel re-verification (`VerifiedChecker`, removed 10 Dec 2026) | the engine IS the production path (`build_exact`, `deltaStep_spec`) |

## Build

The executables need only the Lean toolchain (`lean-toolchain`: v4.36.0); no Mathlib build.

```bash
curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
source ~/.elan/env
cd lean
lake build verified_alpha tt_events tt_reduction    # ~1-2 min; lean/.lake/build/bin/
lake exe cache get && lake build Synthetic Geometry  # the proofs (optional; prints the axioms)
```

macOS arm64: the same commands (elan ships `aarch64-apple-darwin`; install the Xcode command line tools
once). Colab / Linux x86_64: `tools/colab/remote/setup_env.sh` does it.

## Interface

```python
from topology.verified import engine as EN
A = EN.alpha_complex(points, r, max_dim)                       # {k: (n_k, k+1) int64, lexicographic}
steps = EN.alpha_chain(A0, [(Y_1, r_1), (Y_2, r_2)], max_dim)  # [dict(A, d (the record), seconds_delta)]
```
`DUALALPHA_ENGINE=python` gives the same dicts from the Python reference. Executable: `verified_alpha INPUT OUTPUT`
(formats in `Main.lean`; the chain format starts with the integer 4848). Chain window (states built at
once): `DUALALPHA_ENGINE_STATES`, default half the cores (`nproc`) clamped to 2–8. Persistent mode:
`verified_alpha --serve` reads one `INPUT OUTPUT` request per line on stdin and writes the exit status
(`0`, `3` refused/undecided, `1` I/O or parse error, `2` bad request line) as one line on stdout; it saves
the process start (~5–8 ms) per item. On status `1` the OUTPUT file is NOT written (a file left by an earlier
request with the same path is stale): a client must read OUTPUT only after `0` or `3`; paths cannot contain
spaces or tabs (such a line is answered `2`). The Python binding uses it (`src/dualalpha/verified/engine.run_exe`: one
persistent `Popen` per process, restarted once if it dies; OUTPUT deleted before each request; one-shot form
for paths with whitespace or `DUALALPHA_ENGINE_SERVE=0`).

Measured (10 Dec 2026, 2 shared cores; findings §11): A_0 from scratch, Lean / Python float —
ppc c0 3.27 / 4.25 s, S³/Q8 c0 4.79 / 5.49 s, S³ c1 0.46 / 0.76 s, tiny items 0.026 / 0.018 s;
3-state chains: ppc c1 9.8 / 12.3 s, S³ c1 3.4 / 5.8 s.
