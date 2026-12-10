# Dual Alpha Complexes

Alpha complexes **without the Delaunay triangulation**, by dual active set quadratic programming, in PyTorch
(CPU / CUDA / Apple MPS), with exact verification of every verdict, an incremental ("delta") version for
sequences of point clouds, and a Lean 4 formalization of the decision procedure.

**Formally verified.** The exact engine (`lean/DualAlpha`, compiled to C by Lean's own compiler) is proved in
Lean 4 to output exactly the alpha complex (`build_exact`) and the exact incremental update (`deltaStep_spec`);
the shortcuts it takes (top-down face inheritance, integer filters, parallel chains) are each justified by a
theorem about the compiled code. No `sorry`, no `native_decide`, no new axioms: `#print axioms` shows only
`propext`, `Classical.choice`, `Quot.sound`. The PyTorch implementation is checked against this verified engine
bit for bit in the test suite and benchmarks (see the PROVED / TESTED / ASSUMED table below).

> **Credit.** This is an independent reimplementation and extension of the dual active set method of
> E. Carlsson and J. Carlsson, *Computing the alpha complex using dual active set quadratic programming*
> ([arXiv:2310.00536](https://arxiv.org/abs/2310.00536)). **All credit for the method is theirs.** Their reference
> implementation is a set of MAPLE worksheets (see the paper); ours shares no code with it. Please cite their paper
> (BibTeX below) whenever you use this software.

Developed by Gabriel Ribeiro, Universidade Federal de Minas Gerais (UFMG), Belo Horizonte, Brazil.

## Contents

1. [The alpha complex](#the-alpha-complex)
2. [What this repository adds](#what-this-repository-adds)
3. [Correctness](#correctness)
4. [Install](#install) · [Quickstart](#quickstart) · [API](#api)
5. [Lean](#lean) · [Tests](#tests) · [Benchmarks](#benchmarks)
6. [Limitations](#limitations) · [Citation](#citation) · [License](#license)

## The alpha complex

Let `S = {x_1, ..., x_N}` be points in `R^m` and `r >= 0`. The radius-restricted Voronoi cell of `x` is
`V_x(r) = V_x ∩ B(x, r)`. The **alpha complex** `Alpha(S, r)` consists of the simplices `{x_0, ..., x_k}` whose
radius-restricted cells have a common point. It is the nerve of the cells, hence homotopy equivalent to the union
of the balls `B(x, r)` (nerve lemma), and it is a subcomplex of the Delaunay triangulation.

Classical algorithms start by building the whole Delaunay triangulation, which becomes intractable as the ambient
dimension grows even when the alpha complex itself is small. Carlsson and Carlsson instead decide, simplex by
simplex, whether the cells intersect — a small quadratic program — and use Lagrangian duality so that the
algorithm *rules simplices out* by exhibiting dual certificates rather than ruling them in. Simplices are
generated lazily from the faces already accepted, so the Delaunay triangulation never appears.

## What this repository adds

All of the following are engineering and verification contributions on top of the method; none changes the
mathematics of the original algorithm.

- **GPU batching.** Candidate simplices of one dimension are decided in large batches (batched Gram matrices,
  batched active-set iterations) on CUDA, MPS or CPU, with memory-budgeted chunking and automatic retry at a smaller
  budget on out-of-memory.
- **A float32 screen with exact confirmation.** A fast float32 pass proposes verdicts; every verdict that is kept
  is confirmed in float64 against its certificate, and the undecided or borderline ones go to **exact rational
  arithmetic** (`exact_decide`, on the dyadic representation of the float64 input).
- **Incremental delta across filtrations and sequences.** `alpha_complex_delta` and `delta_chain` take the complex
  of the previous point cloud (or radius) and return only which simplices leave and which enter, testing exactly
  the from-scratch builder's candidate set.
- **Top-down face inheritance.** In high dimensions, faces of an accepted simplex are accepted without a QP, so
  exact witnesses are needed only for maximal simplices (a look-ahead pass; formalized as `topDown_sound`).
- **A link mode** that restricts every QP to the link of the simplex's vertex and the common `2r`-ball.
- **A formally verified reference in Lean 4**: an executable engine (compiled to C) whose output is the alpha
  complex of the integer configuration, with theorems about the *compiled definitions*.

A timing comparison with the original MAPLE implementation, on identical inputs and one machine, is in
[`benchmark/`](benchmark/README.md); the speedups there are modest (see below) and reflect implementation and hardware
use, not a better algorithm.

## Correctness

Every verdict of the engine is backed by a certificate that can be checked independently of how it was found:

- **Acceptance** (`σ` is in the alpha complex) is certified by a feasible point of the primal problem satisfying
  the KKT conditions: an explicit witness inside all the radius-restricted cells of `σ`'s vertices
  (`kkt_report`, `primal_is_feasible`; Lean `checkAccept_sound`, `checkAcceptW_sound`).
- **Rejection** (`σ` is not in the complex) is certified by **weak duality**: nonnegative multipliers whose dual
  value exceeds the bound, so no feasible point exists (Lean `checkReject_sound`, `checkRejectF_sound`).
- **Exact arithmetic.** Every float64 is a dyadic rational, so the input is converted *exactly* to integers
  (`dualalpha.verified.binding.dyadic_config`); the alpha complex is invariant under the similarity used
  (`alphaMem_smul`), and the certificates are checked in integer / rational arithmetic. The Lean engine uses
  proved-exact `Int64` filters before falling back to big integers.
- **Untrusted hints.** Float solvers only *propose*; whatever they propose is checked, so any (even wrong) hint
  yields a correct verdict or none.

### Lean theorems

Statement of the specification: `DualAlpha.Spec.alphaMem` (membership), `DualAlpha.Spec.level` / `cand` / `record`
(the levels, the candidates and the delta record). Theorems (full table and discussion in [`lean/DualAlpha/README.md`](lean/DualAlpha/README.md)):

| theorem | meaning |
|---|---|
| `build_exact` | level `k` of the engine's output is exactly `{σ : \|σ\| = k+1, alphaMem σ}` |
| `build_sorted` | every level is strictly lexicographic with increasing rows |
| `deltaStep_spec`, `record_spec` | the compiled delta record (deleted / kept / inserted, four counts) equals `DualAlpha.Spec.record` |
| `chainPar_eq` | building a window of steps concurrently and recording in order is the sequential chain |
| `topDown_sound` (`pseudo_ok_from`) | the top-down inheritance pass is exact, whatever float filter chooses its levels |
| `decideAccH_sound`, `decideFastH_sound` | every verdict of the decider is alpha membership, for any untrusted hint |
| `checkAcceptW_sound`, `checkRejectF_sound`, `checkReject_sound` | the acceptance / rejection certificate checks are sound |
| `qp_lift` | restricting the QP to the link and the common `2r`-ball is exact |
| `nearF_eq`, `slackGe0_iff`, `bitBound_spec` | the `Int64` filters decide exactly and cannot overflow |
| `alphaMem_smul` | the integer configuration has the same complex as the float64 input |

### PROVED / TESTED / ASSUMED

| claim | status |
|---|---|
| the engine's level `k` is the alpha complex of the parsed (integer) configuration | **PROVED** (`build_exact`) |
| the engine's delta record is the specification's | **PROVED** (`deltaStep_spec`) |
| the `Int64` filters and the certificate shortcuts are exact | **PROVED** (`nearF_eq`, `slackGe0_iff`, `checkRejectF_sound`, `checkAcceptW_sound`) |
| the top-down pass and the link / `2r`-ball restrictions are exact | **PROVED** (`topDown_sound`, `qp_lift`) |
| `prev` handed in by Python is well formed | **CHECKED at runtime**, proved sufficient (`wellFormed_sound`) |
| float64 → dyadic integer conversion is exact | **TESTED** bit for bit (`test_dyadic_config_is_exact`) |
| the Python float path equals the Lean engine | **TESTED** (random clouds in several dimensions, exact ties, golden outputs byte for byte) |
| the decider never stays undecided (completeness) | **TESTED, not proved**: an undecided simplex fails loudly, never silently |
| Lean kernel, compiler and runtime, GMP, the C compiler, the I/O shell `Main.lean` | **ASSUMED** (trusted base) |
| float hints (`Hint`, `FloatHint`, `Solver`), the float look-ahead filter, ball contexts | **UNTRUSTED** (always checked, or only choose what is checked) |

The **trusted base** is therefore: the Lean kernel and its axioms (`propext`, `Classical.choice`, `Quot.sound`),
the Lean compiler/runtime and C toolchain, and the small I/O shell that parses input and prints output. The
PyTorch path is not itself verified; it is *tested* against the Lean engine.

## Install

Python >= 3.11. The versions of the research repository this was extracted from are in `requirements.txt`
(numpy 2.5.4, scipy 1.18.1, torch 2.14.1); the package declares looser lower bounds
(`numpy>=2.0, scipy>=1.14, torch>=2.4`). The test suite was run here with numpy 2.4.6, scipy 1.17.1 and
torch 2.11.0 (CPU).

```bash
pip install -e ".[test]"
```

Optional, for the verified reference: the Lean toolchain (elan, `lean/lean-toolchain`) and `cd lean && lake build verified_alpha`
(see [Lean](#lean)). The Python path needs no Lean.

## Quickstart

```python
import numpy as np
from dualalpha import alpha_complex

P = np.random.default_rng(0).normal(size=(200, 3)); P /= np.linalg.norm(P, axis=1, keepdims=True)  # a sphere
A = alpha_complex(P, radius=0.3, max_dim=2)          # {k: (n_k, k+1) int64 rows in lexicographic order}
print({k: len(v) for k, v in A.items()})              # {0: 200, 1: 588, 2: 387} (CPU)
```

`radius` is a **radius** (balls `B(x, r)`); edges are pairs at distance `<= 2r`. The device is chosen
automatically (CUDA, else MPS, else CPU); pass `device="cpu"` to force it.

## API

| function | purpose |
|---|---|
| `dualalpha.alpha_complex(points, radius, max_dim, engine_=None, device=None)` | the complex as `{k: rows}`; `engine_` is `"python"` (default) or `"lean"` (the verified reference; env `DUALALPHA_ENGINE`) |
| `dualalpha.alpha.alpha_complex_dual(points, radius, max_dim=None, power=None, device=None, return_detail=False, weights=True, ...)` | the full builder: weighted balls (`power`), returns a `SimplicialComplex` or an `AlphaResult` with per-simplex filtration weights, KKT witnesses and statistics |
| `dualalpha.alpha.alpha_complex_delta(points, radius, previous, max_dim, neighbours="alpha", ...)` | the complex as a delta from `previous`: arrays plus `deleted` / `kept` / `inserted` rows and test counts |
| `dualalpha.delta_step(prev, Y, r, max_dim)`, `dualalpha.delta_chain(A0, [(Y_1, r_1), ...], max_dim, workers=None)` | a step / a chain `A_0 → A_1 → …` of the alpha complex along a sequence of point clouds (`workers > 1` builds steps concurrently) |
| `dualalpha.alpha_chain(A0, clouds, max_dim, engine_=None)` | the same chain with either engine |
| `dualalpha.alpha.exact_decide(points, power, x, neighbours, J, radius)` | exact rational decision for one simplex, with certificate |
| `dualalpha.alpha.kkt_report`, `primal_is_feasible` | independent checks of an acceptance certificate |
| `dualalpha.verified.verified_alpha`, `verified_delta`, `dyadic_config` | direct binding to the Lean executable and the exact dyadic conversion |
| `dualalpha.simplicial.SimplicialComplex` | closure-checked complex, boundary matrices, links, skeleta, Rips complexes |

Environment knobs: `DUALALPHA_MEM_BUDGET_GIB`, `DUALALPHA_GPU_SHARE`, `DUALALPHA_TOPDOWN`, `DUALALPHA_PRUNE`,
`DUALALPHA_ENGINE`, `DUALALPHA_BIN` (path to `verified_alpha`), `DUALALPHA_WORKERS` (concurrent builds in `delta_chain`).
Memory is budgeted per device (`mem_budget=`); on a CUDA out-of-memory error the build is retried with half the budget.

## Lean

`lean/` contains the specification (`DualAlpha.Spec`, Mathlib) and the engine with its proofs (`DualAlpha`: `Exec/` uses
Lean core only; `Proofs/` uses Mathlib and `DualAlpha.Spec`). Pinned: Lean `v4.36.0`, Mathlib rev
`65df78ff81d1b61418f75fb685859409b5a85754` (`lean/lakefile.toml`, `lean/lake-manifest.json`).

```bash
curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
cd lean
lake build verified_alpha          # the executable only (Lean core; ~1-2 min)  ->  lean/.lake/build/bin/verified_alpha
lake exe cache get && lake build   # specification + proofs (Mathlib's compiled cache is ~5 GB)
```

Axiom audit: `lean/DualAlpha/Proofs/Axioms.lean` contains `#print axioms` for every theorem above; building it
prints them (`cd lean && lake build DualAlpha.Proofs.Axioms`). 

Verified in this repository (10 Dec 2026, Lean v4.36.0, Mathlib `65df78f`): `lake build DualAlpha verified_alpha`
completes successfully (18347 jobs, no `sorry`), and the audit prints, for every theorem listed in
`Proofs/Axioms.lean`, the axioms `[propext, Classical.choice, Quot.sound]` (`filterB_eq` uses only `propext`).

The Python binding finds the executable via `DUALALPHA_BIN`, `lean/.lake/build/bin/verified_alpha`, or `PATH`;
with it built, `alpha_complex(..., engine_="lean")` and the engine tests run.

## Tests

```bash
pytest -q           # 81 passed, 3 skipped (no CUDA / MPS device) in ~70 s, 2 CPU cores, Lean binary built
```

The suite covers: alpha complex vs an independent Delaunay-Cech construction (same Betti numbers, subcomplex),
KKT/primal checks, exact ties (cocircular, grids, cospherical), weighted balls, GPU/CPU agreement (skipped without
a device), memory-budgeted batching and OOM retry, delta == from scratch along chains of stretches, compressions,
gluings and tearings in R^2, R^3 and R^60, the top-down pass, the exact dyadic conversion, and (when the Lean
executable is built) byte-for-byte golden outputs, the persistent `--serve` mode, and Lean == Python on random clouds
and chains. Tests that need CUDA/MPS or the Lean binary skip when those are absent.

## Benchmarks

`benchmarks/bench.py` generates spheres, a torus, a Veronese projective plane and a high-ambient sphere in code
(no external data), times Python CPU / GPU (if available) / Lean on `A_0` plus a 3-step chain, and asserts that
all paths return identical complexes and delta records.

```bash
python benchmarks/bench.py --quick       # smoke test
python benchmarks/bench.py               # larger clouds
```

Result of one run of `python benchmarks/bench.py` (10 Dec 2026; 2 vCPU x86_64 Linux VM, torch 2.11.0 CPU, no GPU;
`A_0` plus a 3-step chain, radius 1.8 x median nearest-neighbour distance, `max_dim = 3`, N = 400; one
measurement each, so treat differences of tens of percent as noise; `python-cpu` includes first-call warm-up).
Output identical across both paths in every row (simplices and delta records):

| cloud | N | simplices in A_0 (dim <= 3) | Python CPU | Lean |
|---|---|---|---|---|
| S^2 in R^3 | 400 | 1995 | 0.44 s | 0.19 s |
| torus in R^3 | 400 | 2157 | 0.39 s | 0.18 s |
| RP^2 (Veronese) in R^6 | 400 | 1988 | 0.33 s | 0.22 s |
| S^3 in R^4 | 400 | 9714 | 1.06 s | 0.80 s |
| S^2 in R^24 | 400 | 1846 | 0.25 s | 0.48 s |

These clouds are small; on them the Lean executable is as fast as or faster than the Python path on CPU. No GPU
was available for this run, so the CUDA/MPS column is empty.

Earlier measurements from development (Apple M1 CPU/MPS, a partial Colab L4 run, the Lean engine) are
tabulated, with their hardware and caveats, in [`docs/benchmarks_context.md`](docs/benchmarks_context.md). On the M1, the
integrated GPU did not help; CUDA on large inputs was **not measured**.

### Comparison with the original MAPLE implementation

[`benchmark/`](benchmark/README.md) runs the authors' unmodified Maple code (`getalpha`) and this repository on the
same clouds, radius and maximum dimension (Apple M1, 8 GB; 45 cases, N up to 800, ambient dimension 2 to 16; warm-up excluded,
best of up to 3, construction only). Result: ours was faster in every case, by a median of 3.1x (Python CPU), 2.8x (Python MPS)
and 5.0x (Lean engine), range 1.0x to 11.9x, shrinking to about 2x in the largest, highest-dimensional case (`R^16`, 1.7M tetrahedra, 125 s vs about 58 s).
Caveats: their code is an interpreted reference implementation and single-threaded while ours uses several cores, so this
measures implementation and hardware use, not the algorithm; the GPU did not help. Simplex sets were identical on 41 of 45
cases; on the other 4, Maple's output lacks 1 to 8 borderline simplices that all three of our paths return (see the benchmark README).

## Limitations

- **Decider completeness is not proved.** Soundness of every verdict is proved; that the decider *always finds* a
  certificate is only tested. If it ever fails, the run stops with `VerifiedUndecided`/`AlphaUndecided`; it never
  returns a wrong complex silently.
- **The PyTorch path is not verified.** Its float32 screen and float64 solves are guarded by certificates and
  exact fallbacks, and tested against the Lean engine, but the Python/Torch code itself is not part of the
  proofs. Float-path scale limits are checked (`ReferenceScaleError`).
- **Memory.** Candidate simplices grow quickly with dimension and radius; the builder is chunked to a memory
  budget and can still run out of memory on very dense complexes (a build runs to the end or fails, never returns
  a partial complex when `max_simplices=None`).
- **Ties.** At exact ties `|p - q| = 2r` the edge *test counts* of the two engines can differ by convention; the
  complexes and the inserted/deleted rows agree.
- **Scope.** Weighted (power) balls are supported by the Python path; the Lean engine handles the unweighted
  complex. Only simplices up to `max_dim` are returned (the look-ahead may inspect higher ones internally).
- **The MAPLE comparison is limited** to one machine, N <= 800 and `max_dim <= 3`; the paper's largest examples were not reproduced (see `benchmark/README.md`).

## Citation

Please cite the method:

```bibtex
@article{carlsson2023alpha,
  title   = {Computing the alpha complex using dual active set quadratic programming},
  author  = {Carlsson, Erik and Carlsson, John},
  journal = {arXiv preprint arXiv:2310.00536},
  year    = {2023},
  eprint  = {2310.00536},
  archivePrefix = {arXiv},
  primaryClass  = {math.AT}
}
```

and, if this implementation was useful, this repository (see `CITATION.cff`; Gabriel Ribeiro, UFMG; ORCID: TODO;
repository: https://github.com/gabe-rbo/dual-alpha-complexes).

## License

**TODO — to be chosen by the author.** Before choosing, check compatibility with the licensing of the original
authors' reference code (MAPLE worksheets on E. Carlsson's webpage); our copy of that code carries no explicit
license file, and this repository does not include it. Until a license is added, all rights are reserved by default.

## Origin

Extracted from the *TabularTopology* research repository (topology of neural-network representations, Gabriel Ribeiro,
UFMG), where it was written; model-specific code was removed and the names were made generic.
