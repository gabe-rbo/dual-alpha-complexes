# Benchmark against the original Maple implementation

Question: is this repository's dual alpha complex faster than the **original** implementation by
E. Carlsson and J. Carlsson ([arXiv:2310.00536](https://arxiv.org/abs/2310.00536)), on the same machine, same input,
same radius and same maximum dimension, and does it return the same complex?

## What is compared

| path | what runs |
|---|---|
| `maple` | the authors' code, **unmodified** (`related-work/DualAlpha/`: `DualAlpha`, `ActiveSet`, `FiltPlex`, `LinAlg`, ...), loaded as their worksheets load it (`read("include")` from their main directory), driven by `maple/driver.mpl` through their own entry point `getalpha(A, r, dim)` (the one `pdws1.mw` uses: builds the power diagram / Cech graph, then decides every candidate simplex up to dimension `dim`). Maple 2026.2, command line. |
| `python-cpu` | `dualalpha.verified.engine.alpha_complex(..., engine_="python", device="cpu")` (membership-only mode, the production path) |
| `python-mps` | same, `device="mps"` (Apple M1 GPU) |
| `lean` | same call with `engine_="lean"`: the compiled, formally verified Lean engine (`lake build verified_alpha`) |

Fairness rules:

- **Same input.** Each cloud is written once with `%.17g` (exact float64 round trip) and read by every path.
  The radius is the same number; the cloud is rescaled so that `r = 1` because their code rejects `r` outside
  `[0.1, 10]` (the alpha complex is invariant under the common scaling).
- **Same maximum dimension**, `max_dim = min(3, m)` for ambient dimension `m` (their `getalpha` loops `k = 0..dim`; ours is given the same number).
  Same radius convention: simplices with filtration value `<= r^2` (balls of radius `r` meet when `|p-q| <= 2r`).
- **Timing boundary.** Only the construction is timed: Maple `time[real]()` around `getalpha` (library load,
  `Compiler:-Compile` of their kernels, reading the file and writing the result are outside); ours around
  `alpha_complex` (with `torch.mps.synchronize()` for MPS). One untimed warm-up on a 25-60 point subset of the cloud
  (needed: their first call costs about 1 s of lazy setup), then **best of R repetitions** (R = 3 for all paths; repetitions stop
  once 60 s (Maple) / 120 s (ours) were spent, so the largest cases are best of 1-2). The Lean path
  includes the file hand-off to the persistent `verified_alpha --serve` process, which cannot be separated from the call.
- **One process per path and case**, run one at a time, with a 300 s timeout (never reached) and peak RSS from `/usr/bin/time -l`.
- **Equality check.** Maple's output is converted from 1-based to 0-based, vertex lists sorted; the simplex sets of every path must be equal to Maple's in every dimension.
- **Clouds** (seeded; `run.py`): their Sec. 4.2 setting scaled down (uniform in `[-1,1]^10`, `r = 1.0` as in the paper, up to 3-simplices, N = 100/200/400 instead of 1000, which on this 8 GB machine would be about 1.8M tetrahedra);
  and a sweep over circle, sphere S^2, torus, S^3, and 3-component Gaussian blobs in ambient dimension 2, 3, 5, 8, 16 with N = 50 ... 800
  (blobs `d=8` capped at N = 400 and `d=16` at N = 200 for memory/time). Their other paper examples (Stanford bunny, cyclooctane, image patches) need data not in the repository.
  Radius for the sweep: `r = 1.0 x` the 0.9-quantile of the nearest-neighbour distances (so the complex is non-trivial but does not explode).

## Hardware and thread counts

Apple M1 (4 performance + 4 efficiency cores), 8 GB RAM, macOS, Python 3.12, torch 2.14.1, Maple 2026.2, repo commit `b26ca7f` plus this benchmark.
**Maple's computation runs in one thread** (`mserver` ~100 % CPU; the authors also state they used no parallelism). Ours is not single-threaded:
torch used 4 intra-op threads on CPU, and the Lean engine used about 650 % CPU while running. So the speedups below mix algorithm, language and parallel hardware use.
Maple does not use the GPU; the MPS column is the M1 GPU for the QP part.

## Results (largest N of each family; every case is in [`results/summary.md`](results/summary.md))

| case | N | sizes (dim 0..max) | Maple (s) | Python CPU (s) | Python MPS (s) | Lean (s) | speedup CPU / MPS / Lean | simplex sets |
|---|--:|---|--:|--:|--:|--:|---|---|
| paper 4.2: cube [-1,1]^10, r=1 | 400 | [400, 11372, 42508, 55776] | 9.07 | 1.17 | 1.17 | 1.5 | 7.7x / 7.7x / 6.1x | differ (see below) |
| circle S1 (R^2) | 800 | [800, 727, 0] | 0.092 | 0.0266 | 0.0323 | 0.0183 | 3.5x / 2.8x / 5.0x | identical |
| sphere S2 (R^3) | 800 | [800, 2015, 1112, 0] | 0.245 | 0.127 | 0.0677 | 0.0308 | 1.9x / 3.6x / 8.0x | identical |
| torus (R^3) | 800 | [800, 2091, 1257, 73] | 0.224 | 0.0548 | 0.0573 | 0.0311 | 4.1x / 3.9x / 7.2x | identical |
| S3 (R^4) | 800 | [800, 4432, 5616, 2070] | 0.673 | 0.106 | 0.11 | 0.0771 | 6.3x / 6.1x / 8.7x | identical |
| blobs d=2 | 800 | [800, 1969, 1159] | 0.245 | 0.0722 | 0.0646 | 0.027 | 3.4x / 3.8x / 9.1x | identical |
| blobs d=3 | 800 | [800, 4891, 7543, 3476] | 1.22 | 0.212 | 0.214 | 0.103 | 5.8x / 5.7x / 11.9x | identical |
| blobs d=5 | 800 | [800, 15811, 74418, 140304] | 16.4 | 2.04 | 2.03 | 2.35 | 8.0x / 8.1x / 7.0x | identical |
| blobs d=8 | 400 | [400, 14489, 159232, 781318] | 69.9 | 19.5 | 20.1 | 18.1 | 3.6x / 3.5x / 3.9x | differ (see below) |
| blobs d=16 | 200 | [200, 6652, 133488, 1670748] | 125 | 59.1 | 59.7 | 57.4 | 2.1x / 2.1x / 2.2x | differ (see below) |

Over all 45 cases (Maple seconds / ours seconds): Python CPU median 3.1x (min 1.3x, max 8.0x), Python MPS median 2.8x (min 1.0x, max 8.1x), Lean median 5.0x (min 2.2x, max 11.9x).
Raw data: [`results/results.jsonl`](results/results.jsonl) (one line per case with sizes, seconds, peak RSS, hardware, 2r margin); plot: [`results/speedup.png`](results/speedup.png).

![time vs N](results/speedup.png)

## Do the complexes agree?

On 41 of 45 cases every path returned exactly the same simplices as Maple. On 4 cases **Maple's output is a strict subset of ours**:
it is missing a few simplices that the three of our paths (including the exact-arithmetic Lean engine) all return.

| case | N | missing from Maple |
|---|--:|---|
| paper 4.2 cube, r = 1 | 400 | 1 edge (98, 380) and 1 triangle containing it; the squared distance is 3.99999213 < 4 exactly (checked with rationals), relative gap to `2r` is 2e-6 |
| blobs d=8 | 200 | 1 tetrahedron |
| blobs d=8 | 400 | 1 triangle and 7 tetrahedra |
| blobs d=16 | 200 | 1 tetrahedron |

All differences are borderline cases (small relative margin of the `2r` test or a near-degenerate QP), consistent with the tolerance
parameters of the active set code (their `primtol`/`singtol`), which makes them drop borderline simplices. Our three paths agree with each other
and the Lean engine decides with exact integer arithmetic, but **we only checked the edge case above with exact rationals**; the higher-dimensional
cases are attributed to Maple's tolerance by this agreement, not adjudicated one by one. We do not call this a bug in their code: the tolerance is documented in
their paper ("since active set methods use tolerance variables").

## Caveats (read before quoting a number)

- Their code is a **reference implementation** in interpreted Maple (only a few kernels, `pcell*`/`pcech*`, are compiled with `Compiler:-Compile`), not tuned for speed.
  A speedup against it reflects implementation language, parallel hardware use and engineering, not only the algorithm. Both implementations use the same algorithm (dual active set QP per candidate simplex).
- Speedups are modest (median 3-5x) and shrink with ambient dimension: 2.1-2.2x at `d = 16`, N = 200 (1.67M tetrahedra), where Python CPU, MPS and Lean take 57-60 s against 125 s for Maple.
  At small sizes (milliseconds) fixed overheads dominate and ratios are noisy.
- The M1 GPU (MPS) gave **no consistent advantage** over the CPU path on these sizes (the two are within noise of each other in nearly every case).
- Lean beats Python on small inputs but is slightly slower than Python CPU on some high-dimensional cases (`d = 16`, N = 50/100, and `d = 5` N = 800).
- Single machine, few repetitions, other applications were open on the Mac; treat differences below ~30 % as noise. Peak RSS (max over cases): Maple 609 MB, Python CPU 1304 MB, MPS 1411 MB, Lean 764 MB.
- The paper's own largest runs (N = 1000 in `R^10`, 5000 bunny points, 6040 cyclooctane points) were not reproduced here.
- Their code dates from 2023 and we ran it on Maple 2026.2; the timings in their paper (older Maple, other hardware) are not comparable with ours.

## Reproduce

```bash
cd lean && lake build verified_alpha && cd ..            # Lean engine (first time clones Mathlib sources)
export DA_DIR=/path/to/DualAlpha                          # the authors' main directory (default: ~/Repositórios/TabularTopology/related-work/DualAlpha)
export MAPLE="/Applications/Maple 2026/maple"
python benchmark/run.py --quick                           # smoke test
python benchmark/run.py --suite all                       # full run, appends to benchmark/results/results.jsonl
python benchmark/summarize.py                             # summary.md and speedup.png
```
`run.py` needs numpy and torch (MPS optional); `summarize.py` needs matplotlib. The authors' code is not redistributed here.
