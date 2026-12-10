# Benchmark context (measured in the origin repository; NOT reproduced by `benchmarks/bench.py`)

**What was compared.** Only our own paths against each other: the Lean engine (Lean 4 compiled to C, CPU),
this package's Python path on CPU, on Apple MPS and (partly) on CUDA. **We have not benchmarked against the
original MAPLE implementation of Carlsson & Carlsson, and nothing here says anything about it.** That comparison
is future work.

Inputs were point clouds from the TabularTopology project (sampled manifolds pushed through TabPFN v2 layers:
Klein bottle, projective plane, S^3/Q8 quotients, ...) and synthetic smooth maps of them; the timing is
A_0 from scratch plus a chain of K = 3 further states. Original (Portuguese) report: `provenance/gpu_cpu_bench_2026-12-10.pt.md`.

## Apple M1, 8 GB RAM (10 Dec 2026; seconds, total; one measurement after one warm-up; Lean window = 2)

| item (N, ambient dim) | Lean | Python CPU | Python MPS |
|---|---|---|---|
| Klein bottle (500) | 0.17 | 0.31 | 0.34 |
| projective plane, class 1 (669) | 4.83 | 6.86 | 6.92 |
| projective plane, class 0 (1688, R^7) | 627 | 250 | 249 |
| S^3-quotient ("spherical space", 1667, R^10) | 464 | 532 | 698 (machine under load, single run) |

Reading: on the M1 the integrated GPU (MPS) does not accelerate this computation; the Python path beat Lean on the
largest projective-plane chain (about 2.5x) and Lean was ahead on small items and on the S^3-quotient. The
complexes were identical across all paths in every item (same arrays, same inserted/deleted rows). The only
recorded difference is a diagnostic edge *candidate count* at a tie |p-q| = 2r (the two implementations round
the tie differently; the complex is the same).

## Colab L4 (12 vCPU), partial (the run was interrupted when the runtimes were recycled)

| item | Lean | Python CPU | Python CUDA (L4) |
|---|---|---|---|
| projective plane, class 1 | 9.1 s | 15.3 s | 8.5 s |
| Klein bottle | 0.31 s | 0.82 s | 0.95 s |
| S^3/Q8 | 744 s | not measured | not measured |

**The large items on CUDA were not measured**, so no CUDA speed-up on large dual complexes is claimed here.

## Lean engine, 2 shared vCPUs (10 Dec 2026), A_0 from scratch, Lean / Python float (seconds)

projective plane class 0: 3.27 / 4.25; S^3/Q8 class 0: 4.79 / 5.49; S^3 class 1: 0.46 / 0.76; tiny items:
0.026 / 0.018. Three-state chains: projective plane class 1: 9.8 / 12.3; S^3 class 1: 3.4 / 5.8.
(These are from `lean/Synthetic/README.md`, the origin repository's findings, section 11.)

Hardware, load and library versions differ between these tables; do not compare numbers across them.
