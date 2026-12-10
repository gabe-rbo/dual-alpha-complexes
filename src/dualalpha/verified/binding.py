"""Subprocess binding to the Lean-compiled `verified_alpha` executable.

The executable reads an ASCII file of integers and writes a little-endian int64 file (formats in
`lean/DualAlpha/Main.lean`). Exact conversion of the input:

* every finite float64 is m * 2**e with |m| < 2**53; with E the smallest exponent over all
  nonzero coordinates, every coordinate is an integer c = p / 2**E (`dyadic_config`);
* the radius likewise: r = rm * 2**re, so (r / 2**E)**2 = r2n / r2d with r2d a power of 4.

The alpha complex is invariant under the similarity p -> p / 2**E, r -> r / 2**E (proved in Lean:
`DualAlpha.alphaMem_smul`), so the result is the complex of the float64 input, with r**2 the exact
square of the float r (the same convention as `dualalpha.alpha.exact_decide`).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

MAGIC = 0x41504C4156524556
_REPO = Path(__file__).resolve().parents[3]   # repository root (source checkout)


class VerifiedUndecided(RuntimeError):
    """The exact decider found no checkable certificate for some simplex (never observed)."""


def binary_path() -> Optional[Path]:
    """`DUALALPHA_BIN`, else `lean/.lake/build/bin/verified_alpha`, else on PATH."""
    env = os.environ.get("DUALALPHA_BIN")
    cands = [Path(env)] if env else []
    cands.append(_REPO / "lean" / ".lake" / "build" / "bin" / "verified_alpha")
    w = shutil.which("verified_alpha")
    if w:
        cands.append(Path(w))
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def available() -> bool:
    return binary_path() is not None


def _frexp_int(a: np.ndarray):
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("exact arithmetic needs finite input")
    mant, ex = np.frexp(a)
    M = (mant * 2.0 ** 53).astype(np.int64)          # exact: |mant| < 1, 53 bits
    e = ex.astype(np.int64) - 53
    return M, e


def dyadic_config(points: np.ndarray, radius: float):
    """(ints (N, m) object array of Python ints, r2n, r2d, E) with points == ints * 2**E and
    radius**2 == (r2n / r2d) * 4**E, exactly."""
    P = np.asarray(points, dtype=np.float64)
    if P.ndim != 2:
        raise ValueError("points must be (N, m)")
    r = float(radius)
    if not np.isfinite(r) or r < 0:
        raise ValueError("radius must be finite and >= 0")
    M, e = _frexp_int(P)
    rm, re = _frexp_int(np.array([r]))
    rm, re = int(rm[0]), int(re[0])
    nz = M != 0
    E = int(e[nz].min()) if nz.any() else 0
    flat = [int(v) << int(s - E) if v else 0 for v, s in zip(M.ravel().tolist(), e.ravel().tolist())]
    ints = np.empty(len(flat), dtype=object)
    ints[:] = flat
    ints = ints.reshape(P.shape)
    if rm == 0:
        r2n, r2d = 0, 1
    elif re >= E:
        r2n, r2d = (rm * rm) << (2 * (re - E)), 1
    else:
        r2n, r2d = rm * rm, 1 << (2 * (E - re))
    return ints, r2n, r2d, E


def _rows(a, k: int) -> np.ndarray:
    return np.asarray(a if a is not None else np.zeros((0, k + 1)), dtype=np.int64).reshape(-1, k + 1)


def _lex_unique(a: np.ndarray) -> np.ndarray:
    a = np.sort(a, axis=1)
    return np.unique(a, axis=0) if len(a) else a


def _run(points, radius, max_dim: int, prev: Optional[Dict[int, np.ndarray]]):
    exe = binary_path()
    if exe is None:
        raise FileNotFoundError("verified_alpha is not built: cd lean && lake build verified_alpha "
                                "(or set DUALALPHA_BIN)")
    ints, r2n, r2d, _ = dyadic_config(points, radius)
    N, m = ints.shape
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="verified_alpha_") as td:
        fin, fout = Path(td) / "in.txt", Path(td) / "out.bin"
        with open(fin, "w") as f:
            f.write(f"{N} {m} {int(max_dim)}\n{r2n} {r2d}\n")
            f.write(" ".join(str(v) for v in ints.ravel().tolist()))
            f.write("\n")
            for k in range(max_dim + 1):
                a = _lex_unique(_rows((prev or {}).get(k), k))
                f.write(f"{len(a)}\n")
                if len(a):
                    np.savetxt(f, a, fmt="%d")
        t1 = time.perf_counter()
        cp = subprocess.run([str(exe), str(fin), str(fout)], capture_output=True, text=True)
        t2 = time.perf_counter()
        buf = np.fromfile(fout, dtype="<i8") if fout.exists() else np.zeros(0, np.int64)
    if len(buf) < 3 or int(buf[0]) != MAGIC:
        raise RuntimeError(f"verified_alpha failed (exit {cp.returncode}): {cp.stderr.strip()}")
    status = int(buf[1])
    if status == 1:
        raise VerifiedUndecided(cp.stderr.strip())
    if status != 0:
        raise ValueError(f"verified_alpha refused the input: {cp.stderr.strip()}")
    pos = 3
    out = dict(arrays={}, deleted={}, kept={}, inserted={}, deleted_without_qp={}, deleted_by_qp={},
               kept_tests={}, insert_tests={}, n_candidates={})

    def take_rows(k):
        nonlocal pos
        n = int(buf[pos]); pos += 1
        a = buf[pos:pos + n * (k + 1)].reshape(n, k + 1).copy(); pos += n * (k + 1)
        return a

    for k in range(max_dim + 1):
        out["n_candidates"][k] = int(buf[pos]); pos += 1
        out["arrays"][k] = take_rows(k)
        out["deleted"][k] = take_rows(k)
        out["kept"][k] = take_rows(k)
        out["inserted"][k] = take_rows(k)
        for key in ("deleted_without_qp", "deleted_by_qp", "kept_tests", "insert_tests"):
            out[key][k] = int(buf[pos]); pos += 1
    # Vertices are never QP-tested. The Lean record follows `DualAlpha.Spec.record` with the specification's
    # vertex candidates (all N singletons), so it counts them as "tests"; report 0 like
    # `alpha_complex_delta` does (its kept_tests[0] = insert_tests[0] = 0).
    out["vertex_candidates_in_prev"] = out["kept_tests"][0]
    out["kept_tests"][0] = out["insert_tests"][0] = 0
    out["seconds"] = time.perf_counter() - t0
    out["seconds_exe"] = t2 - t1
    return out


def verified_alpha(points: np.ndarray, radius: float, max_dim: int) -> dict:
    """Alpha(points, radius) up to `max_dim`, exactly: dict(arrays={k: (n_k, k+1) int64 rows in
    lexicographic order}, n_candidates, seconds, seconds_exe)."""
    o = _run(points, radius, max_dim, None)
    return dict(arrays=o["arrays"], n_candidates=o["n_candidates"], seconds=o["seconds"],
                seconds_exe=o["seconds_exe"])


def verified_delta(prev: Dict[int, np.ndarray], points: np.ndarray, radius: float, max_dim: int) -> dict:
    """One delta step A_{l-1} -> A_l = Alpha(points, radius) (up to `max_dim`), exactly, with the
    record of `dualalpha.alpha.alpha_complex_delta`: arrays, deleted / kept / inserted
    rows, deleted_without_qp / deleted_by_qp / kept_tests / insert_tests counts, n_candidates.
    No simplex budget. `prev` rows are normalised (sorted, unique) before the call."""
    return _run(points, radius, max_dim, prev)
