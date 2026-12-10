"""The alpha complex carried across a sequence of point clouds, by DELTAS.

One radius per state; between consecutive states only the simplices that leave and enter are reported
(`delta_step`, `delta_chain`; the record of `alpha.alpha_complex_delta`). The formal specification is
`lean/Carried` (`Carried.record`), and the Lean engine proves `Synthetic.deltaStep_spec` and
`Synthetic.chainPar_eq` (see the README). Complexes are dicts {k: (n_k, k+1) int64 rows, lexicographic}.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import alpha as AL

# ----------------------------------------------------------------------------- the delta chain

def empty_complex(max_dim: int) -> Dict[int, np.ndarray]:
    return {k: np.zeros((0, k + 1), dtype=np.int64) for k in range(max_dim + 1)}


def _arrays_of(res_arrays: dict, max_dim: int) -> Dict[int, np.ndarray]:
    out = empty_complex(max_dim)
    for k, v in res_arrays.items():
        if k <= max_dim:
            out[k] = np.asarray(v[0] if isinstance(v, tuple) else v, dtype=np.int64).reshape(-1, k + 1)
    return out


def delta_step(prev: Dict[int, np.ndarray], Y: np.ndarray, r: float, max_dim: int, *, device=None,
               neighbours: str = "alpha", mem_budget: Optional[int] = None) -> dict:
    """A_l = Alpha(Y, r) (dimensions <= max_dim) as a delta from `prev` (`alpha_complex_delta`, the float
    QP with its KKT / LP certificates). No simplex-count cap (9 Dec 2026: Gabriel's decision): the build
    runs to the end or fails (an out-of-memory error propagates; `alpha.LAST_PROGRESS` says the dimension
    and the simplex count reached), never a partial complex.

    Membership only (`weights=False`: the record needs no weights), so the dimensions >= 3 take the
    top-down pass of `complexes.alpha._top_down_known` (Lean `topDown_sound`: faces of accepted simplices
    need no QP). This is the PRODUCTION PATH (DUALALPHA_ENGINE=python, the default). The verified reference is the Lean engine
    (`dualalpha.verified.engine`, proved: `Synthetic.deltaStep_spec`); the two are compared in the tests.
    Returns dict(A, d (the delta's record), seconds_delta)."""
    t0 = time.perf_counter()
    d = AL.alpha_complex_delta(np.asarray(Y, dtype=np.float64), float(r), prev, max_dim,
                               neighbours=neighbours, device=device, max_simplices=None,
                               mem_budget=mem_budget, weights=False)
    return dict(A=_arrays_of(d["arrays"], max_dim), d=d, seconds_delta=time.perf_counter() - t0)


def delta_chain(A0: Dict[int, np.ndarray], states: Sequence, max_dim: int, *, device=None,
                neighbours: str = "alpha", mem_budget: Optional[int] = None,
                workers: Optional[int] = None) -> List[dict]:
    """`delta_step` along a chain A_0 -> A_1 -> ... (states = [(Y_l, r_l)]): one dict(A, d, seconds_delta) per
    state, the same as calling `delta_step` state after state.

    `workers` (default: env DUALALPHA_WORKERS, else 1) > 1 builds up to that many states at once in threads
    (torch and NumPy release the GIL in their kernels; one process, so one CUDA context), then records each
    against its predecessor IN ORDER. Exact because the new complex does not depend on the previous one —
    only the record does (Lean `deltaStep_eq`: `deltaStep C d prev = deltaStepOf C d (build C d) prev`;
    `chainPar_eq`: building a window of states concurrently and recording in order is the sequential
    chain). `seconds_delta` of a state is then its own build's wall time plus its record (builds overlap)."""
    import os
    w = int(os.environ.get("DUALALPHA_WORKERS", "1")) if workers is None else int(workers)
    if w <= 1 or len(states) < 2:
        out, prev = [], A0
        for Y, r in states:
            st = delta_step(prev, Y, r, max_dim, device=device, neighbours=neighbours, mem_budget=mem_budget)
            out.append(st)
            prev = st["A"]
        return out
    import itertools
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    def build(Y, r):
        t0 = time.perf_counter()
        b = AL._delta_build(np.asarray(Y, dtype=np.float64), float(r), max_dim, neighbours=neighbours,
                            device=device, max_simplices=None, mem_budget=mem_budget, weights=False)
        b["seconds"] = time.perf_counter() - t0
        return b

    jobs = iter(states)
    out, prev = [], A0
    with ThreadPoolExecutor(max_workers=w) as ex:
        pending = deque(ex.submit(build, *st) for st in itertools.islice(jobs, w))   # a window of w states
        while pending:
            b = pending.popleft().result()                       # in state order
            nxt = next(jobs, None)
            if nxt is not None:
                pending.append(ex.submit(build, *nxt))
            t0 = time.perf_counter()
            d = AL._delta_record(prev, b["arrays"], b["cand"], max_dim)
            b["T"]["total"] = b["seconds"]
            b["stats"]["timings"] = {key: round(v, 6) for key, v in b["T"].items()}
            d.update(arrays=b["arrays"], stats=b["stats"], seconds=b["seconds"])
            A = _arrays_of(d["arrays"], max_dim)
            out.append(dict(A=A, d=d, seconds_delta=b["seconds"] + time.perf_counter() - t0))
            prev = A
    return out


class VerifiedMismatch(RuntimeError):
    """The float A_l (or its delta record) differs from the Lean engine's: the engine's (exact, proved) result
    is the authority. Used by the tests that compare the Python reference with the engine."""


_RECORD_ROWS = ("deleted", "kept", "inserted")
_RECORD_COUNTS = ("deleted_without_qp", "deleted_by_qp", "kept_tests", "insert_tests")


def compare_verified(step: dict, v: dict, max_dim: int, where: str = "") -> None:
    """Raise `VerifiedMismatch` unless the float step (`delta_step`'s A and record d) equals the verified
    one (`dualalpha.verified.verified_delta`) in every dimension: the simplices (arrays), the deleted /
    kept / inserted rows and the four counts. The message names the first differing simplices with both
    verdicts (the verified one is exact and proved: it is the authority)."""
    A, d = step["A"], step["d"]
    bad = []
    for k in range(max_dim + 1):
        fa = np.asarray(A[k], np.int64).reshape(-1, k + 1)
        va = np.asarray(v["arrays"].get(k, np.zeros((0, k + 1))), np.int64).reshape(-1, k + 1)
        if not np.array_equal(fa, va):
            only_f = fa[~AL.isin_rows(fa, va)] if len(fa) else fa
            only_v = va[~AL.isin_rows(va, fa)] if len(va) else va
            for row in only_f[:5]:
                bad.append(f"simplex {row.tolist()} (dim {k}): float verdict MEMBER, verified verdict NOT a member")
            for row in only_v[:5]:
                bad.append(f"simplex {row.tolist()} (dim {k}): float verdict NOT a member, verified verdict MEMBER")
            if not len(only_f) and not len(only_v):
                bad.append(f"dimension {k}: the same simplices in another order or multiplicity")
            else:
                bad.append(f"dimension {k}: {len(only_f)} simplex(es) only in the float A_l, {len(only_v)} only "
                           f"in the verified one")
        for key in _RECORD_ROWS:
            fr = np.asarray(d[key].get(k, np.zeros((0, k + 1))), np.int64).reshape(-1, k + 1)
            vr = np.asarray(v[key].get(k, np.zeros((0, k + 1))), np.int64).reshape(-1, k + 1)
            if not np.array_equal(fr, vr):
                bad.append(f"record {key}[{k}]: {len(fr)} rows (float) vs {len(vr)} (verified)")
        for key in _RECORD_COUNTS:
            if int(d[key].get(k, 0)) != int(v[key].get(k, 0)):
                bad.append(f"record {key}[{k}]: {int(d[key].get(k, 0))} (float) vs {int(v[key].get(k, 0))} "
                           f"(verified)")
    if bad:
        raise VerifiedMismatch(f"{where}: the float alpha complex differs from the VERIFIED one (the verified "
                               f"result is the authority; the item stops): " + "; ".join(bad[:12]))

