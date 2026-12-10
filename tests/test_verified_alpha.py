"""
The verified alpha module (`dualalpha.verified`, Lean 4 code in `lean/Synthetic/`, proved correct
and compiled to C): the binding, the exact input conversion, and agreement with the float pipeline.

* `dyadic_config` is exact: every coordinate and r^2 are recovered bit for bit.
* Exact ties: four cocircular points at radius exactly 5 (the full 3-simplex, the witness is the
  centre at distance exactly r) and at the next float below 5 (the 4-cycle). These are decided by
  the exact certificates, with no tolerance.
* `verified_alpha` equals `alpha_complex_dual` on random clouds (R^2, R^3, R^5) and the arrays
  are lexicographic with unique rows.
* `verified_delta` equals `alpha_complex_delta` along a chain of maps, record included (deleted /
  kept / inserted rows and the four counts).
* A malformed `prev` is refused.

Every test skips when the executable is not built (`cd lean && lake build verified_alpha`, or
`DUALALPHA_BIN`).
"""
from __future__ import annotations

import numpy as np

from _util import skip
from dualalpha.verified import available, dyadic_config, verified_alpha, verified_delta
from dualalpha.verified import engine as EN


def _need_binary():
    if not available():
        skip("verified_alpha is not built (cd lean && lake build verified_alpha)")


def _arrays(res, d):
    return {k: np.asarray(res.arrays[k][0] if k in res.arrays else np.zeros((0, k + 1)),
                          np.int64).reshape(-1, k + 1) for k in range(d + 1)}


def test_dyadic_config_is_exact():
    from fractions import Fraction
    rng = np.random.default_rng(1)
    P = rng.normal(size=(20, 3)) * np.array([1e-12, 1.0, 3e5])
    P[3, 1] = 0.0
    P[4, 2] = -0.0
    r = 0.3137
    ints, r2n, r2d, E = dyadic_config(P, r)
    for (i, a), v in np.ndenumerate(P):
        assert Fraction(int(ints[i, a])) * Fraction(2) ** E == Fraction(float(v))
    assert Fraction(r2n, r2d) * Fraction(4) ** E == Fraction(r) ** 2


def test_exact_ties_cocircular():
    _need_binary()
    import math
    P = np.array([[5.0, 0.0], [0.0, 5.0], [-5.0, 0.0], [0.0, -5.0]])
    v = verified_alpha(P, 5.0, 3)
    assert [len(v["arrays"][k]) for k in range(4)] == [4, 6, 4, 1]
    v = verified_alpha(P, math.nextafter(5.0, 0.0), 3)
    assert [len(v["arrays"][k]) for k in range(4)] == [4, 4, 0, 0]
    assert v["arrays"][1].tolist() == [[0, 1], [0, 3], [1, 2], [2, 3]]


def test_verified_alpha_equals_builder():
    _need_binary()
    from dualalpha import alpha as AL
    rng = np.random.default_rng(0)
    for N, m, r, d in [(60, 2, 0.35, 2), (80, 3, 0.55, 3), (70, 5, 0.9, 3)]:
        P = rng.normal(size=(N, m))
        ref = _arrays(AL.alpha_complex_dual(P, r, max_dim=d, return_detail=True, witnesses=False,
                                            max_simplices=None), d)
        v = verified_alpha(P, r, d)
        for k in range(d + 1):
            A = v["arrays"][k]
            assert np.array_equal(A, ref[k]), (N, m, k, len(A), len(ref[k]))
            if len(A) > 1:                     # lexicographic, unique: proved, checked here too
                assert all(tuple(a) < tuple(b) for a, b in zip(A[:-1], A[1:]))


def test_verified_delta_equals_python_delta():
    _need_binary()
    from dualalpha import alpha as AL
    rng = np.random.default_rng(3)
    P0 = rng.normal(size=(90, 3))
    d = 3
    prev_v = {k: np.zeros((0, k + 1), np.int64) for k in range(d + 1)}
    prev_p = dict(prev_v)
    for step in range(3):
        W = rng.normal(size=(3, 3)) / np.sqrt(3)
        Y = P0 + 0.2 * step * np.tanh(P0 @ W)
        r = 0.55 + 0.05 * step
        v = verified_delta(prev_v, Y, r, d)
        py = AL.alpha_complex_delta(Y, r, prev_p, d, max_simplices=None)
        A_p = {k: np.asarray(py["arrays"][k][0] if k in py["arrays"] else np.zeros((0, k + 1)),
                             np.int64).reshape(-1, k + 1) for k in range(d + 1)}
        for k in range(d + 1):
            assert np.array_equal(v["arrays"][k], A_p[k])
            for f in ("deleted", "inserted", "kept"):
                a = np.asarray(py[f].get(k, np.zeros((0, k + 1))), np.int64).reshape(-1, k + 1)
                a = AL.lex_sorted_rows(a) if len(a) else a
                assert np.array_equal(v[f][k], a), (step, k, f)
            # counts: the convention of dualalpha.verified.engine (THE RECORD'S COUNTS AT TIES): the edge counts
            # are the exact specification's always, the reference's only off-tie
            if k == 1:
                spec = EN.spec_edge_counts(prev_v.get(1, np.zeros((0, 2))), v["arrays"][1], Y, r)
                for f in ("deleted_without_qp", "deleted_by_qp", "kept_tests", "insert_tests"):
                    assert int(v[f][1]) == spec[f], (step, f, "spec")
                if EN.near_tie(Y, r):
                    continue
            for f in ("deleted_without_qp", "deleted_by_qp", "kept_tests", "insert_tests"):
                assert int(v[f][k]) == int(py[f].get(k, 0)), (step, k, f)
        prev_v, prev_p = v["arrays"], A_p


def test_malformed_prev_is_refused():
    _need_binary()
    P = np.random.default_rng(0).normal(size=(10, 2))
    try:
        verified_delta({1: np.array([[0, 99]])}, P, 0.5, 1)     # vertex id >= N
    except ValueError:
        return
    raise AssertionError("a prev row with a vertex id >= N must be refused")
