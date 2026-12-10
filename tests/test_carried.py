"""
The alpha complex carried by deltas (`dualalpha.carried`, `dualalpha.alpha.alpha_complex_delta`), against
answers known before the code runs:

  * the delta's independent candidate enumeration (`lazy_cofaces`) is the builder's lazy set, and its
    keyed facet test is the former per-chunk merge row for row; `isin_rows` by sorted mixed-radix keys is
    the lexicographic merge's mask;
  * delta == from scratch, simplex set identical, along chains of maps of point clouds (a stretch, a
    compression, a gluing, a tearing) in the plane, in R^3 and in a high ambient dimension (R^60), with
    the builder's neighbour pruning and with the plain 2r neighbour set;
  * the 2r neighbour set decides membership (exact rational QP);
  * a simplex budget refused by the builder is refused by the delta;
  * concurrent builds of a window of states equal the sequential chain (Lean `chainPar_eq`).
"""
import math

import numpy as np
import pytest
import torch

import _util  # noqa: F401
from dualalpha import alpha as AL
from dualalpha import carried as CA

def scratch(P, r, d):
    res = AL.alpha_complex_dual(np.asarray(P, float), r, max_dim=d, return_detail=True,
                                witnesses=False, device="cpu")
    return CA._arrays_of(res.arrays, d)


def noisy_circle(n, rng, noise=0.01):
    th = np.sort(rng.uniform(0, 2 * np.pi, n))
    return np.c_[np.cos(th), np.sin(th)] + noise * rng.normal(size=(n, 2)), th


def sphere(n, rng, noise=0.0):
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v + noise * rng.normal(size=v.shape)


def maps_plane():
    """stretch, compression, gluing (fold y -> |y|: the upper and lower arcs identified),
    tearing (the sector around angle 0 cut out and moved 3 away)"""
    def stretch(P):
        return P * np.array([2.5, 0.8])

    def compress(P):
        return P * np.array([1.0, 0.06])

    def glue(P):
        return np.c_[P[:, 0], np.abs(P[:, 1]) + 0.002 * P[:, 0]]

    def tear(P):
        ang = np.arctan2(P[:, 1], P[:, 0])
        out = P.copy()
        out[np.abs(ang) < 0.5] += np.array([3.0, 0.0])
        return out
    return [("stretch", stretch), ("compress", compress), ("glue", glue), ("tear", tear)]


def assert_equals_rebuilds(st, Y, r, d, prev=None):
    """the checks the pipeline ran on every verified state until 9 Dec 2026, kept as unit tests of the
    float path: A_l equals the from-scratch builder's complex and the plain-2r rebuild; and, when the
    Lean executable is built, the verified delta (complex AND record)"""
    ref = AL.alpha_complex_dual(np.asarray(Y, float), r, max_dim=d, return_detail=True, witnesses=False, device="cpu")
    ref2 = AL.alpha_complex_delta(np.asarray(Y, float), r, CA.empty_complex(d), d, neighbours="2r", device="cpu")
    for B in (CA._arrays_of(ref.arrays, d), CA._arrays_of(ref2["arrays"], d)):
        assert all(np.array_equal(st["A"][k], B[k]) for k in range(d + 1))
    from dualalpha.verified import available, verified_delta
    if available() and prev is not None:
        CA.compare_verified(st, verified_delta(prev, np.asarray(Y, float), r, d), d, "test")


def run_chain(P0, r0, maps, d, rs, neighbours):
    prev = scratch(P0, r0, d)
    n_del = n_ins = 0
    for (name, f), r in zip(maps, rs):
        Y = f(P0)
        st = CA.delta_step(prev, Y, r, d, device="cpu", neighbours=neighbours)
        assert_equals_rebuilds(st, Y, r, d, prev)
        dd = st["d"]
        # the event lists add up: kept + deleted = previous, kept + inserted = new
        for k in range(d + 1):
            assert len(dd["kept"][k]) + len(dd["deleted"][k]) == len(prev[k]), (name, k)
            assert len(dd["kept"][k]) + len(dd["inserted"][k]) == len(st["A"][k]), (name, k)
            assert dd["deleted_by_face"][k] + dd["deleted_by_qp"][k] == len(dd["deleted"][k]), (name, k)
        n_del += sum(len(v) for v in dd["deleted"].values())
        n_ins += sum(len(v) for v in dd["inserted"].values())
        prev = st["A"]
    assert n_del > 0 and n_ins > 0, "the chain should both delete and insert simplices"
    return prev


def test_lazy_cofaces_is_the_builders_candidate_set():
    rng = np.random.default_rng(1)
    P = rng.normal(size=(150, 3))
    A = scratch(P, 0.6, 3)
    for k in (2, 3):
        mine = AL.lazy_cofaces(A[k - 1], A[1], len(P))
        acc = torch.ones(len(P), dtype=torch.bool)
        ref = torch.cat(list(AL._candidates_batched(torch.as_tensor(A[k - 1]), k, len(P), None, None, acc)) or
                        [torch.zeros((0, k + 1), dtype=torch.long)]).numpy()
        ref = AL.lex_sorted_rows(ref)
        assert np.array_equal(mine, ref), k
        assert AL.isin_rows(A[k], mine).all()          # every accepted simplex was a candidate


def test_isin_rows():
    a = np.array([[0, 1], [2, 3], [0, 1], [5, 6]])
    b = np.array([[2, 3], [0, 1], [2, 3]])
    assert AL.isin_rows(a, b).tolist() == [True, True, True, False]
    assert AL.isin_rows(a, b[:0]).tolist() == [False] * 4


def test_isin_rows_keys_equal_the_merge():
    """the key path of `isin_rows` (sorted mixed-radix int64 keys, binary search) gives the lexicographic
    merge's mask exactly: random rows of widths 0-5, small / large / negative ranges, duplicates on both
    sides, and ranges whose keys would overflow int64 (where the merge itself is used)"""
    rng = np.random.default_rng(11)
    for _ in range(400):
        w = int(rng.integers(0, 6))
        n1, n2 = (int(x) for x in rng.integers(0, 80, 2))
        lo = int(rng.choice([0, -7, -2 ** 40]))
        hi = int(rng.choice([2, 40, 10 ** 6, 2 ** 40]))
        a = rng.integers(lo, hi, (n1, w))
        b = rng.integers(lo, hi, (n2, w))
        if n1 and n2:
            h = min(n1, n2) // 2
            a[:h] = b[rng.integers(0, n2, h)]
        got = AL.isin_rows(a, b)
        if n1 and n2:
            assert np.array_equal(got, AL._isin_rows_merge(a.astype(np.int64), b.astype(np.int64)))
        want = np.array([any(np.array_equal(x, y) for y in b) for x in a], dtype=bool)
        assert np.array_equal(got, want)
    rk = AL._RowKeys(np.array([[0, 2 ** 40], [1, 2 ** 41]]))    # base^2 > 2^62: no keys
    assert not rk.ok


def test_lazy_cofaces_keys_equal_the_merge_per_chunk():
    """`lazy_cofaces` with the faces' keys sorted once is the per-chunk merge version (the implementation
    before 9 Dec 2026, kept here), row for row, also with tiny chunks and with the budget refusal"""
    def lazy_ref(F, E, N, rows_per_chunk=4_000_000, limit=None):
        F = np.asarray(F, dtype=np.int64)
        k = F.shape[1]
        A = np.zeros((N, N), dtype=bool)
        A[E[:, 0], E[:, 1]] = True
        A[E[:, 1], E[:, 0]] = True
        Ap = np.packbits(A, axis=1)
        cols = np.arange(N)
        step = max(1, int(rows_per_chunk) // max(N, 1))
        parts, count = [], 0
        for a0 in range(0, len(F), step):
            Fc = F[a0:a0 + step]
            common = Ap[Fc[:, 0]].copy()
            for t in range(1, k):
                common &= Ap[Fc[:, t]]
            bits = np.unpackbits(common, axis=1, count=N).astype(bool)
            bits &= cols[None, :] > Fc[:, -1][:, None]
            r, w = np.nonzero(bits)
            if not len(r):
                continue
            C = np.concatenate([Fc[r], w[:, None]], axis=1)
            ok = np.ones(len(C), dtype=bool)
            for drop in range(k):
                ok &= AL._isin_rows_merge(np.delete(C, drop, axis=1), F)
            C = C[ok]
            count += len(C)
            if limit is not None and count > limit:
                raise AL.AlphaBudgetExceeded("over")
            parts.append(C)
        if not parts:
            return np.zeros((0, k + 1), dtype=np.int64)
        C = np.concatenate(parts)
        return C[np.lexsort(tuple(C[:, j] for j in range(C.shape[1] - 1, -1, -1)))]

    rng = np.random.default_rng(12)
    for P, r in ((rng.normal(size=(150, 3)), 0.6), (rng.normal(size=(90, 4)), 0.9)):
        A = scratch(P, r, 3)
        for k in (2, 3):
            for chunk in (4_000_000, 700, 1):
                got = AL.lazy_cofaces(A[k - 1], A[1], len(P), rows_per_chunk=chunk)
                want = lazy_ref(A[k - 1], A[1], len(P), rows_per_chunk=chunk)
                assert got.dtype == want.dtype and np.array_equal(got, want), (k, chunk)
            # chunks whose candidates all fail the facet test (an empty part): no candidate at all
            E3 = np.array([[0, 1], [1, 2], [0, 2], [2, 3], [1, 3]])
            assert AL.lazy_cofaces(np.array([[0, 1], [1, 2], [0, 2], [2, 3]]), E3, 4).shape == (1, 3)
            assert AL.lazy_cofaces(np.array([[0, 1], [2, 3]]), E3, 4, rows_per_chunk=1).shape == (0, 3)
            n = len(lazy_ref(A[k - 1], A[1], len(P)))
            if n > 3:
                with pytest.raises(AL.AlphaBudgetExceeded):
                    AL.lazy_cofaces(A[k - 1], A[1], len(P), limit=n - 1)
                assert len(AL.lazy_cofaces(A[k - 1], A[1], len(P), limit=n)) == n


def test_delta_equals_scratch_plane_chain():
    rng = np.random.default_rng(2)
    P0, _ = noisy_circle(160, rng)
    for nb in ("alpha", "2r"):
        run_chain(P0, 0.12, maps_plane(), 3, [0.2, 0.08, 0.1, 0.12], nb)


def test_delta_equals_scratch_sphere_r3():
    rng = np.random.default_rng(3)
    P0 = sphere(220, rng)

    def stretch(P):
        return P * np.array([2.0, 1.0, 0.5])

    def glue(P):                                   # fold the sphere onto its upper half
        return np.c_[P[:, 0], P[:, 1], np.abs(P[:, 2])]

    def tear(P):                                   # a cap cut out and moved away
        out = P.copy()
        out[P[:, 2] > 0.7] += np.array([0.0, 0.0, 2.0])
        return out

    def compress(P):
        return P * np.array([1.0, 1.0, 0.05])
    maps = [("stretch", stretch), ("glue", glue), ("tear", tear), ("compress", compress)]
    for nb in ("alpha", "2r"):
        run_chain(P0, 0.3, maps, 3, [0.45, 0.3, 0.3, 0.28], nb)


def test_delta_equals_scratch_high_ambient():
    """a 2-sphere in R^60 under smooth nonlinear maps (tanh of random linear maps) and a tear"""
    rng = np.random.default_rng(4)
    S = sphere(200, rng)
    E = np.linalg.qr(rng.normal(size=(60, 3)))[0]
    P0 = S @ E.T
    W1 = rng.normal(size=(60, 60)) / math.sqrt(60)
    W2 = rng.normal(size=(60, 60)) / math.sqrt(60)

    def f1(P):
        return np.tanh(2.0 * P @ W1.T)

    def f2(P):
        return np.tanh(3.0 * np.tanh(2.0 * P @ W1.T) @ W2.T)

    def tear(P):
        out = f2(P)
        out[S[:, 0] > 0.6] += 3.0 * E[:, 0]
        return out
    Y1, Y2 = f1(P0), f2(P0)
    unit = lambda Y: float(np.median(np.sort(np.linalg.norm(Y[:, None] - Y[None], axis=2), 1)[:, 1]))  # noqa: E731
    maps = [("tanh", f1), ("tanh2", f2), ("tear", tear)]
    for nb in ("alpha", "2r"):
        run_chain(P0, 0.3, maps, 3, [1.6 * unit(Y1), 1.6 * unit(Y2), 1.6 * unit(Y2)], nb)


def test_two_r_neighbours_decide_membership():
    """The exact rational QP restricted to the points within 2r of x decides every candidate as
    the QP over all points does; without the other points' constraints (sigma's own vertices
    only: the Cech test) it does not, so the constraints that are kept matter."""
    rng = np.random.default_rng(5)
    P = rng.uniform(size=(60, 2))
    r = 0.12
    Dm = np.linalg.norm(P[:, None] - P[None], axis=2)
    n_diff_small = 0
    tested = 0
    for x in range(len(P)):
        allnb = [j for j in range(len(P)) if j != x]
        near2r = [j for j in allnb if Dm[x, j] <= 2 * r]
        for v in near2r:
            if v < x:
                continue
            full = AL.exact_decide(P, None, x, allnb, [allnb.index(v)], r)["accept"]
            red = AL.exact_decide(P, None, x, near2r, [near2r.index(v)], r)["accept"]
            assert full == red, (x, v)
            tested += 1
            own = AL.exact_decide(P, None, x, [v], [0], r)["accept"]
            n_diff_small += int(own != full)
            for w in near2r:                       # triangles
                if w <= v or Dm[v, w] > 2 * r:
                    continue
                J = [allnb.index(v), allnb.index(w)]
                full = AL.exact_decide(P, None, x, allnb, J, r)["accept"]
                red = AL.exact_decide(P, None, x, near2r, [near2r.index(v), near2r.index(w)], r)["accept"]
                assert full == red, (x, v, w)
                tested += 1
    assert tested > 200
    assert n_diff_small > 0, "dropping every other point's constraint should change some verdict"


def test_budget_refusal_is_the_builders():
    """A budget the from-scratch build exceeds is exceeded by the delta too (and one it fits, fits)."""
    rng = np.random.default_rng(9)
    P = rng.normal(size=(60, 3))
    full = scratch(P, 1.5, 3)
    n = sum(len(v) for v in full.values())
    for budget, refuse in ((n - 1, True), (n + 10_000, False)):
        got = []
        for fn in (lambda: AL.alpha_complex_dual(P, 1.5, max_dim=3, max_simplices=budget, device="cpu"),
                   lambda: AL.alpha_complex_delta(P, 1.5, {}, 3, max_simplices=budget, device="cpu")):
            try:
                fn()
                got.append(False)
            except AL.AlphaBudgetExceeded:
                got.append(True)
        assert got == [refuse, refuse], (budget, got)


def test_delta_chain_concurrent_builds_equal_the_sequential_chain():
    """`delta_chain(workers=w)` builds a window of states at once and records them in order (Lean
    `chainPar_eq`, `deltaStep_eq`: the new complex does not read the previous one): the same complexes and
    the same records, every field, as the sequential chain of `delta_step`s, for windows 2 and 3."""
    rng = np.random.default_rng(4)
    P0, _ = noisy_circle(140, rng)
    states = [(f(P0), r) for (_, f), r in zip(maps_plane(), [0.2, 0.08, 0.1, 0.12])]
    A0 = scratch(P0, 0.12, 3)
    seq = CA.delta_chain(A0, states, 3, device="cpu", workers=1)
    for w in (2, 3):
        par = CA.delta_chain(A0, states, 3, device="cpu", workers=w)
        assert len(par) == len(seq)
        for a, b in zip(seq, par):
            for k in range(4):
                assert np.array_equal(a["A"][k], b["A"][k])
                for f in ("deleted", "kept", "inserted"):
                    assert np.array_equal(a["d"][f][k], b["d"][f][k])
                for f in ("deleted_without_qp", "deleted_by_qp", "kept_tests", "insert_tests"):
                    assert a["d"][f][k] == b["d"][f][k]
