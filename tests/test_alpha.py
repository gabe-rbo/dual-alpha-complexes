"""
The alpha complex by the dual active-set QP.

Three independent authorities, none of which is this module's own solver:

  * CGAL's exact alpha complex (gudhi, `precision="exact"`): on points in general
    position the complexes must be IDENTICAL, simplex for simplex, in R^2 ... R^5,
    at EVERY radius between consecutive alpha values — including radii thousands
    of times the diameter, where the simplices entering are nearly flat, and on
    points near a plane in a wider space (the shape of a low-dimensional cloud inside a wide ambient space), where
    every simplex above the plane's dimension is flat;
  * the KKT conditions, necessary and sufficient for a convex QP — every accepted
    simplex must carry a certificate;
  * a linear program (`scipy.optimize.linprog`, which knows nothing about alpha
    complexes) for the infeasibility verdicts the KKT check cannot reach.

Plus the homotopy type on degenerate input (grids, co-circular points), where the
nerve legitimately differs from CGAL's triangulation and only Betti numbers can
be compared.
"""
import itertools

import numpy as np
import torch

from _util import need, raises, skip
from _helpers import S, CX, ball_cover_args, betti_numbers, field_betti
from dualalpha import alpha as AG
from dualalpha.simplicial import SimplicialComplex, rips_complex


def _sphere(p=2, n=150, seed=0):
    V = np.random.default_rng(seed).normal(size=(n, p + 1))
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def _circle(n=60, seed=0):
    t = np.sort(np.random.default_rng(seed).uniform(0, 2 * np.pi, n))
    return np.c_[np.cos(t), np.sin(t)]


def _radii_between(values, k):
    """k radii strictly between consecutive distinct filtration radii — never a
    tie — spread over the WHOLE range, the largest gap included."""
    v = np.unique(np.sqrt(np.maximum(np.asarray(values), 0.0)))
    v = v[v > 0]
    mids = (v[:-1] + v[1:]) / 2
    return mids[np.unique(np.linspace(0, len(mids) - 1, k).astype(int))]


def _same_as_cgal(gd, P, k):
    st = gd.AlphaComplex(points=P, precision="exact").create_simplex_tree()
    filt = [(tuple(sorted(s)), f) for s, f in st.get_filtration()]
    for r in _radii_between([f for _, f in filt], k):
        want = {s for s, f in filt if f <= r * r}
        got = set(AG.alpha_complex_dual(P, float(r), max_simplices=None).simplices())
        assert got == want, (P.shape, r, sorted(got ^ want)[:5])


# ------------------------------------------------------ CGAL, simplex for simplex

def test_identical_to_cgal_exact_alpha_in_dimensions_two_to_five():
    gd = need("gudhi")
    rng = np.random.default_rng(7)
    for m, n in ((2, 30), (3, 20), (4, 14), (5, 11)):
        _same_as_cgal(gd, rng.uniform(size=(n, m)), 12)


def test_identical_to_cgal_on_nearly_flat_input_at_every_scale():
    """Points within 1e-6 of a 2-plane in R^4. Every tetrahedron is flat (height
    ~1e-6 of its size): its Gram matrix has condition ~1e12, a rounding of the
    coordinates by 1e-16 moves its alpha value by ~1e-4, and a float verdict on it
    is worthless. These are the verdicts the exact solver takes over."""
    gd = need("gudhi")
    rng = np.random.default_rng(11)
    Q, _ = np.linalg.qr(rng.normal(size=(4, 2)))
    P = rng.uniform(size=(14, 2)) @ Q.T + 1e-6 * rng.normal(size=(14, 4))
    _same_as_cgal(gd, P, 10)


def test_the_exact_solver_is_cgal():
    """`exact_decide` alone, on every candidate of the Cech graph (non-Delaunay
    ones included), against CGAL's exact filtration values."""
    import itertools
    gd = need("gudhi")
    rng = np.random.default_rng(5)
    for m, n in ((2, 12), (3, 10)):
        P = rng.uniform(size=(n, m))
        st = gd.AlphaComplex(points=P, precision="exact").create_simplex_tree()
        filt = {tuple(sorted(s)): f for s, f in st.get_filtration()}
        for r in _radii_between(list(filt.values()), 3):
            for k in (2, 3):
                for sig in itertools.combinations(range(n), k):
                    x = sig[0]
                    nb = [i for i in range(n) if i != x]
                    e = AG.exact_decide(P, None, x, nb, [nb.index(v) for v in sig[1:]], float(r))
                    assert e["accept"] == (sig in filt and filt[sig] <= r * r), (sig, r, e)


def test_delaunay_cech_identical_to_cgal():
    gd = need("gudhi")
    if not hasattr(gd, "DelaunayCechComplex"):
        return
    rng = np.random.default_rng(11)
    for m, n in ((2, 30), (3, 22)):
        P = rng.uniform(size=(n, m))
        st = gd.DelaunayCechComplex(points=P).create_simplex_tree()
        filt = [(tuple(sorted(s)), f) for s, f in st.get_filtration()]
        for r in _radii_between([f for _, f in filt], 3):
            want = {s for s, f in filt if f <= r * r}
            got = set(CX.delaunay_cech_complex(P, float(r)).simplices())
            assert got == want, (m, r, sorted(got ^ want)[:5])


def test_alpha_is_inside_delaunay_cech_with_the_same_betti_numbers():
    for P, r in [(_circle(60), 0.4), (_sphere(2, 120), 0.5), (np.random.default_rng(2).uniform(size=(60, 3)), 0.2)]:
        A = set(AG.alpha_complex_dual(P, r).simplices())
        D = CX.delaunay_cech_complex(P, r)
        assert A <= set(D.simplices())
        bA = betti_numbers(SimplicialComplex(sorted(A), close=False))
        bD = betti_numbers(D)
        w = max(len(bA), len(bD))
        assert (bA + [0] * w)[:w] == (bD + [0] * w)[:w], (bA, bD)


# ------------------------------------------------------------ known answers

def test_a_sampled_circle_is_its_polygon():
    K = AG.alpha_complex_dual(_circle(60), 0.4)
    assert betti_numbers(K) == [1, 1] and K.size_vector() == [60, 60]


def test_sampled_sphere_and_torus():
    assert betti_numbers(AG.alpha_complex_dual(_sphere(2, 150), 0.55)) == [1, 0, 1]
    rng = np.random.default_rng(0)
    u, v = rng.uniform(0, 2 * np.pi, (2, 400))
    torus = np.c_[(2 + np.cos(v)) * np.cos(u), (2 + np.cos(v)) * np.sin(u), np.sin(v)]
    assert field_betti(AG.alpha_complex_dual(torus, 0.8))[:3] == [1, 2, 1]


def test_co_spherical_points_below_their_circumradius_give_the_sphere():
    """Every point on one sphere is the worst case for Delaunay (every tetrahedron
    degenerate). Below r = 1 the nerve is still the spherical Delaunay triangulation."""
    K = AG.alpha_complex_dual(S.fibonacci_sphere(100), 0.5)
    assert K.dimension == 2 and betti_numbers(K) == [1, 0, 1]


def test_a_grid_is_answered_by_its_homotopy_type():
    """3 x 3 unit grid. At r = 0.6 the balls leave a hole in each unit square
    (beta_1 = 4); at r = 0.8 > sqrt(2)/2 the holes close — and the four corners of
    each square, co-circular, share a witness (the square's centre), so the NERVE
    has four tetrahedra in R^2. Its homotopy type is still the union of balls."""
    P = np.array([[i, j] for i in range(3) for j in range(3)], dtype=float)
    assert betti_numbers(AG.alpha_complex_dual(P, 0.6)) == [1, 4]
    K = AG.alpha_complex_dual(P, 0.8)
    assert K.n_simplices(3) == 4 and betti_numbers(K) == [1, 0, 0, 0]


def test_radius_convention_matches_the_other_builders():
    rng = np.random.default_rng(5)
    P = rng.uniform(size=(25, 2))
    r = 0.17
    assert set(CX.build_complex(P, r, "rips").simplices()) == set(rips_complex(P, 2 * r).simplices())
    assert set(CX.build_complex(P, r).simplices()) == set(AG.alpha_complex_dual(P, r).simplices())
    for (i, j) in AG.alpha_complex_dual(P, r).simplices(1):      # an alpha edge is a Cech edge
        assert np.linalg.norm(P[i] - P[j]) <= 2 * r + 1e-12


# ---------------------------------------------------------- the solver's audit

def _audit(P, r, dtype=torch.float64):
    """Re-decide every candidate the solver saw, by certificate. Same scaling as
    the builder (a power of two), and the exact solver for the gray zone."""
    sc = float(2.0 ** np.round(np.log2(r)))
    a1 = (r / sc) ** 2
    Xt = torch.as_tensor(P / sc, dtype=dtype)
    adj = AG._cech_graph(P / sc, a1, np.zeros(len(P)), torch.device("cpu"), dtype)
    nbr = [set(a.tolist()) for a in adj]
    prev = [(i,) for i in range(len(P))]
    k, bad_kkt, bad_rej, n = 1, 0, 0, 0
    Ps = P / sc
    while prev and k <= 6:
        cands = AG._candidates(prev, nbr, k, set(prev))
        if not cands:
            break
        by = {}
        for s in cands:
            by.setdefault(s[0], []).append(s)
        acc = []
        for x, g in by.items():
            nb = adj[x]
            pos = {int(v): i for i, v in enumerate(nb)}
            J = [[pos[v] for v in s[1:]] for s in g]
            D = Xt[torch.as_tensor(np.asarray(nb, dtype=np.int64))] - Xt[x]
            B, U, c1 = D @ D.T, -0.5 * (D * D).sum(1), a1 / 2
            Dn = Ps[np.asarray(nb, dtype=np.int64)] - Ps[x]
            Bn, Un = Dn @ Dn.T, -0.5 * (Dn * Dn).sum(1)
            st = dict(n_equality_only=0, n_active_set=0, n_exact_fallback=0,
                      n_undecided=0, n_screened=0)

            def exact_fn(rows, _x=x, _nb=nb, _J=J):
                out = []
                for i in rows:
                    e = AG.exact_decide(P, None, _x, _nb, _J[i], r)
                    out.append((e["accept"], None if e["c"] is None else float(e["c"]) / sc ** 2,
                                [float(v) for v in e["lam"]]))
                return out
            res = AG._decide(B, U, torch.as_tensor(np.asarray(J, dtype=np.int64)), c1, 24, 64,
                             1e-11, 1e-9, torch.as_tensor(Bn), torch.as_tensor(Un), st,
                             exact_fn=exact_fn)
            for i, s in enumerate(g):
                n += 1
                rep = AG.kkt_report(Bn, Un, J[i], res["lam"][i])
                if res["accept"][i]:
                    acc.append(s)
                    if not (rep["ok"] and rep["value"] <= c1 + 1e-9):
                        bad_kkt += 1
                elif rep["value"] <= c1 + 1e-9 and AG.primal_is_feasible(Dn, Un, J[i]):
                    bad_rej += 1
        prev = sorted(acc)
        k += 1
    return n, bad_kkt, bad_rej


def test_every_verdict_is_certified_by_kkt_or_by_linear_programming():
    rng = np.random.default_rng(3)
    for P, r in [(rng.uniform(size=(60, 3)), 0.55), (_sphere(2, 80), 0.5)]:
        n, bad_kkt, bad_rej = _audit(P, r)
        assert n > 300 and bad_kkt == 0 and bad_rej == 0, (n, bad_kkt, bad_rej)


def test_degenerate_configurations_are_answered_not_survived():
    t = np.arange(24) / 24 * 2 * np.pi
    cospherical = np.c_[np.cos(t), np.sin(t)]
    rng = np.random.default_rng(3)
    dup = np.vstack([rng.uniform(size=(25, 3)), rng.uniform(size=(25, 3))[:4]])
    grid = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)], float)
    for P, r in [(cospherical, 0.5), (dup, 0.6), (grid, 1.1)]:
        _n, bad_kkt, bad_rej = _audit(P, r)
        assert bad_kkt == 0 and bad_rej == 0, (bad_kkt, bad_rej)
    assert betti_numbers(AG.alpha_complex_dual(cospherical, 0.5)) == [1, 1]


def test_float32_screens_but_never_decides():
    """The float32 QP (`qp_device="mps"`, or `dtype=torch.float32` anywhere): it may
    only reject on a lower bound that clears its own evaluation error; the complex
    must be IDENTICAL to the float64 one — also on nearly flat input, where the
    bound's error is large, and on a cloud 1.3e5 radii from the origin in float64,
    whose float32 cast is off by ~1% of a neighbour distance (B and U used to be
    formed from that cast, outside the screen's error term: 8 simplices lost)."""
    rng = np.random.default_rng(3)
    Q, _ = np.linalg.qr(rng.normal(size=(5, 2)))
    flat = rng.uniform(size=(40, 2)) @ Q.T + 1e-5 * rng.normal(size=(40, 5))
    far = rng.uniform(size=(70, 3)) + 7e4
    for P, r in [(rng.uniform(size=(70, 3)), 0.55), (_sphere(2, 90), 0.5), (flat, 0.4),
                 (far, 0.55)]:
        a = AG.alpha_complex_dual(P, r, device="cpu", return_detail=True)
        b = AG.alpha_complex_dual(P, r, device="cpu", dtype=torch.float32, return_detail=True)
        assert set(a.complex.simplices()) == set(b.complex.simplices()), r
        assert b.stats["n_screened"] > 0


def _mutual_nearest_pairs(P):
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    return [(i, int(j)) for i, j in enumerate(nn) if i < j and nn[j] == i]


def test_the_float32_path_sends_ties_to_the_exact_solver():
    """r = |p_i - p_j| / 2 for a mutual nearest pair: the edge's witness is on the
    radius up to one rounding, a tie only `exact_decide` may call. The float32 path
    used to read the float64 authority's c back through float32 — rounded by
    ~3e-8 c1, past both 1e-9 bands — so most ties skipped the exact solver and
    about a quarter came out wrong, in both directions."""
    n_ties = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        for m in (3, 5):
            P = rng.uniform(size=(30, m))
            for i, j in _mutual_nearest_pairs(P)[:4]:
                r = float(np.linalg.norm(P[i] - P[j]) / 2)
                a = AG.alpha_complex_dual(P, r, device="cpu", return_detail=True)
                b = AG.alpha_complex_dual(P, r, device="cpu", dtype=torch.float32,
                                          return_detail=True)
                assert set(a.complex.simplices()) == set(b.complex.simplices()), (seed, m, i, j)
                e = AG.exact_decide(P, None, i, [v for v in range(30) if v != i],
                                    [j - (j > i)], r)
                assert ((i, j) in set(a.complex.simplices(1))) == e["accept"]
                for s in a.weight:                    # and the values are float64 ones
                    assert abs(a.weight[s] - b.weight[s]) <= 1e-12 * max(1.0, abs(a.weight[s]))
                n_ties += 1
    assert n_ties >= 20


def test_the_witness_realises_the_weight_in_the_restricted_voronoi_face():
    """Checked on a generic sample and on a grid, where most verdicts (ties at the
    square centres) are made by the exact solver and come back through its units."""
    for P, r in ((_sphere(2, 100), 0.55),
                 (np.array([[i, j] for i in range(4) for j in range(4)], float), 0.8)):
        R = AG.alpha_complex_dual(P, r, return_detail=True)
        _check_witnesses(P, r, R)
    assert R.stats["n_exact_rational"] > 0


def _check_witnesses(P, r, R):
    for s, y in R.witness.items():
        d = np.linalg.norm(P[list(s)] - y, axis=1)
        assert np.allclose(d, d[0], atol=1e-7) and d[0] <= r + 1e-7
        assert abs(d[0] ** 2 - R.weight[s]) < 1e-7
        assert np.min(np.linalg.norm(P - y, axis=1)) >= d[0] - 1e-7
        # the alpha value is never below the smallest enclosing radius
        assert R.weight[s] >= CX.meb_radius(P[list(s)]) ** 2 - 1e-9


def test_weighted_alpha_drops_hidden_points_like_cgal():
    """Unequal powers: a point whose ball is swallowed by its neighbours' balls has
    an empty power cell inside its ball and is NOT a vertex. The old k = 0 step kept
    every such point as an isolated vertex (beta_0 = 32 for 2 here). Against CGAL's
    exact weighted alpha complex: identical simplex for simplex, the vertex weights
    are CGAL's filtration values, and every witness is in the power cell of its
    simplex, at power distance = its weight from each vertex."""
    gd = need("gudhi")
    rng = np.random.default_rng(0)
    P = np.vstack([rng.normal(scale=0.05, size=(30, 3)), rng.normal(size=(30, 3)) * [2, 2, 0.2]])
    s = np.r_[np.full(30, 0.02), np.full(30, 0.6)] * rng.uniform(0.8, 1.2, 60)
    hidden_seen = 0
    for t in (0.3, 0.6, 1.0, 1.5):
        r, pw = ball_cover_args(s, t)
        st = gd.AlphaComplex(points=P, weights=pw, precision="exact").create_simplex_tree()
        filt = {tuple(sorted(x)): f for x, f in st.get_filtration()}
        R = AG.alpha_complex_dual(P, r, power=pw, max_simplices=None, return_detail=True)
        assert set(R.complex.simplices()) == {x for x, f in filt.items() if f <= r * r}, t
        for (i,) in R.complex.simplices(0):
            assert np.isclose(R.weight[(i,)], filt[(i,)], atol=1e-9), (t, i)
        for x, y in R.witness.items():
            pd = ((P - y) ** 2).sum(1) - pw                   # power distance to every site
            assert np.allclose(pd[list(x)], R.weight[x], atol=1e-7)
            assert pd.min() >= R.weight[x] - 1e-7 and R.weight[x] <= r * r + 1e-7
        hidden_seen += R.stats["n_hidden"]
    assert betti_numbers(R.complex)[0] == 2 and hidden_seen > 0
    # equal powers: no vertex needs the QP, so the unweighted path is the old one
    assert AG.alpha_complex_dual(P, 0.5, return_detail=True).stats["n_vertices_tested"] == 0


def test_the_answer_does_not_depend_on_units():
    P = _sphere(2, 100)
    base = set(AG.alpha_complex_dual(P, 0.55).simplices())
    for f in (1e-3, 1e3):
        assert set(AG.alpha_complex_dual(P * f, 0.55 * f).simplices()) == base, f


def test_a_cap_is_recorded_in_the_complex():
    K = AG.alpha_complex_dual(_sphere(2, 80), 0.5, max_dim=1)
    assert K.dimension == 1 and K.truncation_dim == 1 and not K.betti_is_exact


# ----------------------------------------------------------------- refusals

def test_refusals():
    """30 integer points EXACTLY on the sphere of radius 3 (every permutation and
    sign of (3,0,0) and (1,2,2)). Above r = 3 the centre witnesses every subset,
    so the alpha complex is the full simplex on 30 vertices: refused by name.
    (A float sample of the unit sphere is not exactly co-spherical — its norms are
    1 +- 1e-16 — and its exact alpha complex above r = 1 is the Delaunay
    triangulation of the ball, which is what is returned.)"""
    import itertools
    pts = {tuple(a * b for a, b in zip(perm, sg)) for v in ((3, 0, 0), (1, 2, 2))
           for perm in itertools.permutations(v) for sg in itertools.product((1, -1), repeat=3)}
    P = np.array(sorted(pts), dtype=float)
    assert len(P) == 30 and set((P ** 2).sum(1)) == {9.0}
    try:
        AG.alpha_complex_dual(P, 3.5, max_simplices=1000)
        raise AssertionError("a radius above the circumradius must be refused")
    except AG.AlphaBudgetExceeded as e:
        assert "circumradius" in str(e)
    K = AG.alpha_complex_dual(P, 2.0)                    # below it: a 2-sphere
    assert betti_numbers(K) == [1, 0, 1]
    for bad in (0.0, -1.0):
        raises(ValueError, AG.alpha_complex_dual, _circle(20), bad)


# ------------------------------------------ the graph and the QP on any device

def _graph_devices():
    """Where the Cech graph can run here. float32 on the CPU always, so the
    float32 bound is exercised on every machine, not only on a GPU."""
    out = [(torch.device("cpu"), torch.float64), (torch.device("cpu"), torch.float32)]
    if torch.backends.mps.is_available():
        out.append((torch.device("mps"), torch.float32))
    if torch.cuda.is_available():
        out += [(torch.device("cuda"), torch.float64), (torch.device("cuda"), torch.float32)]
    return out


def _exact_cech_edges(P, r, power=None):
    """The Cech graph in rational arithmetic on the floats as given:
    |x - y| <= R_x + R_y  <=>  s = d^2 - R_x^2 - R_y^2 <= 0 or s^2 <= 4 R_x^2 R_y^2."""
    from fractions import Fraction as F
    X = [[F(float(v)) for v in row] for row in P]
    pw = [F(0)] * len(P) if power is None else [F(float(v)) for v in power]
    R2 = [F(float(r)) ** 2 + p for p in pw]
    out = set()
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            if R2[i] < 0 or R2[j] < 0:
                continue
            s = sum((a - b) ** 2 for a, b in zip(X[i], X[j])) - R2[i] - R2[j]
            if s <= 0 or s * s <= 4 * R2[i] * R2[j]:
                out.add((i, j))
    return out


def test_the_cech_graph_holds_every_exact_edge_on_every_device_far_from_the_origin():
    """THE BUG THAT WAS HERE: `torch.cdist` against a relative margin, which above 25
    points is |x|^2 + |y|^2 - 2 x.y, with an error eps |x|^2 — on MPS (float32) it
    lost ~50% of the true edges of clouds of network activations, ~1e3-1e7 radii from the
    origin, and in float64 it lost edges there too (5029 of them) and at ties.
    Dyadic clouds translated by powers of two (exact, so the exact graph does not
    move), with pairs EXACTLY on the threshold, unweighted and weighted with a dead
    point: every exact edge must be there, on every device, symmetric — and on a
    cloud this compact once centred, nothing far from the threshold. Then a cloud
    spread over 1e20 radii, where |y|^2 overflows float32 unless it is rescaled."""
    rng = np.random.default_rng(0)
    base = rng.integers(0, 1 << 10, size=(40, 6)) / (1 << 10)
    base[1] = base[0] + np.eye(6)[0] / 16          # two pairs exactly 1/16 apart:
    base[3] = base[2] + np.eye(6)[1] / 16          # ties at r = 1/32
    pw = rng.integers(-(1 << 6), 1 << 6, size=40) / (1 << 14)
    pw[5] = -1.0                                   # an empty ball
    n_edges = 0
    for off in (0.0, 2.0 ** 12, 2.0 ** 22):
        P = base + off
        for r, power in ((1 / 32, None), (0.3, None), (0.3, pw)):
            want = _exact_cech_edges(P, r, power)
            n_edges += len(want)
            sc = float(2.0 ** np.round(np.log2(r)))
            p = np.zeros(len(P)) if power is None else power / sc ** 2
            rad = np.sqrt(np.maximum(r * r + (0 if power is None else power), 0))
            for dev, dt in _graph_devices():
                adj = AG._cech_graph(P / sc, (r / sc) ** 2, p, dev, dt)
                got = {(i, int(j)) for i, a in enumerate(adj) for j in a if i < j}
                assert all(i in set(adj[int(j)].tolist()) for i, a in enumerate(adj) for j in a)
                assert want <= got, (off, r, dev, dt, sorted(want - got)[:5])
                slack = 1e-10 if dt == torch.float64 else 1e-5
                for i, j in got - want:
                    assert np.linalg.norm(P[i] - P[j]) <= (rad[i] + rad[j]) * (1 + slack)
    assert n_edges > 300
    for dev, dt in _graph_devices():
        adj = AG._cech_graph(np.array([[0.0], [0.5], [1e20]]), 1.0, np.zeros(3), dev, dt)
        assert [a.tolist() for a in adj] == [[1], [0], []], (dev, dt)
    assert AG.alpha_complex_dual(np.zeros((4, 0)), 1.0).size_vector() == [4, 6, 4, 1]


def test_the_complex_does_not_move_when_the_cloud_does():
    """Translating by a dyadic vector is exact, so the complex must not change: on
    the default device (on a Mac, the graph on MPS in float32), on the CPU, and it
    must be CGAL's. The old graph failed this in float32 at 2^10 (128 simplices
    missing, 6 spurious) and in float64 at 2^24. Not along (1, 1, 1): there the
    cancellation happens to err toward letting every pair in, which is harmless."""
    gd = need("gudhi")
    P = np.random.default_rng(1).integers(0, 1 << 12, size=(50, 3)) / (1 << 12)
    st = gd.AlphaComplex(points=P, precision="exact").create_simplex_tree()
    filt = [(tuple(sorted(s)), f) for s, f in st.get_filtration()]
    for r in _radii_between([f for _, f in filt], 3):
        want = {s for s, f in filt if f <= r * r}
        for off in (0.0, 2.0 ** 10, 2.0 ** 24):
            for kw in ({}, {"device": "cpu"}):
                got = set(AG.alpha_complex_dual(P + off * np.array([1.0, 0.75, -0.5]), float(r),
                                                max_simplices=None, **kw).simplices())
                assert got == want, (r, off, kw, sorted(got ^ want)[:5])


def test_the_qp_runs_on_mps_and_returns_the_cpu_complex():
    """`qp_device="mps"` crashed from the day it was added (`.double()` on an MPS
    tensor: MPS has no float64). Now the float32 screen runs on the GPU and the
    complex, weights and witnesses are the float64 ones — on a generic cloud, on a
    grid (ties: the exact solver), and weighted (hidden points: the k = 0 QP). By
    default the QP stays on the CPU (it is faster there; see `alpha_complex_dual`)."""
    if not torch.backends.mps.is_available():
        skip("no MPS device")
    rng = np.random.default_rng(0)
    grid = np.array([[i, j] for i in range(4) for j in range(4)], float)
    Pw = np.vstack([rng.normal(scale=0.05, size=(20, 3)), rng.normal(size=(20, 3)) * [2, 2, 0.2]])
    rw, pw = ball_cover_args(np.r_[np.full(20, 0.02), np.full(20, 0.6)], 0.6)
    for P, r, power in ((rng.uniform(size=(60, 3)), 0.3, None), (grid, 0.8, None), (Pw, rw, pw)):
        a = AG.alpha_complex_dual(P, r, power=power, device="cpu", return_detail=True)
        d = AG.alpha_complex_dual(P, r, power=power, return_detail=True)
        b = AG.alpha_complex_dual(P, r, power=power, qp_device="mps", return_detail=True)
        assert (d.stats["graph_device"], d.device, d.dtype) == ("mps", "cpu", "float64")
        assert (b.device, b.dtype) == ("mps", "float32")
        assert set(a.complex.simplices()) == set(b.complex.simplices()) == set(d.complex.simplices())
        for s in a.weight:
            assert abs(a.weight[s] - b.weight[s]) <= 1e-9 * max(1.0, abs(a.weight[s]))
            assert np.allclose(a.witness[s], b.witness[s], atol=1e-9)
    assert b.stats["n_vertices_tested"] > 0
    raises(ValueError, AG.alpha_complex_dual, grid, 0.8, qp_device="mps", dtype=torch.float64)


def test_a_neighbourhood_float32_cannot_hold_is_decided_in_float64():
    """B = D D^T ~ 1e40 overflows float32 (on MPS, eigh raised on the inf): the
    float32 QP hands that neighbourhood to float64 on the host instead."""
    P = np.array([[0.0, 0.0], [1e20, 0.0], [0.0, 1.5e20]])
    pw = np.full(3, 1e40)
    a = AG.alpha_complex_dual(P, 1.0, power=pw, device="cpu", return_detail=True)
    b = AG.alpha_complex_dual(P, 1.0, power=pw, device="cpu", dtype=torch.float32,
                              return_detail=True)
    assert set(a.complex.simplices()) == set(b.complex.simplices())
    assert a.complex.size_vector() == [3, 3, 1]
    assert all(np.isclose(a.weight[s], b.weight[s], rtol=1e-12) for s in a.weight)


def test_eigh_is_guarded():
    w, _Q = AG._eigh(torch.eye(3, dtype=torch.float64).expand(2, 3, 3).contiguous())
    assert torch.allclose(w, torch.ones(2, 3, dtype=torch.float64))


# ------------------------------------------------ why this complex, not Rips

def test_rips_does_not_resolve_h2_where_the_alpha_complex_does():
    """On 60 points of S^2 the alpha complex reports beta_2 = 1; Rips reports it at
    no radius of the sweep — not yet connected below the covering scale, cavity
    already filled above it."""
    P = _sphere(2, 60)
    assert betti_numbers(AG.alpha_complex_dual(P, 0.75)) == [1, 0, 1]
    for eps in (0.5, 0.65, 0.8, 0.95):
        b = field_betti(rips_complex(P, float(eps), max_dim=3))
        assert not (len(b) > 2 and b[0] == 1 and b[2] == 1), (eps, b)


def test_without_witnesses_the_complex_and_the_weights_are_the_same():
    """`witnesses=False` only stops storing the witness points (m floats per simplex):
    the same complex and the same weights, plain and weighted (with hidden points)."""
    rng = np.random.default_rng(21)
    P = rng.normal(size=(40, 4))
    s = rng.uniform(0.5, 2.0, len(P))
    t = 1.5                                          # balls t * s_i: 17 points hidden
    for r, pw, hidden in ((0.9, None, False), (t * s.min(), t * t * (s * s - s.min() ** 2), True)):
        a = AG.alpha_complex_dual(P, r, power=pw, max_simplices=None, return_detail=True)
        b = AG.alpha_complex_dual(P, r, power=pw, max_simplices=None, return_detail=True,
                                  witnesses=False)
        assert (a.stats["n_hidden"] > 0) == hidden == (b.stats["n_hidden"] > 0)
        assert set(a.complex.simplices()) == set(b.complex.simplices())
        assert a.weight == b.weight and len(a.witness) == len(a.weight) and not b.witness


def test_pinv_detail_reuses_one_eigendecomposition():
    from unittest.mock import patch
    import torch
    from dualalpha import alpha as AG
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        M = torch.tensor([[[2., 0.], [0., 4.]], [[1., 1.], [1., 1.]]],
                         dtype=torch.float64, device=device)
        rhs = torch.tensor([[2., 8.], [2., 2.]], dtype=torch.float64, device=device)
        with patch.object(AG, "_eigh", wraps=AG._eigh) as eig:
            x, ok, rel, cut = AG._pinv_detail(M, rhs, 1e-12)
            assert eig.call_count == 1
        torch.testing.assert_close(x, torch.tensor([[1., 2.], [1., 1.]],
                                                   dtype=torch.float64, device=device))
        assert ok.all() and (rel < 1e-12).all()
        assert cut.tolist() == [False, True]


def test_neighbourhood_cache_preserves_weighted_and_unweighted_complexes():
    """The reference implementation's per-vertex Gram cache (`_test_dimension`)."""
    from unittest.mock import patch
    from dualalpha import alpha as AG
    import torch
    P = np.random.default_rng(28).normal(size=(10, 4))
    original = AG._test_dimension
    def uncached(*args, **kwargs):
        kwargs["gram_cache"] = None
        return original(*args, **kwargs)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        for power in (None, np.linspace(-0.2, 0.2, len(P))):
            kw = dict(radius=2.0, max_dim=3, power=power, device=device, return_detail=True,
                      method="reference")
            cached = AG.alpha_complex_dual(P, **kw)
            with patch.object(AG, "_test_dimension", side_effect=uncached):
                reference = AG.alpha_complex_dual(P, **kw)
            assert cached.weight == reference.weight
            for simplex in cached.witness:
                np.testing.assert_array_equal(cached.witness[simplex], reference.witness[simplex])
            assert cached.stats["gram_cache_hits"] > 0
            assert cached.stats["gram_cache_bytes"] <= 64 * 1024**2


def test_bucketed_active_solve_matches_full_padded_solve():
    rng = np.random.default_rng(412)
    D = torch.tensor(rng.normal(size=(35, 12)), dtype=torch.float64)
    B = D @ D.T
    width = 32
    counts = torch.tensor([0, 1, 3, 8, 9, 16, 17, 31, 32])
    W = torch.arange(width)[None].expand(len(counts), -1)
    p = torch.full((len(counts),), 34)
    active = torch.arange(width)[None] < counts[:, None]
    s2 = B.diagonal().max()
    M = B[W[:, :, None], W[:, None, :]]
    M = torch.where(active[:, :, None] & active[:, None, :], M, s2 * torch.eye(width))
    rhs = B[W, p[:, None]] * active
    expected, _ = AG._batched_pinv_solve(M, rhs, 1e-12)
    actual = AG._working_set_solve(B, W, counts, p, s2, 1e-12)
    torch.testing.assert_close(actual, expected * active, atol=1e-10, rtol=1e-10)


def test_streaming_budget_stops_candidate_enumeration_early():
    """The reference implementation's candidate generator (`_iter_candidates`)."""
    from unittest.mock import patch
    original = AG._iter_candidates
    yielded = []
    def counted(*args):
        for candidate in original(*args):
            yielded.append(candidate)
            yield candidate
    P = np.eye(30)
    with patch.object(AG, "_iter_candidates", side_effect=counted):
        raises(AG.AlphaBudgetExceeded, AG.alpha_complex_dual, P, 2., max_dim=3,
               max_simplices=50, device="cpu", method="reference")
    assert len(yielded) == 21  # 30 vertices + 21 candidates: budget stops here


def test_chunk_sizes_and_compact_output_preserve_the_complex():
    P = np.random.default_rng(19).normal(size=(13, 4))
    a = AG.alpha_complex_dual(P, 2., max_dim=3, device="cpu", batch=4096, return_detail=True)
    b = AG.alpha_complex_dual(P, 2., max_dim=3, device="cpu", batch=7,
                              return_detail=True, build_complex=False)
    assert b.complex is None and b.stats["peak_candidate_chunk"] <= 7
    assert a.weight.keys() == b.weight.keys()
    np.testing.assert_allclose([a.weight[k] for k in a.weight], [b.weight[k] for k in a.weight], atol=1e-11)
    assert a.stats["peak_vertices_per_batch"] > 1


def test_cached_rational_geometry_matches_fresh_decisions():
    P = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    geometry = {}
    for power in (None, np.array([0., .1, -.2, .3])):
        geometry.clear()
        for J in ([0], [1], [0, 1], [0, 1, 2]):
            a = AG.exact_decide(P, power, 0, [1, 2, 3], J, 1.)
            b = AG.exact_decide(P, power, 0, [1, 2, 3], J, 1., _geometry=geometry)
            assert a == b


def test_cuda_certification_and_fallback_match_cpu():
    if not torch.cuda.is_available():
        skip("CUDA device unavailable")
    clouds = [np.random.default_rng(10).normal(size=(12, 5)), np.eye(8)]
    for P in clouds:
        for iterations in (1, 64):
            kw = dict(radius=2., max_dim=3, max_iter=iterations, return_detail=True)
            cpu = AG.alpha_complex_dual(P, device="cpu", **kw)
            gpu = AG.alpha_complex_dual(P, device="cuda", **kw)
            assert cpu.weight.keys() == gpu.weight.keys()
            np.testing.assert_allclose([cpu.weight[k] for k in cpu.weight],
                                       [gpu.weight[k] for k in cpu.weight], atol=1e-9, rtol=1e-9)


# ------------------------- the batched pipeline (19 Nov 2026) against the reference

def _same_result(a, b, wtol=1e-9):
    """Identical complexes; weights and witnesses equal to float64 rounding."""
    assert set(a.complex.simplices()) == set(b.complex.simplices())
    assert a.weight.keys() == b.weight.keys()
    assert a.stats["dim_sizes"] == b.stats["dim_sizes"]
    assert a.stats["n_hidden"] == b.stats["n_hidden"]
    assert a.complex.truncation_dim == b.complex.truncation_dim
    for s in a.weight:
        assert abs(a.weight[s] - b.weight[s]) <= wtol * max(1.0, abs(a.weight[s])), s
    assert a.witness.keys() == b.witness.keys()
    for s in a.witness:
        np.testing.assert_allclose(a.witness[s], b.witness[s], atol=1e-8, rtol=1e-8)


def _batched_cases():
    rng = np.random.default_rng(41)
    for m in (2, 3, 4, 5, 6):                                  # generic, every scale
        P = rng.uniform(size=(22, m))
        d = np.linalg.norm(P[:, None] - P[None], axis=2)
        for q in (0.1, 0.25, 0.5):
            yield P, float(np.quantile(d[d > 0], q)) / 2, {}
    for k in (2, 4):                                           # low dimension in R^192
        Q, _ = np.linalg.qr(rng.normal(size=(192, k)))
        P = rng.normal(size=(70, k)) @ Q.T + 40 * rng.normal(size=192)
        yield P, 0.45 * k ** 0.5, dict(max_dim=k + 1)
    P = np.vstack([rng.normal(scale=0.05, size=(20, 3)), rng.normal(size=(25, 3))])
    s = np.r_[np.full(20, 0.02), np.full(25, 0.6)] * rng.uniform(0.8, 1.2, 45)
    for t in (0.3, 1.0):                                       # weighted, hidden points
        r, pw = ball_cover_args(s, t)
        yield P, r, dict(power=pw)
    grid = np.array([[i, j] for i in range(4) for j in range(4)], float)
    yield grid, 0.8, {}                                        # ties: the exact solver
    yield grid, np.sqrt(0.5), {}                               # AT the alpha value
    t = np.arange(16) / 16 * 2 * np.pi
    yield np.c_[np.cos(t), np.sin(t)], 0.5, {}                 # co-circular
    Q, _ = np.linalg.qr(rng.normal(size=(5, 2)))
    flat = rng.uniform(size=(16, 2)) @ Q.T + 1e-6 * rng.normal(size=(16, 5))
    for r in (0.3, 4.0):                                       # flat simplices
        yield flat, r, {}
    P = rng.uniform(size=(40, 3))
    yield P, 0.3, dict(dtype=torch.float32)                    # the float32 screen
    yield P, 0.3, dict(batch=5)                                # many small chunks
    yield P, 0.3, dict(mem_budget=1 << 16, max_dim=2)          # a tiny memory budget
    yield P, 0.3, dict(max_iter=2, w_max=3)                    # the float64 authority


def test_the_batched_pipeline_builds_the_reference_complex():
    """`method="batched"` (the default) against `method="reference"` (the per-vertex
    implementation): the same complex on generic, low-dimensional-in-R^192, weighted
    (hidden points), degenerate (ties, co-circular, flat) input, through the float32
    screen, in small chunks and through the float64 authority — and every verdict that
    needed it went through the exact solver in both."""
    n = 0
    for P, r, kw in _batched_cases():
        kw = dict(kw, max_simplices=None, return_detail=True)
        a = AG.alpha_complex_dual(P, r, method="reference", **kw)
        b = AG.alpha_complex_dual(P, r, **kw)
        _same_result(a, b)
        assert b.stats["method"] == "batched" and b.arrays is not None
        for key in ("n_candidates", "n_exact_rational"):
            assert a.stats[key] == b.stats[key], (key, a.stats[key], b.stats[key])
        n += 1
    assert n >= 25


def test_the_batched_budget_is_the_reference_budget_and_stops_early():
    """AlphaBudgetExceeded at the same dimension as the reference, with the same
    message, and without materialising the refused dimension: eye(40) at r = 2 has
    C(40, 3) = 9880 candidate triangles; with 180 simplices of budget left, one slice
    of joined pairs (at most 4096) is generated before the refusal."""
    from unittest.mock import patch
    P = np.eye(40)
    for budget in (30, 500, 1000):
        ea = raises(AG.AlphaBudgetExceeded, AG.alpha_complex_dual, P, 2., max_dim=3,
                    max_simplices=budget, method="reference")
        eb = raises(AG.AlphaBudgetExceeded, AG.alpha_complex_dual, P, 2., max_dim=3,
                    max_simplices=budget)
        assert str(ea) == str(eb)
    original = AG._candidates_batched
    rows = []

    def counted(*a, **k):
        for c in original(*a, **k):
            rows.append(int(c.shape[0]))
            yield c
    with patch.object(AG, "_candidates_batched", side_effect=counted):
        raises(AG.AlphaBudgetExceeded, AG.alpha_complex_dual, P, 2., max_dim=3,
               max_simplices=1000)
    assert rows[0] == 780 and sum(rows[1:]) <= 4096, rows


def test_the_batched_candidates_are_the_lazy_set():
    """`_candidates_batched` (array joins) against `_candidates` (the generator) at
    every dimension, from random accepted subsets: the same simplices, each once, in
    lexicographic order."""
    rng = np.random.default_rng(8)
    n_checked = 0
    for trial in range(6):
        P = rng.uniform(size=(30, 3))
        indptr, indices = AG._cech_graph(P, 0.12, np.zeros(30), torch.device("cpu"),
                                         torch.float64, csr=True)
        nbr = [set(indices[indptr[i]:indptr[i + 1]].tolist()) for i in range(30)]
        verts = sorted(rng.choice(30, 26, replace=False).tolist())
        prev = [(v,) for v in verts]
        alive = torch.zeros(30, dtype=torch.bool)
        alive[verts] = True
        for k in range(1, 5):
            want = sorted(AG._candidates(prev, nbr, k, set(prev)))
            got = [tuple(r) for c in AG._candidates_batched(
                torch.as_tensor(prev, dtype=torch.long).reshape(-1, k), k, 30,
                torch.as_tensor(indptr), torch.as_tensor(indices), alive, pair_chunk=7)
                for r in c.tolist()]
            assert got == want, (trial, k)
            n_checked += len(got)
            keep = rng.uniform(size=len(want)) < 0.8
            prev = [s for s, kk in zip(want, keep) if kk]
            if not prev:
                break
    assert n_checked > 300


def test_the_integer_exact_solver_is_the_fraction_solver():
    """`exact_decide` (integer Grams, one common denominator) against
    `_exact_decide_fractions` (the Fraction solver it replaced): the same verdict, the
    same rationals c and lambda, the same reason — on generic, weighted, co-spherical,
    duplicated, flat and far-from-the-origin input, every equality block up to 3."""
    import itertools
    rng = np.random.default_rng(12)
    t = np.arange(10) / 10 * 2 * np.pi
    clouds = [rng.uniform(size=(9, 3)), np.c_[np.cos(t), np.sin(t)],
              np.array(list(itertools.product(range(2), repeat=3)), float),
              np.vstack([rng.uniform(size=(7, 2)), rng.uniform(size=(7, 2))[:2]]),
              rng.uniform(size=(8, 2)) @ np.linalg.qr(rng.normal(size=(4, 2)))[0].T
              + 1e-7 * rng.normal(size=(8, 4)),
              rng.uniform(size=(8, 3)) + 7e4]
    n = 0
    for P in clouds:
        for power in (None, rng.uniform(-0.05, 0.05, len(P))):
            for r in (0.4, 0.9):
                nb = list(range(1, len(P)))
                for k in range(4):
                    for J in itertools.islice(itertools.combinations(range(len(nb)), k), 6):
                        a = AG.exact_decide(P, power, 0, nb, list(J), r)
                        b = AG._exact_decide_fractions(P, power, 0, nb, list(J), r)
                        assert a == b, (P.shape, power is None, r, J)
                        n += 1
    assert n > 300


def test_the_rows_working_set_solve_is_the_per_vertex_one():
    """`_ws_solve_rows` (rows of several vertices, different widths) against
    `_working_set_solve` (one vertex's packet at its own width)."""
    rng = np.random.default_rng(4)
    blocks, rows = [], []
    for v, (n, width) in enumerate(((20, 12), (35, 32), (10, 9))):
        D = rng.normal(size=(n, 6))
        blocks.append(torch.tensor(D @ D.T))
        counts = torch.tensor([0, 1, 3, min(8, width), min(9, width), width])
        W = torch.stack([torch.randperm(n - 1)[:width] for _ in counts])
        p = torch.full((len(counts),), n - 1)
        s2 = blocks[-1].diagonal().max()
        rows.append((v, W, counts, p, s2, width,
                     AG._working_set_solve(blocks[-1], W, counts, p, s2, 1e-12)))
    nmax = max(B.shape[0] for B in blocks)
    Bc = torch.zeros((len(blocks), nmax, nmax), dtype=torch.float64)
    for i, B in enumerate(blocks):
        Bc[i, :B.shape[0], :B.shape[0]] = B
    wc = max(r[5] for r in rows)
    for v, W, counts, p, s2, width, want in rows:
        Wp = torch.zeros((len(counts), wc), dtype=torch.long)
        Wp[:, :width] = W
        got = AG._ws_solve_rows(Bc, torch.full((len(counts),), v), Wp, counts, p,
                                torch.full((len(counts),), float(s2), dtype=torch.float64),
                                torch.full((len(counts),), width), 1e-12)
        torch.testing.assert_close(got[:, :width], want, atol=1e-10, rtol=1e-10)
        assert (got[:, width:] == 0).all()


def test_the_gram_matmul_path_builds_the_same_complex():
    """The batched Gram matmul (the CUDA path: one matmul per group of vertices, the
    lower triangle mirrored) run on the CPU, in tiny chunks, against the reference."""
    from unittest.mock import patch
    rng = np.random.default_rng(3)
    Q, _ = np.linalg.qr(rng.normal(size=(192, 3)))
    P = rng.normal(size=(80, 3)) @ Q.T + 25 * rng.normal(size=192)
    with patch.object(AG, "_GRAM_BATCHED_MATMUL", True):
        for kw in ({}, dict(dtype=torch.float32)):
            b = AG.alpha_complex_dual(P, 0.7, max_dim=3, return_detail=True, max_simplices=None,
                                      mem_budget=1 << 20, **kw)
            a = AG.alpha_complex_dual(P, 0.7, max_dim=3, return_detail=True, max_simplices=None,
                                      method="reference", **kw)
            _same_result(a, b)
            assert b.stats["equality_batches"] > 10


def test_the_complex_from_arrays_is_the_constructed_one():
    from dualalpha.simplicial import SimplicialComplex as SCx
    K = rips_complex(np.random.default_rng(2).uniform(size=(30, 2)), 0.35, max_dim=3)
    arrays = {d: np.array(K.simplices(d), dtype=np.int64).reshape(-1, d + 1)
              for d in range(K.dimension + 1)}
    L = SCx.from_sorted_arrays(arrays, truncation_dim=3)
    assert L._by_dim == {d: K._by_dim[d] for d in sorted(K._by_dim)}
    assert L._index == K._index and L.truncation_dim == 3
    assert L.size_vector() == K.size_vector()
    bad = dict(arrays)
    bad[1] = bad[1][1:]                                     # an edge of a triangle missing
    e = raises(ValueError, SCx.from_sorted_arrays, bad)
    assert "not closed under faces" in str(e)
    raises(ValueError, SCx.from_sorted_arrays, {0: arrays[0][::-1]})       # not sorted
    assert SCx.from_sorted_arrays({}).size_vector() == []


def test_importing_never_initialises_cuda():
    """A parent that forks workers: the parent imports everything and must never
    initialise CUDA (it does not survive fork)."""
    import subprocess
    import sys
    import os
    code = ("import torch; import dualalpha, dualalpha.alpha, dualalpha.chain; "
            "print(torch.cuda.is_initialized())")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.stdout.strip() == "False", out.stderr[-500:]


def test_the_batched_pipeline_on_a_gpu_is_the_cpu_reference():
    """CUDA: float64 end to end, and the float32 screen. MPS: the default split (graph
    on MPS, QP on the CPU) and `qp_device="mps"`. Both against the CPU reference."""
    runs = []
    if torch.cuda.is_available():
        runs += [dict(device="cuda"), dict(device="cuda", dtype=torch.float32),
                 dict(device="cuda", mem_budget=1 << 20)]
    if torch.backends.mps.is_available():
        runs += [dict(device="mps"), dict(qp_device="mps")]
    if not runs:
        skip("no CUDA or MPS device")
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(192, 4)))
    P = rng.normal(size=(90, 4)) @ Q.T + 30 * rng.normal(size=192)
    Pw = np.vstack([rng.normal(scale=0.05, size=(20, 3)), rng.normal(size=(20, 3)) * [2, 2, 0.2]])
    rw, pw = ball_cover_args(np.r_[np.full(20, 0.02), np.full(20, 0.6)], 0.6)
    grid = np.array([[i, j] for i in range(4) for j in range(4)], float)
    for X, r, kw in ((P, 0.8, dict(max_dim=3)), (Pw, rw, dict(power=pw)), (grid, 0.8, {})):
        a = AG.alpha_complex_dual(X, r, device="cpu", method="reference", return_detail=True,
                                  max_simplices=None, **kw)
        for extra in runs:
            b = AG.alpha_complex_dual(X, r, return_detail=True, max_simplices=None, **kw, **extra)
            _same_result(a, b)


def test_eigh_in_slices_is_eigh():
    """On CUDA `_eigh` decomposes at most `_EIGH_MAX_BATCH` matrices per call (cuSOLVER's
    batched solvers reject large batches: the H200 failure of 19 Nov 2026). Slicing must
    change nothing: each matrix is decomposed on its own. Checked here on the CPU, where
    LAPACK is called per matrix, so the results are bitwise equal."""
    import torch
    g = torch.Generator().manual_seed(7)
    for n in (1, 2, 3, 5):
        A = torch.randn(1037, n, n, dtype=torch.float64, generator=g)
        M = A @ A.transpose(1, 2)
        w0, Q0 = torch.linalg.eigh(M)
        for mb in (1, 64, 1000, 1 << 15):
            w, Q = AG._eigh_chunked(M, mb)
            assert torch.equal(w, w0) and torch.equal(Q, Q0), (n, mb)
        w, Q = AG._eigh_chunked(M.reshape(17, 61, n, n), 100)       # several batch dims
        assert torch.equal(w, w0.reshape(17, 61, n)) and torch.equal(Q, Q0.reshape(17, 61, n, n))
    w, Q = AG._eigh_chunked(torch.zeros(0, 4, 4, dtype=torch.float64), 8)
    assert w.shape == (0, 4) and Q.shape == (0, 4, 4)


def test_eigh_learns_the_batch_limit():
    """A solver that refuses batches above some size (cuSOLVER on the H200 refused
    32768 matrices of size 1): the slices halve until accepted, the size is kept, and
    the result is the plain decomposition."""
    import torch
    real = torch.linalg.eigh
    calls = []

    def picky(M):
        calls.append(M.shape[0])
        if M.shape[0] > 3000:
            raise RuntimeError("cusolver error: CUSOLVER_STATUS_INVALID_VALUE (simulated)")
        return real(M)

    g = torch.Generator().manual_seed(3)
    A = torch.randn(20000, 2, 2, dtype=torch.float64, generator=g)
    M = A @ A.transpose(1, 2)
    w0, Q0 = real(M)
    saved, saved_warned = AG._EIGH_MAX_BATCH, set(AG._EIGH_WARNED)
    torch.linalg.eigh = picky
    try:
        AG._EIGH_MAX_BATCH = 1 << 15
        import warnings
        AG._EIGH_WARNED.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            w, Q = AG._eigh_chunked(M)
        assert torch.equal(w, w0) and torch.equal(Q, Q0)
        assert AG._EIGH_MAX_BATCH == 2048 and max(c for c in calls if c <= 3000) <= 2048
        said = [str(x.message) for x in caught]
        assert any("refused 20000 matrices of size 2" in m for m in said), said
        assert sum("accepted 2048 matrices of size 2" in m for m in said) == 1, said
        calls.clear()
        w, Q = AG._eigh_chunked(M)                   # the learned size, no refusal now
        assert all(c <= 2048 for c in calls) and torch.equal(w, w0)
    finally:
        torch.linalg.eigh = real
        AG._EIGH_MAX_BATCH = saved
        AG._EIGH_WARNED.clear()
        AG._EIGH_WARNED.update(saved_warned)



# ------------------------------------------------------ the 25 Nov 2026 speedups
def _weighted_cloud(seed=5, n=70, m=3):
    rng = np.random.default_rng(seed)
    P = rng.normal(size=(n, m))
    s = rng.uniform(0.3, 0.8, n)
    r, pw = ball_cover_args(s, 0.6)
    return P, r, pw


def test_a_build_reusing_a_smaller_one_is_a_fresh_build():
    """`alpha_complex_dual(prior=...)` (power rungs, built one after the
    other): with a fixed power diagram the alpha filtration does not depend on the
    radius, so the prior build's simplices and weights are taken as they are and only
    the new candidates are solved — the same simplices as a fresh build, the weights
    equal to rounding (and the reused ones the prior's, bit for bit); a prior on other
    points, other powers or a larger radius is refused."""
    P, r, pw = _weighted_cloud()
    kw = dict(power=pw, max_dim=3, max_simplices=None, return_detail=True,
              witnesses=False, build_complex=False)
    radii = [r * f for f in (1.0, 1.15, 1.3, 1.6)]
    prior = None
    for R in radii:
        b = AG.alpha_complex_dual(P, R, prior=prior, **kw)
        f = AG.alpha_complex_dual(P, R, **kw)
        for d in f.arrays:
            assert np.array_equal(b.arrays[d][0], f.arrays[d][0]), (R, d)
            np.testing.assert_allclose(b.arrays[d][1], f.arrays[d][1], rtol=1e-9, atol=1e-12)
        if prior is not None:
            assert b.stats.get("n_reused", 0) == sum(len(prior.arrays[d][0]) for d in prior.arrays if d >= 1)
            for d in prior.arrays:
                if d == 0:
                    continue
                pos = {tuple(x): i for i, x in enumerate(b.arrays[d][0].tolist())}
                idx = [pos[tuple(x)] for x in prior.arrays[d][0].tolist()]
                assert np.array_equal(b.arrays[d][1][idx], prior.arrays[d][1])
        prior = b
    small = AG.alpha_complex_dual(P, radii[1], **kw)
    raises(ValueError, AG.alpha_complex_dual, P, radii[0], prior=small, **kw)       # larger radius
    raises(ValueError, AG.alpha_complex_dual, P + 1e-3, radii[2], prior=small, **kw)  # other points
    raises(ValueError, AG.alpha_complex_dual, P, radii[2], prior=small, **dict(kw, power=pw * 1.01))
    raises(ValueError, AG.alpha_complex_dual, P, radii[2], prior=small, **dict(kw, witnesses=True))


def test_constraint_pruning_modes_build_the_same_complex():
    """From dimension 2 on each QP keeps the constraints of the alpha neighbours of its
    smallest vertex ("vertex") or of the link of its facet ("link", the default): proofs
    in `_restrict_to_alpha_edges` / `_solve_dimension_link`. The same simplices and the
    same weights to rounding as the unpruned QPs, weighted (hidden points) or not."""
    from unittest.mock import patch
    P, r, pw = _weighted_cloud(seed=9, n=60, m=4)
    cases = [(P, r * 1.4, pw), (np.random.default_rng(2).uniform(size=(40, 3)), 0.3, None)]
    for Q, R, w in cases:
        kw = dict(power=w, max_dim=3, max_simplices=None, return_detail=True)
        with patch.object(AG, "_PRUNE_TO_ALPHA_EDGES", False):
            ref = AG.alpha_complex_dual(Q, R, **kw)
        for mode in ("vertex", "link"):
            with patch.object(AG, "_PRUNE_MODE", mode):
                got = AG.alpha_complex_dual(Q, R, **kw)
            _same_result(ref, got)


def test_canonical_widths_make_the_weights_chunk_invariant():
    """`_canon_width`: the padded width a row is solved at is one of 8, 12, 16, 24, ...,
    at least its own; with it a row's arithmetic does not depend on the chunk it lands
    in: the weights of a build in tiny chunks are the default build's, bit for bit, in
    dimensions 0 and 1 (and equal to rounding above)."""
    w = np.arange(1, 400)
    c = AG._canon_width(w)
    assert np.all(c >= np.maximum(w, 8)) and np.all(np.diff(c) >= 0)
    allowed = set()
    for k in range(12):
        allowed |= {8 * 2 ** k, 12 * 2 ** k}
    assert set(c.tolist()) <= allowed
    P, r, pw = _weighted_cloud(seed=11, n=80, m=3)
    kw = dict(power=pw, max_dim=3, max_simplices=None, return_detail=True, witnesses=False,
              build_complex=False)
    a = AG.alpha_complex_dual(P, r * 1.3, **kw)
    b = AG.alpha_complex_dual(P, r * 1.3, mem_budget=1 << 16, **kw)
    for d in a.arrays:
        assert np.array_equal(a.arrays[d][0], b.arrays[d][0])
        if d <= 1:
            assert np.array_equal(a.arrays[d][1], b.arrays[d][1]), d
        else:
            np.testing.assert_allclose(a.arrays[d][1], b.arrays[d][1], rtol=1e-9, atol=1e-12)


def test_the_warm_started_exact_solver_is_the_cold_one():
    """`exact_decide(warm=...)` (the float solver's support as the start of the exact
    dual active set) returns the cold start's verdict and, when accepted, the same
    rational optimum — any warm list, degenerate input (ties) included."""
    rng = np.random.default_rng(0)
    n_cases = 0
    for trial in range(16):
        m, n = int(rng.integers(2, 5)), int(rng.integers(4, 9))
        P = rng.normal(size=(n + 1, m))
        if trial % 3 == 0:
            P = np.round(P * 2) / 2
        pw = None if trial % 2 else rng.normal(size=n + 1) * 0.1
        nb = list(range(1, n + 1))
        for k in (1, 2):
            for J in itertools.islice(itertools.combinations(range(n), k), 4):
                for r in (0.7, 1.5):
                    cold = AG.exact_decide(P, pw, 0, nb, list(J), r)
                    warm = [int(x) for x in rng.choice(n, size=int(rng.integers(1, n)), replace=False)]
                    w = AG.exact_decide(P, pw, 0, nb, list(J), r, warm=warm)
                    assert w["accept"] == cold["accept"]
                    assert not cold["accept"] or w["c"] == cold["c"]
                    n_cases += 1
    assert n_cases > 200


def test_membership_mode_top_down_builds_the_same_complex():
    """`weights=False` (membership only, the engine's Python reference) decides the dimensions >= 3
    by the top-down pass with look-ahead (`_top_down_known`; Lean `topDown_sound`, `pseudo_ok_from`,
    `qp_lift`): faces of accepted simplices are accepted without a QP, the look-ahead goes beyond
    `max_dim` up to the ambient dimension. Same rows as the full build on generic clouds, beyond
    `max_dim` (R^5, max_dim 3) and on degenerate grids at a tie radius and the float just below it;
    the pass did run and skipped QPs; the delta's record is the same with either setting."""
    from dualalpha import chain as CH
    rng = np.random.default_rng(5)
    g = np.array(list(itertools.product(range(3), range(3), range(3))), float)
    cases = [(rng.normal(size=(120, 3)), 0.5, 3), (rng.normal(size=(80, 5)), 1.0, 3),
             (rng.normal(size=(70, 4)), 0.9, 4), (g, np.sqrt(3) / 2, 3),
             (g, np.nextafter(np.sqrt(3) / 2, 0), 3), (g, 0.75, 3)]
    skipped = 0
    for P, r, d in cases:
        full = AG.alpha_complex_dual(P, r, max_dim=d, return_detail=True, witnesses=False, max_simplices=None)
        mem = AG.alpha_complex_dual(P, r, max_dim=d, return_detail=True, witnesses=False, max_simplices=None,
                                    weights=False)
        for k in range(d + 1):
            a = full.arrays.get(k, (np.zeros((0, k + 1), np.int64),))[0]
            b = mem.arrays.get(k, (np.zeros((0, k + 1), np.int64),))[0]
            assert np.array_equal(a, b), (P.shape, r, k)
            if k in mem.arrays:
                assert np.isnan(mem.arrays[k][1]).all()
        td = mem.stats.get("topdown")
        if td:
            skipped += sum(td["inherited"])
        prev = CH.empty_complex(d)
        dw = AG.alpha_complex_delta(P, r, prev, d, max_simplices=None)
        dm = AG.alpha_complex_delta(P, r, prev, d, max_simplices=None, weights=False)
        for k in range(d + 1):
            assert np.array_equal(dw["arrays"][k][0], dm["arrays"][k][0])
            for f in ("deleted", "kept", "inserted"):
                assert np.array_equal(dw[f][k], dm[f][k])
            for f in ("deleted_without_qp", "deleted_by_qp", "kept_tests", "insert_tests"):
                assert dw[f][k] == dm[f][k]
    assert skipped > 0
    raises(ValueError, AG.alpha_complex_dual, g, 0.75, max_dim=3, weights=False)   # witnesses on: refused


def test_well_formed_rows_are_the_lex_sorted_rows():
    """`_well_formed` (Lean `wellFormed`: strictly increasing rows, strictly lexicographic): on rows of
    distinct vertices, True exactly when `lex_sorted_rows` returns them unchanged — the delta then
    skips the sort of `previous`; a row with a repeated vertex is never well formed."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        w = int(rng.integers(1, 5))
        n = int(rng.integers(0, 12))
        a = np.array([rng.choice(7, size=w, replace=False) for _ in range(n)], np.int64).reshape(n, w)
        if rng.random() < 0.7:
            a = np.sort(a, axis=1)
        if rng.random() < 0.5:
            a = AG.lex_sorted_rows(a) if n else a
        s = AG.lex_sorted_rows(a) if n else a
        assert AG._well_formed(a) == (a.shape == s.shape and np.array_equal(a, s))
    assert not AG._well_formed(np.array([[0, 0, 1]]))
