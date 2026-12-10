"""Small stand-ins for the helpers the tests used in the larger research repository
(point-cloud generators, a reference Delaunay-Cech complex, Betti numbers over F_q, ball-cover radii)."""
from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np

from dualalpha.alpha import alpha_complex_dual
from dualalpha.simplicial import SimplicialComplex, rips_complex


def fibonacci_sphere(n: int, radius: float = 1.0, centre=(0., 0., 0.)) -> np.ndarray:
    """n nearly uniform points on the 2-sphere (a deterministic spiral)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)],
                    1) * radius + np.asarray(centre)


def _rank_mod_q(cols, q: int) -> int:
    """Rank over F_q of sparse columns {row: entry}, by lowest-pivot elimination."""
    piv = {}
    rank = 0
    for col in cols:
        c = {r: v % q for r, v in col.items() if v % q}
        while c:
            low = max(c)
            if low not in piv:
                piv[low] = c
                rank += 1
                break
            p = piv[low]
            f = (c[low] * pow(p[low], -1, q)) % q
            for r, v in p.items():
                nv = (c.get(r, 0) - f * v) % q
                if nv:
                    c[r] = nv
                else:
                    c.pop(r, None)
    return rank


def field_betti(K, q: int = 46337, max_dim=None):
    """Betti numbers over F_q (equal to the rational ones when the torsion has no factor q)."""
    top = K.dimension if max_dim is None else min(K.dimension, max_dim)
    if top < 0:
        return []
    ranks = {p: (_rank_mod_q(K.boundary_columns(p), q) if 1 <= p <= K.dimension else 0)
             for p in range(0, top + 2)}
    return [K.n_simplices(p) - ranks[p] - ranks.get(p + 1, 0) for p in range(top + 1)]


betti_numbers = field_betti


def meb_radius(P: np.ndarray) -> float:
    """Radius of the smallest ball enclosing the points (a search over supports; for the vertices of a simplex)."""
    P = np.asarray(P, dtype=np.float64)
    m = len(P)
    if m == 1 or not np.any(P != P[0]):
        return 0.0
    scale = float(np.abs(P - P.mean(0)).max())
    best = np.inf
    for k in range(2, m + 1):
        for sub in itertools.combinations(range(m), k):
            Q = P[list(sub)]
            v0 = Q[0]
            V = Q[1:] - v0
            G = V @ V.T
            if np.linalg.matrix_rank(G, tol=1e-12 * max(1.0, float(np.abs(G).max()))) < len(G):
                continue
            a = np.linalg.solve(2 * G, np.diag(G))
            c = v0 + V.T @ a
            r = float(np.linalg.norm(V.T @ a))
            if r < best and np.all(np.linalg.norm(P - c, axis=1) <= r + 1e-12 * max(r, scale)):
                best = r
    return best


def delaunay_cech_complex(points: np.ndarray, radius: float) -> SimplicialComplex:
    """Independent cross-check: Delaunay simplices (and faces) whose smallest enclosing ball has radius <= r
    (Bauer-Edelsbrunner). Needs a Delaunay triangulation (qhull), so only for low ambient dimension."""
    from scipy.spatial import Delaunay
    P = np.asarray(points, dtype=np.float64)
    n, d = P.shape
    if len(np.unique(P, axis=0)) != n:
        raise ValueError("duplicate points")
    X0 = P - P[0]
    span = float(np.abs(X0).max()) if n > 1 else 0.0
    rank = int(np.linalg.matrix_rank(X0, tol=1e-12 * span)) if span > 0 else 0
    if rank == n - 1:
        cells = [tuple(range(n))]
    elif rank < d:
        raise ValueError("the points span a lower-dimensional affine subspace")
    else:
        tri = Delaunay(P, qhull_options="QJ")
        cells = [tuple(sorted(int(v) for v in s)) for s in tri.simplices]
        if len(set(v for s in cells for v in s)) != n:
            raise ValueError("some input point is not a vertex of the Delaunay triangulation")
    keep, seen = [], set()
    for cell in cells:
        for k in range(1, len(cell) + 1):
            for face in itertools.combinations(cell, k):
                if face in seen:
                    continue
                seen.add(face)
                if meb_radius(P[list(face)]) <= float(radius):
                    keep.append(face)
    return SimplicialComplex(keep, close=False)


def build_complex(points, radius, method="alpha-dual", max_dim=None, **kw):
    if method == "alpha-dual":
        return alpha_complex_dual(points, radius, max_dim=max_dim, **kw)
    if method == "alpha":
        return delaunay_cech_complex(points, radius)
    if method == "rips":
        return rips_complex(points, 2.0 * float(radius), max_dim=max_dim)
    raise ValueError(method)


def ball_cover_args(scale: np.ndarray, t: float):
    """(radius, power) for `alpha_complex_dual` so that point i's ball has radius t * scale_i."""
    s = np.asarray(scale, dtype=np.float64)
    s_min = float(s.min())
    return float(t * s_min), (t * t) * (s * s - s_min * s_min)


S = SimpleNamespace(fibonacci_sphere=fibonacci_sphere)
CX = SimpleNamespace(delaunay_cech_complex=delaunay_cech_complex, meb_radius=meb_radius,
                     build_complex=build_complex)
