"""
Simplicial complexes, flag-complex constructions, and boundary operators.

This is the substrate layer: the complex carries no manifold hypothesis; it is a
finite abstract simplicial complex and nothing more.

Simplices are sorted tuples of vertex indices. Orientation is the increasing-index
orientation throughout, so the boundary is the usual

    d[v_0, ..., v_p] = sum_i (-1)^i [v_0, ..., ^v_i, ..., v_p].

**A complex is closed under faces, and that is checked, not assumed.** With
`close=True` every face of every given simplex is added. With `close=False` the
caller asserts the set is already closed, and the constructor VERIFIES it: a
missing face makes the boundary operator silently drop a term, d o d stops being
zero, and every homology group computed afterwards is wrong without any error. So
a set that is not closed raises instead.

**Truncation is tracked in the type.** Capping a flag complex at `max_dim` is exact
below the cap and inflates beta AT the cap, because larger cliques are left hollow
(a 120-point Rips sample of a solid torus capped at dimension 2 reports
beta_2 = 1590 against a true 0). Every complex carries `truncation_dim` and exposes
`betti_is_exact`; `max_dim=None`, the default everywhere, builds the complete
complex and makes the question moot.
"""
from __future__ import annotations

import itertools
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Simplex = Tuple[int, ...]

__all__ = ["Simplex", "SimplicialComplex", "rips_complex", "cknn_complex",
           "flag_complex", "pairwise_distances"]


def _lex_key(a: np.ndarray, base: int) -> np.ndarray:
    """One sortable key per row of an integer array with entries in [0, base), ordered
    as the rows are lexicographically: mixed radix in int64 when it fits, else the
    rows' big-endian bytes (NumPy compares void scalars bytewise). Keys made with
    the same base and width compare correctly with each other."""
    a = np.asarray(a, dtype=np.int64)
    k = a.shape[1]
    if k and base ** k <= (1 << 62):
        key = a[:, 0].copy()
        for j in range(1, k):
            key = key * base + a[:, j]
        return key
    b = np.ascontiguousarray(a.astype(">i8"))
    return b.view(np.dtype((np.void, 8 * max(k, 1)))).ravel() if k else np.zeros(len(a))


class SimplicialComplex:
    """A finite abstract simplicial complex, closed under taking faces."""

    def __init__(self, simplices: Iterable[Simplex], close: bool = True,
                 truncation_dim: Optional[int] = None):
        self.truncation_dim = truncation_dim
        collected = set()
        for s in simplices:
            s = tuple(sorted(set(int(v) for v in s)))
            if not s:
                continue
            if close:
                for k in range(1, len(s) + 1):
                    collected.update(itertools.combinations(s, k))
            else:
                collected.add(s)
        if not close:
            for s in collected:
                if len(s) > 1:
                    for i in range(len(s)):
                        f = s[:i] + s[i + 1:]
                        if f not in collected:
                            raise ValueError(
                                f"not closed under faces: {s} is present but its face "
                                f"{f} is not. Pass close=True to add faces, or fix the "
                                f"construction that produced this set.")
        self._by_dim: Dict[int, List[Simplex]] = {}
        for s in collected:
            self._by_dim.setdefault(len(s) - 1, []).append(s)
        for d in self._by_dim:
            self._by_dim[d].sort()
        self._index: Dict[Simplex, int] = {}
        for d, lst in self._by_dim.items():
            for i, s in enumerate(lst):
                self._index[s] = i
        self._cofacets: Optional[Dict[Simplex, List[Simplex]]] = None

    @classmethod
    def from_sorted_arrays(cls, arrays: Dict[int, np.ndarray],
                           truncation_dim: Optional[int] = None) -> "SimplicialComplex":
        """The complex whose d-simplices are the rows of `arrays[d]` ((n_d, d + 1)
        integer arrays, each row strictly increasing, rows distinct and sorted
        lexicographically — what the batched alpha builder produces). The same object
        `SimplicialComplex(simplices, close=False)` builds, and the same closure check
        (a missing face raises the same ValueError), done on arrays: ~10x faster at
        1e6 simplices, where the constructor's per-simplex Python loop is seconds."""
        self = cls.__new__(cls)
        self.truncation_dim = truncation_dim
        A = {}
        for d, a in arrays.items():
            a = np.asarray(a, dtype=np.int64).reshape(-1, int(d) + 1)
            if len(a):
                A[int(d)] = a
        base = max((int(a.max()) for a in A.values()), default=0) + 1
        if any(int(a.min()) < 0 for a in A.values()):
            raise ValueError("vertex labels must be non-negative")
        for d, a in A.items():
            if d and not (np.diff(a, axis=1) > 0).all():
                raise ValueError(f"dimension {d}: a row is not strictly increasing")
            if len(a) > 1:
                ka = _lex_key(a, base)
                if ka.dtype.kind == "V":
                    ordered = (np.array_equal(np.sort(ka, kind="stable"), ka)
                               and len(np.unique(ka)) == len(ka))
                else:
                    ordered = bool((ka[1:] > ka[:-1]).all())
                if not ordered:
                    raise ValueError(f"dimension {d}: rows are not distinct and sorted")
        for d, a in A.items():
            if d == 0:
                continue
            lower = A.get(d - 1)
            ref = _lex_key(lower, base) if lower is not None else None
            for i in range(d + 1):
                f = np.delete(a, i, axis=1)
                if ref is None:
                    ok = np.zeros(len(a), dtype=bool)
                else:
                    fk = _lex_key(f, base)
                    pos = np.clip(np.searchsorted(ref, fk), 0, len(ref) - 1)
                    ok = ref[pos] == fk
                if not ok.all():
                    j = int(np.flatnonzero(~ok)[0])
                    s, face = tuple(a[j].tolist()), tuple(f[j].tolist())
                    raise ValueError(
                        f"not closed under faces: {s} is present but its face "
                        f"{face} is not. Pass close=True to add faces, or fix the "
                        f"construction that produced this set.")
        self._by_dim = {d: list(map(tuple, A[d].tolist())) for d in sorted(A)}
        self._index = {}
        for d, lst in self._by_dim.items():
            self._index.update(zip(lst, range(len(lst))))
        self._cofacets = None
        return self

    # ------------------------------------------------------------------ basics
    @property
    def dimension(self) -> int:
        return max(self._by_dim) if self._by_dim else -1

    def simplices(self, dim: Optional[int] = None) -> List[Simplex]:
        if dim is None:
            out: List[Simplex] = []
            for d in sorted(self._by_dim):
                out.extend(self._by_dim[d])
            return out
        return list(self._by_dim.get(dim, []))

    def n_simplices(self, dim: int) -> int:
        return len(self._by_dim.get(dim, ()))

    def vertices(self) -> List[int]:
        return [v for (v,) in self._by_dim.get(0, [])]

    def index(self, s: Simplex) -> int:
        """Position of `s` inside `simplices(len(s) - 1)`."""
        return self._index[tuple(sorted(s))]

    def __contains__(self, s) -> bool:
        return tuple(sorted(s)) in self._index

    def __len__(self) -> int:
        return len(self._index)

    def __repr__(self) -> str:
        return f"SimplicialComplex(f-vector={self.size_vector()})"

    def size_vector(self) -> List[int]:
        return [len(self._by_dim.get(d, [])) for d in range(self.dimension + 1)]

    @property
    def betti_is_exact(self) -> bool:
        """True when every Betti number of this complex is one of the object it was
        built from. A complex capped at `d` is exact below d always (H_p depends
        only on the (p+1)-skeleton), and at d too when it never reached d."""
        return self.truncation_dim is None or self.dimension < self.truncation_dim

    def exact_betti_dimensions(self) -> range:
        """The range of p for which beta_p of this complex is not an artifact."""
        top = self.dimension
        return range(top + 1) if self.betti_is_exact else range(top)

    def euler_characteristic(self) -> int:
        return sum((-1) ** d * n for d, n in enumerate(self.size_vector()))

    # ------------------------------------------------------------ incidences
    @staticmethod
    def facets_of(s: Simplex) -> List[Simplex]:
        """Codimension-1 faces (all of them are in K, since K is closed)."""
        s = tuple(sorted(s))
        if len(s) <= 1:
            return []
        return [s[:i] + s[i + 1:] for i in range(len(s))]

    def _build_cofacets(self) -> Dict[Simplex, List[Simplex]]:
        cof: Dict[Simplex, List[Simplex]] = {s: [] for s in self._index}
        for d in sorted(self._by_dim):
            if d == 0:
                continue
            for t in self._by_dim[d]:
                for i in range(len(t)):
                    cof[t[:i] + t[i + 1:]].append(t)
        return cof

    def cofacets_of(self, s: Simplex) -> List[Simplex]:
        """Codimension-1 cofaces present in the complex."""
        if self._cofacets is None:
            self._cofacets = self._build_cofacets()
        return list(self._cofacets.get(tuple(sorted(s)), ()))

    @staticmethod
    def incidence(coface: Simplex, face: Simplex) -> int:
        """The number [coface : face] in {-1, 0, +1}."""
        coface = tuple(sorted(coface))
        face = tuple(sorted(face))
        if len(coface) != len(face) + 1:
            return 0
        missing = set(coface) - set(face)
        if len(missing) != 1 or not set(face) < set(coface):
            return 0
        v = missing.pop()
        return (-1) ** coface.index(v)

    # -------------------------------------------------------------- boundaries
    def boundary_columns(self, p: int) -> List[Dict[int, int]]:
        """d_p as sparse columns: one {row: coefficient} dict per p-simplex, rows
        indexing `simplices(p - 1)`. The form every exact computation here uses."""
        if p <= 0:
            return [dict() for _ in self._by_dim.get(p, [])] if p == 0 else []
        rows = {s: i for i, s in enumerate(self._by_dim.get(p - 1, []))}
        out = []
        for s in self._by_dim.get(p, []):
            col = {}
            for i in range(len(s)):
                col[rows[s[:i] + s[i + 1:]]] = -1 if i % 2 else 1
            out.append(col)
        return out

    def boundary_matrix(self, p: int) -> List[List[int]]:
        """d_p : C_p -> C_{p-1} as a DENSE list of lists (rows = (p-1)-simplices,
        cols = p-simplices). Quadratic memory: for small complexes and tests only;
        everything that has to scale uses `boundary_columns`."""
        cols = self.boundary_columns(p) if p >= 1 else []
        n_rows = len(self._by_dim.get(p - 1, []))
        M = [[0] * len(cols) for _ in range(n_rows)]
        for j, col in enumerate(cols):
            for i, c in col.items():
                M[i][j] = c
        return M

    # ------------------------------------------------------- stars and links
    def star(self, sigma: Simplex) -> List[Simplex]:
        """Every simplex containing `sigma` (the closed star's top part)."""
        s = set(sigma)
        return [t for t in self._index if s <= set(t)]

    def link(self, sigma: Simplex) -> "SimplicialComplex":
        """lk(sigma) = { tau in K : tau and sigma disjoint, tau u sigma in K }."""
        sigma = tuple(sorted(sigma))
        if sigma not in self._index:
            raise KeyError(f"{sigma} is not a simplex of this complex")
        return SimplicialComplex(links_of(self, [sigma])[sigma], close=False)

    # ------------------------------------------------------------- operations
    def quotient_vertices(self, groups: Iterable[Iterable[int]]
                          ) -> Tuple["SimplicialComplex", Dict[int, int]]:
        """Identify each group of vertices to one vertex; returns the image complex.

        The image of a simplicial complex under a vertex map is closed under faces
        (the image of a face is a face of the image). Simplices whose image repeats a
        vertex drop in dimension. NOTE: the image complex is not the topological
        quotient |K|/~ in general — it is the simplicial image, which is what a
        vertex identification produces combinatorially.
        """
        parent: Dict[int, int] = {}

        def find(x: int) -> int:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        for group in groups:
            g = [int(v) for v in group]
            for v in g[1:]:
                union(g[0], v)

        image = set()
        for s in self.simplices():
            image.add(tuple(sorted({find(v) for v in s})))
        verts = sorted({v for s in image for v in s})
        remap = {v: i for i, v in enumerate(verts)}
        out = [tuple(sorted(remap[v] for v in s)) for s in image]
        K = SimplicialComplex(out, close=False, truncation_dim=self.truncation_dim)
        vertex_map = {v: remap[find(v)] for (v,) in self.simplices(0)}
        return K, vertex_map

    def relabel(self) -> Tuple["SimplicialComplex", Dict[int, int]]:
        """Renumber vertices to 0..n-1 (subcomplexes keep the parent's labels)."""
        verts = sorted(v for (v,) in self.simplices(0))
        remap = {v: i for i, v in enumerate(verts)}
        out = [tuple(sorted(remap[v] for v in s)) for s in self.simplices()]
        return SimplicialComplex(out, close=False,
                                 truncation_dim=self.truncation_dim), remap

    def induced_subcomplex(self, vertices: Iterable[int]) -> "SimplicialComplex":
        """Full subcomplex on a vertex subset: every simplex all of whose vertices lie in it."""
        keep = set(int(v) for v in vertices)
        return SimplicialComplex([s for s in self.simplices() if set(s) <= keep],
                                 close=False, truncation_dim=self.truncation_dim)

    def skeleton(self, dim: int) -> "SimplicialComplex":
        """The `dim`-skeleton (exact for H_p with p < dim, and for pi_1 at dim 2)."""
        return SimplicialComplex([s for s in self.simplices() if len(s) - 1 <= dim],
                                 close=False, truncation_dim=self.truncation_dim)


def links_of(K: SimplicialComplex, sigmas: Iterable[Simplex]) -> Dict[Simplex, List[Simplex]]:
    """The link of every simplex in `sigmas`, in ONE pass over K.

    Every simplex t of K containing sigma contributes t - sigma to lk(sigma), and
    nothing else does. Grouping by that rule costs sum over t of the number of
    requested faces of t — rather than |K| per link, which is what building each
    link separately costs and what makes a check on every vertex quadratic.
    Returns {sigma: [simplices of lk(sigma)]}; an empty list is the empty link
    (sigma is maximal).
    """
    wanted = {tuple(sorted(s)) for s in sigmas}
    by_len: Dict[int, set] = {}
    for s in wanted:
        by_len.setdefault(len(s), set()).add(s)
    out: Dict[Simplex, List[Simplex]] = {s: [] for s in wanted}
    for t in K.simplices():
        lt = len(t)
        for k, group in by_len.items():
            if k >= lt:
                continue
            if len(group) * 4 < _n_choose(lt, k):
                for s in group:
                    if set(s) <= set(t):
                        out[s].append(tuple(v for v in t if v not in s))
            else:
                for s in itertools.combinations(t, k):
                    if s in group:
                        out[s].append(tuple(v for v in t if v not in s))
    return out


def _n_choose(n: int, k: int) -> int:
    from math import comb
    return comb(n, k)


# --------------------------------------------------------------------------- #
# flag complexes from point clouds
# --------------------------------------------------------------------------- #

def flag_complex(adjacency: Sequence[Iterable[int]],
                 max_dim: Optional[int] = None) -> SimplicialComplex:
    """The clique complex of a graph. With `max_dim=None` (the default) it is
    complete: every clique becomes a simplex. Capping is opt-in and recorded in
    `truncation_dim` (exact below the cap, inflated at it).
    """
    n = len(adjacency)
    adj = [set(int(j) for j in nbrs if int(j) != i) for i, nbrs in enumerate(adjacency)]
    for i in range(n):  # symmetrize defensively
        for j in adj[i]:
            adj[j].add(i)

    simplices: List[Simplex] = [(i,) for i in range(n)]
    current: List[Simplex] = [(i,) for i in range(n)]
    level = 0
    while max_dim is None or level < max_dim:
        nxt: List[Simplex] = []
        for clique in current:
            common = set.intersection(*(adj[v] for v in clique))
            for w in common:
                if w > clique[-1]:
                    nxt.append(clique + (w,))
        if not nxt:
            break
        simplices.extend(nxt)
        current = nxt
        level += 1
    return SimplicialComplex(simplices, close=False, truncation_dim=max_dim)


def pairwise_distances(points: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix in float64, without the (n, n, d) broadcast that
    a difference-of-arrays implementation allocates (6 GB at n = 2000, d = 192)."""
    from scipy.spatial.distance import cdist
    P = np.asarray(points, dtype=np.float64)
    return cdist(P, P)


def rips_complex(points: np.ndarray, eps: float,
                 max_dim: Optional[int] = None) -> SimplicialComplex:
    """Vietoris-Rips complex at scale `eps`, DIAMETER convention: a set of points is
    a simplex iff all its pairwise distances are <= eps. Complete unless capped."""
    D = pairwise_distances(points)
    n = len(D)
    adj = [np.flatnonzero((D[i] <= eps) & (np.arange(n) != i)).tolist() for i in range(n)]
    return flag_complex(adj, max_dim=max_dim)


def cknn_complex(points: np.ndarray, k: int = 5, delta: float = 1.0,
                 max_dim: Optional[int] = None) -> SimplicialComplex:
    """Continuous k-nearest-neighbour complex (Berry & Sauer): i ~ j iff
    d(i,j) < delta * sqrt(d_k(i) d_k(j)), d_k the distance to the k-th nearest
    neighbour. Density-adaptive; the clique complex of that graph."""
    D = pairwise_distances(points)
    n = len(D)
    if k >= n:
        raise ValueError(f"k={k} must be smaller than the number of points ({n})")
    dk = np.sort(D, axis=1)[:, k]  # column 0 is the point itself
    thresh = delta * np.sqrt(np.outer(dk, dk))
    A = (D < thresh) & ~np.eye(n, dtype=bool)
    adj = [np.flatnonzero(A[i]).tolist() for i in range(n)]
    return flag_complex(adj, max_dim=max_dim)
