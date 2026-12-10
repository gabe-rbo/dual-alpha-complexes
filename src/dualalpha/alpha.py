"""
The alpha complex without the Delaunay triangulation — the canonical complex.

`construct.delaunay_cech_complex` is correct and is kept as a cross-check. It is
also the wrong shape for this project: it calls `scipy.spatial.Delaunay` on the
whole point set and then filters, and the full Delaunay complex has on the order
of N^ceil(m/2) simplices, so it stops at ambient dimension <~ 6. Phase 1 measured
the classes this project cares about at n ~ 4-13 (`open_questions.md` R6) inside
R^192, and a p-cycle at p >= 2 is exactly what a Rips complex fails to resolve at
a realistic point budget.

**Correctness, independently checked.** On points in general position this
module's complex is identical, simplex for simplex, to CGAL's exact alpha complex
(gudhi `AlphaComplex(precision="exact")`) in R^2 ... R^5, at every radius — also
at radii thousands of times the diameter and on points within 1e-6 of a plane in
a wider space, where every simplex above the plane's dimension is flat
(`tests/test_alpha.py`). On degenerate input (grids, co-spherical points) it is
the NERVE of the radius-restricted Voronoi cells — which may have simplices above
the ambient dimension (the 8 corners of a cube share a witness) — and by the nerve
lemma it is homotopy equivalent to the union of the balls for every point set,
degenerate or not; its Betti numbers match CGAL's and the Delaunay-Cech
complex's there.

**Exactness: floating point where it has a margin, rational arithmetic where it
does not.** Every verdict of the float64 solver is kept only if it clears a
margin measured against the size of the terms it was computed from (before they
cancel): a witness not within 1e-9 of the radius, no point outside sigma within
1e-9 of being as close as sigma's vertices, a well-conditioned solve, and no
rank decision. Everything else — ties, radii at an alpha value, flat or
degenerate simplices, and whatever the active set could not resolve — is decided
by `exact_decide`: the same dual active set in exact rational arithmetic on the
input's floats taken at face value, which is what CGAL's exact predicates do for
Delaunay. On generic input a handful of candidates in thousands take that path;
on a grid or a co-spherical sample most do. Lower-bound rejections are exempt:
the dual objective bounds c* at ANY dual-feasible point, and is only compared
after its own evaluation error has been cleared.

Carlsson & Carlsson (arXiv:2310.00536, `related-work/AlphaComplex Dual Active
Set.pdf`) remove the Delaunay step. Their observation: whether a given simplex
sigma is in Alpha(S, r) is a small convex quadratic program — "is there a point
equidistant (in power) from sigma's vertices, no closer to any other point, and
within r of them?" — and it is cheaper to attack that QP through its Lagrangian
DUAL (their eq. 10) than through the primal, for two reasons that matter here:

  * any dual-feasible lambda gives a LOWER BOUND on the primal optimum, so the
    solver can stop the instant the bound passes the cutoff. It rules simplices
    out rather than confirming them in, and ruling out is the common case;
  * lambda = 0 is always dual feasible, so there is no warm-start cost.

And the property that makes it the right target for this project specifically
(their §4.4): "in dual programming the high dimensionality of the ambient space
is not a direct factor, as the input is a function only of respective dot
products." The QP sees the Gram matrix B, never the coordinates. The only step
that touches m at all is forming B, once per vertex per dimension. That is a
categorically different cost structure from Delaunay, and it is why this can be
pointed at a 192-wide TabPFN layer without first certifying a reduction.

**Why a GPU.** The paper's own reference implementation is sequential MAPLE, and
they say so: "the main loop of Algorithm 1 can be done in full parallel, we have
not used any parallelism in our computations." The parallel structure is not
generic. For a FIXED vertex x, every candidate simplex containing x shares the
same B and U and differs only in which neighbours are equality- rather than
inequality-constrained. That is one quadratic form and many active sets — many
small QPs with a shared Hessian, which is a batched `linalg.solve`, not a thread
pool. Since 19 Nov 2026 the batch is every candidate of a DIMENSION, across all
vertices, each row carrying its vertex's Gram block and parameters (see "THE
BATCHED PIPELINE" at the end of this module); the per-vertex implementation it
replaced is kept as `method="reference"`.

WHAT THIS BUILDS, AND HOW IT DIFFERS FROM `alpha_complex`
---------------------------------------------------------
These are two different complexes and it would be a mistake to expect them to
agree simplex for simplex.

  * `construct.delaunay_cech_complex(P, r)` keeps a Delaunay simplex when the
    smallest ball ENCLOSING its vertices has radius <= r. That is the
    **Delaunay-Cech** complex.
  * this module keeps sigma when the restricted Voronoi face V_sigma(r) is
    nonempty — the nerve of the radius-restricted Voronoi diagram. That is the
    **alpha complex** proper (Edelsbrunner), the object the paper computes.

The enclosing ball's centre need not lie in V_sigma, so the alpha value is never
smaller than the enclosing radius, and therefore

    Alpha(S, r)  subset of  Delaunay-Cech(S, r)  subset of  Cech(S, r)

with all three homotopy equivalent to the union of the r-balls (Bauer &
Edelsbrunner). So the correct cross-check between the two implementations is
**containment plus equal Betti numbers**, not equal simplex sets — and the alpha
complex being the smaller of the two is the point, not a discrepancy.
`tests/test_alpha.py` checks the containment in that direction and would fail
if it ever inverted.

THE MATHEMATICS, IN THE PAPER'S NOTATION
----------------------------------------
Weighted setting: points S in R^m, power p: S -> R, cutoff a1. The unweighted
alpha complex at radius r is p = 0, a1 = r^2. For a vertex x with neighbours
x_1..x_n in the Cech graph, write

    B_{i,j} = (x_i - x)^T (x_j - x)          (Gram matrix, m enters only here)
    U_i     = (p(x_i) - p(x) - |x_i - x|^2) / 2
    c1      = (a1 + p(x)) / 2

For sigma = [x, x_{j_1}, ..., x_{j_k}] let J = {j_1..j_k}. The dual program is

    maximise  -1/2 lambda^T B lambda + U^T lambda   over lambda in R^n
    s.t.      lambda_i >= 0 for i not in J          (lambda_J free)

Its optimum c* satisfies: sigma is in Alpha iff c* <= c1, with weight
w(sigma) = 2c* - p(x) and witness Phi(sigma) = x - sum_i lambda*_i (x_i - x)
(their eq. 12, the KKT conditions). The primal is the projection of x onto
{y : (x_i-x).y = V_i for i in J, <= V_i otherwise}, and c* = |y* - x|^2 / 2.

THREE TRAPS, AND WHAT IS DONE ABOUT THEM
-----------------------------------------
**1. B_JJ is singular exactly when sigma is degenerate.** B_JJ is the Gram matrix
of {x_j - x}; it drops rank precisely when those vectors are linearly dependent,
i.e. when sigma's vertices are affinely dependent. Then the equidistant set is
either empty (generic: no circumcentre exists, sigma is not a simplex of Alpha at
any radius) or a positive-dimensional affine subspace. A ridge term would paper
over the difference and silently invent a simplex. Instead the equality phase
goes through a symmetric eigendecomposition, and rank deficiency is met with an
explicit CONSISTENCY test: U_J must lie in the range of B_JJ. If it does not, the
simplex is rejected as having no witness — which is the true answer, not a
numerical accident. If it does, the minimum-norm solution is used.

**2. float32 cannot decide this, and MPS cannot run it.** Two separate facts that
happen to point the same way.

float32 first: the accept/reject test compares two squared lengths that can be
arbitrarily close, so a float32 verdict on a borderline simplex is exactly the
`det J` mistake of `open_questions.md` R10 — an answer below the arithmetic's
resolution. float32 is therefore allowed exactly ONE verdict of its own,
rejection on the dual lower bound widened by a margin (sound, because that bound
is monotone); every acceptance and every infeasibility claim is re-decided in
float64 on the CPU, from the ORIGINAL coordinates, since upcasting a float32 Gram
matrix buys nothing.

Then MPS: it has no float64 — Metal has no `double` at all (Metal Shading Language
spec, section 2.1), so on Apple GPUs this is permanent, not a torch version gap.
Torch before 2.14 also had no MPS `aten::_linalg_eigh` (found the hard way, on
Gabriel's machine); 2.14 has a float32 one. So `alpha_complex_dual` splits the
work: the Cech graph (a matmul and a band of direct differences, genuinely
parallel, its tests rigorous bounds in any precision) runs on MPS, and the QP runs
on the CPU in float64. `qp_device="mps"` puts the float32 screen on the GPU and
returns the identical complex, but slower — see the policy in `alpha_complex_dual`.
The screen is worth 10-30% of the candidates of a TabPFN class cloud in R^192 (it
follows the intrinsic dimension and `max_dim`, not the ambient one: 55-65% in R^3,
8% in R^5 uncapped), and everything it cannot reject goes to the CPU regardless.
CUDA has float64 and keeps both halves. `_eigh` still guards the call, so an
unimplemented op degrades to a slowdown rather than a crash.

**3. The candidate set has to be the lazy one.** At dimension k the candidates
are (Lazy_{k-1}(X))_k — the k-simplices ALL of whose (k-1)-faces are already
accepted (their Definition 2, step 1(c)). Enumerating k-subsets of a vertex's
neighbourhood instead is what makes the naive method exponential in the
neighbourhood size; the lazy set is what keeps the growth tied to the size of the
output. Each candidate is generated exactly once, from its own facet-minus-the-
largest-vertex, and tested at its SMALLEST vertex ("noting that we are only
considering simplices x <= x_{j_1} <= ... <= x_{j_k}, as the other orders have
already been encountered").

WHAT THIS IS FOR
----------------
`invariants.linking.simplicial_linking` computes the linking number of simplicial
p- and q-cycles whenever p + q = m - 1, and `invariants.pcycles` extracts the
cycles from a complex that resolves H_p. This module builds that complex.
"""
from __future__ import annotations

import itertools
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .simplicial import SimplicialComplex

Simplex = Tuple[int, ...]

__all__ = ["alpha_complex_dual", "AlphaResult", "resolve_device", "kkt_report",
           "primal_is_feasible", "exact_decide", "AlphaUndecided", "AlphaBudgetExceeded"]


# --------------------------------------------------------------- device

def resolve_device(device: "str | torch.device | None" = None) -> torch.device:
    """CUDA -> Apple Silicon MPS -> CPU. (The complex does not depend on TabPFN, so
    this does not import the TabPFN handle.)"""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def _working_dtype(device: torch.device, dtype=None) -> torch.dtype:
    """float64 wherever it exists; float32 only on MPS, which has no float64."""
    if dtype is not None:
        return dtype
    return torch.float32 if device.type == "mps" else torch.float64


# --------------------------------------------------------------- result

class AlphaResult:
    """The complex, plus everything the QP produced on the way to it.

    `weight` (w(sigma), a SQUARED radius) and `witness` are dicts keyed by simplex,
    as they always were. The batched builder produces arrays instead, kept in
    `arrays` ({d: (simplices (n_d, d + 1) int64, rows sorted lexicographically,
    weights (n_d,) float64)}) and `witness_arrays` ({d: (n_d, m)}); the dicts are
    built from them on first access (a 1e6-simplex complex costs ~1 s of tuples
    that `local_alpha` and the filtrations never need). Same keys, same values."""

    def __init__(self, complex: Optional[SimplicialComplex] = None,
                 weight: Optional[Dict[Simplex, float]] = None,
                 witness: Optional[Dict[Simplex, np.ndarray]] = None,
                 device: str = "cpu", dtype: str = "float64", stats: Optional[dict] = None,
                 arrays: Optional[dict] = None, witness_arrays: Optional[dict] = None):
        self.complex = complex
        self._weight = weight
        self._witness = witness
        self.device = device
        self.dtype = dtype
        self.stats = {} if stats is None else stats
        self.arrays = arrays
        self.witness_arrays = witness_arrays

    @property
    def weight(self) -> Dict[Simplex, float]:
        if self._weight is None:
            self._weight = {}
            for d in sorted(self.arrays or {}):
                S, w = self.arrays[d]
                self._weight.update(zip(map(tuple, S.tolist()), w.tolist()))
        return self._weight

    @weight.setter
    def weight(self, value):
        self._weight = value

    @property
    def witness(self) -> Dict[Simplex, np.ndarray]:
        if self._witness is None:
            self._witness = {}
            for d in sorted(self.witness_arrays or {}):
                S = self.arrays[d][0]
                self._witness.update(zip(map(tuple, S.tolist()), list(self.witness_arrays[d])))
        return self._witness

    @witness.setter
    def witness(self, value):
        self._witness = value

    def __repr__(self) -> str:
        return (f"AlphaResult(complex={self.complex!r}, device={self.device!r}, "
                f"dtype={self.dtype!r}, sizes={self.stats.get('dim_sizes')})")

    def __str__(self) -> str:
        s = self.stats
        return (f"Alpha complex on {s.get('n_points', '?')} points in R^{s.get('m', '?')}, "
                f"radius {s.get('radius', float('nan')):.4g}\n"
                f"  sizes      {s.get('dim_sizes', [])}\n"
                f"  device     {self.device} / {self.dtype}\n"
                f"  candidates {s.get('n_candidates', 0)} tested, "
                f"{s.get('n_accepted', 0)} accepted\n"
                f"  resolved   {s.get('n_equality_only', 0)} by the equality phase, "
                f"{s.get('n_active_set', 0)} needed the active set, "
                f"{s.get('n_exact_fallback', 0)} went to the float64 CPU authority, "
                f"{s.get('n_exact_rational', 0)} were decided in exact rational arithmetic")


# ------------------------------------------------------- the Cech graph

def _round_up(x: np.ndarray, np_dt) -> np.ndarray:
    """`x` (float64) in the dtype `np_dt`, every entry rounded UP, never below x."""
    x = np.asarray(x, dtype=np.float64)
    y = x.astype(np_dt)
    low = y.astype(np.float64) < x
    y[low] = np.nextafter(y[low], np_dt(np.inf))
    return y


def _cech_graph(P: np.ndarray, a1: float, power: np.ndarray, device: torch.device,
                dtype: torch.dtype, budget: int = 1 << 23, csr: bool = False) -> List[np.ndarray]:
    """Adjacency lists of Skel_1(Cech(S, p, a1)), the ball cover's intersection graph
    — or a SUPERSET of it, never a subset, on any device and in any precision.

    U_x is the ball of radius sqrt(a1 + p(x)) about x, empty when a1 + p(x) < 0, so
    x ~ y iff |x - y| <= rad(x) + rad(y). `P` and `power` are the float64 input as
    the builder scaled it. Only one direction of error is harmless. A neighbour
    wrongly let in costs a redundant constraint (its bisector cannot cut a ball it
    does not reach) and candidates the QP rejects. A neighbour wrongly left out
    takes its Voronoi constraint with it, and nothing downstream can recover that:
    the QP, the float64 authority and `exact_decide` all work inside adj[x], so the
    result has simplices missing AND spurious ones (witnesses closer to the lost
    point), each certified exactly — relative to the wrong constraint set.

    THE BUG THAT WAS HERE (fixed 27 Oct 2026). The old graph was `torch.cdist`
    against the threshold widened by 1e-5 (float32) or 1e-12 (float64). Above 25
    rows cdist uses |x|^2 + |y|^2 - 2 x.y, whose error is eps |x|^2, not eps d^2,
    and TabPFN activations sit 1e3-1e7 radii from the origin. Swept over every
    class cloud in `metric_adjusted/` against an exact oracle: on MPS (float32) the
    graph lost 49.8% of the true edges at layer 1 and thousands at layers 3-4, and
    the complexes came out with wrong Betti numbers; in float64 it lost 5029 edges
    on the layer-1 clouds ~1e7 radii out (some 3% inside the threshold), and edges
    at ties. So every test here is a rigorous bound pushed toward inclusion, not a
    tolerance (u = unit roundoff, gamma_k = k u / (1 - k u)):

      * the cloud is centred on the host in float64, scaled by a power of two so
        that |y|^2 cannot overflow, and cast to `dtype`; how far each point moved,
        e_i, is MEASURED — the cast's residual is exact in float64 — plus u64
        |x_i - c| for the centring, so the bound holds for input of any
        precision, not only float32-representable input;
      * the Gram form, on the centred points, rules out the pairs past its error
        gamma_{m+4} (|y_i| + |y_j|)^2, doubled (Higham's dot-product bound with
        Cauchy-Schwarz), and takes the pairs inside it — taking needs no proof;
      * the band between is tested by direct differences, sum_k (y_ik - y_jk)^2:
        non-negative terms, so the relative error is gamma_{m+3} in any summation
        order, against (R_i + e_i + R_j + e_j)^2 with R and the products rounded
        up. No sqrt or pow is taken on the device (Metal compiles with fast math),
        and every comparison is written so that a NaN lets the pair in.

    The Gram form is evaluated in float64 everywhere but on MPS: CUDA's TF32 and
    oneDNN's bfloat16 "float32" matmul modes would void its bound, and no such
    mode touches float64 (the float32 values are exact in it). MPS has no such
    mode — it ignores `torch.set_float32_matmul_precision`, measured bit-identical.

    Extras lie within e_i + e_j (about u |x - c| in float32) plus ~2 gamma of the
    threshold: on TabPFN clouds 1.25e-5 relative at worst. They are harmless — the
    constraint of a point whose ball misses U_x is slack throughout U_x — and cost
    only QP time; on a float32 cloud spread over 1e9 radii they would be many.

    Where the cloud is wide against the radius (TabPFN layer 1) the Gram form
    rules little out and the band is most pairs; elsewhere it is a matmul and a
    thin band. Buffers hold about `budget` elements (at least one row of N).
    With `csr=True` the same graph comes back as (indptr, indices), int64, each
    row's neighbours sorted.
    """
    N, m = P.shape
    if N == 0:
        return (np.zeros(1, np.int64), np.zeros(0, np.int64)) if csr else []
    np_dt = {torch.float32: np.float32, torch.float64: np.float64}[dtype]
    u = torch.finfo(dtype).eps / 2
    tiny = torch.finfo(dtype).tiny
    u64, sub64 = 2.0 ** -53, 2.0 ** -1074
    # radii, each >= the exact one: a1 = (radius / scale)^2 and a1 + p(x) were rounded
    s2 = a1 + power + 4 * u64 * (abs(a1) + np.abs(power))
    alive = s2 >= 0
    R = np.sqrt(np.clip(s2, 0.0, None)) * (1 + 4 * u64)
    # centred on the bounding box's midpoint (a mean can overflow), then scaled by
    # 2^-k so that every |y| <= 2^60 (float32) / 2^480 (float64): beyond that |y|^2
    # overflows and the Gram value is inf - inf. 2^-k is exact but for underflow
    # into subnormals, which sub64 covers; tiny covers MPS flushing them to zero.
    Q = P - (0.5 * P.min(axis=0) + 0.5 * P.max(axis=0))
    if not np.isfinite(Q).all():
        raise ValueError("the points span more than the float64 range")
    top = float(np.abs(Q).max()) * np.sqrt(m) if m else 0.0
    k = max(0, int(np.frexp(top)[1]) - (60 if dtype == torch.float32 else 480))
    Q, R = np.ldexp(Q, -k), np.ldexp(R, -k) + sub64
    Y = Q.astype(np_dt)
    Y64 = Y.astype(np.float64)
    grow = 1 + 2 * (m + 2) * u64                       # a float64 norm's own error
    e = ((np.linalg.norm(Q - Y64, axis=1) + 2 * u64 * np.linalg.norm(Q, axis=1)) * grow
         + np.sqrt(m) * (sub64 + tiny))
    Rt = torch.as_tensor(_round_up((R + e) * (1 + 4 * u64), np_dt), device=device)
    nu = torch.as_tensor(_round_up(np.linalg.norm(Y64, axis=1) * grow, np_dt), device=device)
    live = torch.as_tensor(alive, device=device)
    g_dir = (m + 3) * u / (1 - (m + 3) * u)
    g_gram = 2 * (m + 4) * u / (1 - (m + 4) * u)
    # kap covers g_dir and the up-to-five roundings of the threshold itself;
    # eta, terms that underflowed (or were flushed to zero) on the way
    kap = 1 + 2 * g_dir + 16 * u
    eta = 8 * (m + 4) * tiny

    Yt = torch.as_tensor(Y, device=device)
    Yg = Yt if device.type == "mps" else Yt.to(torch.float64)    # see the docstring
    n2 = (Yg * Yg).sum(1)
    pairs = max(1, budget // max(m, 1))
    out_i: List[np.ndarray] = []
    out_j: List[np.ndarray] = []

    def take(i, j):
        out_i.append(i.cpu().numpy())
        out_j.append(j.cpu().numpy())

    # each unordered pair once (j > i), so the result is symmetric by construction
    s = 0
    while s < N:
        t = min(N, s + max(1, budget // (N - s)))
        w = Rt[s:t, None] + Rt[None, s:]
        z = nu[s:t, None] + nu[None, s:]
        gram = n2[s:t, None] + n2[None, s:] - 2.0 * (Yg[s:t] @ Yg[s:].T)
        w2 = w * w
        z2 = g_gram * (z * z)
        pair = (live[s:t, None] & live[None, s:]
                & (torch.arange(s, N, device=device)[None, :]
                   > torch.arange(s, t, device=device)[:, None]))
        # out: past the Gram form's error bound, never an edge. in: inside it by
        # the same bound — taking those needs no proof (a superset is safe) and
        # they are edges anyway. The band between goes to direct differences.
        hi = ~(gram > (w2 * kap + z2) * (1 + 8 * u) + eta)
        sure = gram <= w2 - z2
        ij = torch.nonzero(pair & sure)
        take(ij[:, 0] + s, ij[:, 1] + s)
        band = torch.nonzero(pair & hi & ~sure)
        del w, z, gram, w2, z2, pair, hi, sure, ij
        for q in range(0, band.shape[0], pairs):
            i = band[q:q + pairs, 0] + s
            j = band[q:q + pairs, 1] + s
            d = Yt[i] - Yt[j]
            w = Rt[i] + Rt[j]
            keep = ~((d * d).sum(1) > w * w * kap + eta)
            take(i[keep], j[keep])
        s = t
    import scipy.sparse as sp
    a = np.concatenate(out_i) if out_i else np.zeros(0, np.int64)
    b = np.concatenate(out_j) if out_j else np.zeros(0, np.int64)
    A = sp.coo_matrix((np.ones(2 * len(a), dtype=np.int8), (np.r_[a, b], np.r_[b, a])),
                      shape=(N, N)).tocsr()
    A.sort_indices()
    ind = A.indices.astype(np.int64)
    if csr:
        return A.indptr.astype(np.int64), ind
    return [ind[A.indptr[i]:A.indptr[i + 1]] for i in range(N)]


# ------------------------------------------------ the exact CPU solver

#: Where the last batched build / delta of this process is: {"builder": "dual" | "delta", "dimension": k,
#: "accepted": simplices accepted below k, "candidates": k-candidates (or None while they are enumerated),
#: "points": N}. Set before each dimension's work, so that a caller whose build died (out of memory: there
#: is no simplex cap in the synthetic pipeline) can say how far it got. Read-only for callers.
LAST_PROGRESS: dict = {}


def _progress(builder: str, k: int, accepted: int, candidates, N: int) -> None:
    LAST_PROGRESS.clear()
    LAST_PROGRESS.update(builder=builder, dimension=int(k), accepted=int(accepted),
                         candidates=None if candidates is None else int(candidates), points=int(N))


class AlphaBudgetExceeded(RuntimeError):
    """The candidate set outgrew `max_simplices`. Almost always the radius."""


class AlphaUndecided(RuntimeError):
    """Raised instead of guessing at a simplex whose QP did not resolve (only when
    no exact solver is available to `_decide`; the builder always supplies one).

    Dropping an undecided candidate is not a conservative choice: a missing
    simplex changes homology exactly as much as a spurious one, so there is no
    safe direction to fail in. The same reason `intrinsic_dim` returns NaN rather
    than a number it cannot resolve, and `det_report` carries `sign_reliable`.
    """


def kkt_report(B: np.ndarray, U: np.ndarray, J: Sequence[int], lam: np.ndarray,
               tol: float = 1e-7) -> dict:
    """Is `lam` the optimum of max -1/2 l^T B l + U^T l, l >= 0 off J?

    A certificate check, not a re-solve — it shares no machinery with the solver
    it is used to audit. For a convex QP the KKT conditions are necessary AND
    sufficient, so the three residuals below settle the question outright:

      primal    D_J s = -U_J  and  D_i s <= -U_i   (s = -D^T lam, so B lam = -D s)
      dual      lam_i >= 0 for i not in J
      slack     lam_i (D_i s + U_i) = 0

    written throughout in terms of B and U, since D never appears in the dual.
    """
    n = len(U)
    Jset = set(int(j) for j in J)
    Ds = -(B @ lam)                                   # D s, with s = -D^T lam
    resid = Ds + U                                    # D_i s + U_i; <= 0 is feasible
    # residuals are (length x length): scale them by the problem's own magnitudes,
    # not by 1 — at a radius far above the point spacing every entry is tiny
    scale = max(float(np.abs(U).max()) if n else 0.0, float(np.abs(Ds).max()) if n else 0.0,
                1e-300)
    eq = float(np.abs(resid[list(Jset)]).max()) if Jset else 0.0
    ineq = float(max(0.0, resid.max())) if n else 0.0
    sign = float(max(0.0, -min([lam[i] for i in range(n) if i not in Jset], default=0.0)))
    slack = float(np.abs(lam * resid).max()) if n else 0.0
    ok = (eq <= tol * scale and ineq <= tol * scale
          and sign <= tol and slack <= tol * scale)
    return dict(ok=bool(ok), equality=eq, inequality=ineq, sign=sign, slack=slack,
                value=float(-0.5 * lam @ B @ lam + U @ lam), scale=scale)


def primal_is_feasible(D: np.ndarray, U: np.ndarray, J: Sequence[int]) -> bool:
    """Does any point satisfy D_J s = -U_J, D_i s <= -U_i?  By linear programming.

    Used to audit the solver's INFEASIBLE verdicts, which the KKT check cannot
    reach — an infeasible primal has no optimum to certify. `linprog` knows
    nothing about alpha complexes, which is the point.
    """
    from scipy.optimize import linprog
    Jset = sorted(set(int(j) for j in J))
    Jc = [i for i in range(len(U)) if i not in set(Jset)]
    m = D.shape[1]
    res = linprog(c=np.zeros(m), A_ub=D[Jc] if Jc else None,
                  b_ub=-U[Jc] if Jc else None,
                  A_eq=D[Jset] if Jset else None, b_eq=-U[Jset] if Jset else None,
                  bounds=[(None, None)] * m, method="highs")
    return bool(res.status == 0)


# ------------------------------------------------------ the exact solver

def _fsolve(A, b):
    """Solve A x = b exactly (square, Fractions, nonsingular) by Gauss-Jordan."""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = next(i for i in range(c, n) if M[i][c] != 0)
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
        inv = 1 / M[c][c]
        M[c] = [v * inv for v in M[c]]
        for i in range(n):
            if i != c and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * bb for a, bb in zip(M[i], M[c])]
    return [M[i][n] for i in range(n)]


def _dyadic(a: np.ndarray):
    """(ints, E) with a == ints * 2**E EXACTLY: `ints` an object array of Python
    ints of a's shape. Every finite float64 is m * 2**e with |m| < 2**53 (frexp;
    subnormals included), so one common exponent, the smallest, makes all of them
    integers at once."""
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("exact arithmetic needs finite input")
    mant, ex = np.frexp(a)
    M = (mant * 2.0 ** 53).astype(np.int64)             # exact: |mant| < 1, 53 bits
    e = ex.astype(np.int64) - 53
    nz = M != 0
    E = int(e[nz].min()) if nz.any() else 0
    sh = np.where(nz, e - E, 0)
    flat = [int(v) << int(s) for v, s in zip(M.ravel().tolist(), sh.ravel().tolist())]
    out = np.empty(len(flat), dtype=object)
    out[:] = flat
    return out.reshape(a.shape), E


def _exact_geometry(points: np.ndarray, power, x: int, nb: Sequence[int]) -> dict:
    """The QP data of vertex x in INTEGERS, for `exact_decide`.

    B, U and c1 are all multiplied by the same positive alpha = 2^(1-T), chosen so
    that B' = alpha B and U' = alpha U are integers (the float64 coordinates and
    powers are dyadic rationals, `_dyadic`). Every test the exact active set makes —
    a sign, a dependence z2 == 0, U_j against a combination of U_W, the dual
    against c1, the step lengths — is invariant under that common positive scaling
    (lambda = B^-1 U is unchanged, the residuals, z2 and the dual scale by alpha),
    so the decisions, lambda and c* / alpha are the rationals the unscaled solver
    computes. What changes is the cost: a Gram entry is one integer dot product
    instead of m Fraction products, and it is cached per column."""
    P = np.asarray(points, dtype=np.float64)
    nb = [int(v) for v in nb]
    rows = [int(x)] + nb
    Xi, E = _dyadic(P[rows])
    D = Xi[1:] - Xi[0]                                    # exact, object (n, m)
    sq = [int(v) for v in (D * D).sum(axis=1)] if D.shape[1] else [0] * len(nb)
    if power is None:
        T = 2 * E
        U = [-(s << (2 * E - T)) for s in sq]
        pw_x = 0
        pw_e = 0
    else:
        Pi, F = _dyadic(np.asarray(power, dtype=np.float64)[rows])
        T = min(2 * E, F)
        px = int(Pi[0])
        U = [((int(p) - px) << (F - T)) - (s << (2 * E - T)) for p, s in zip(Pi[1:], sq)]
        pw_x, pw_e = px, F
    # an int64 Gram when it cannot overflow: |D| < 2^b, m (2^b)^2 < 2^62
    bits = max((abs(int(v)).bit_length() for v in D.ravel()), default=0)
    D64 = None
    if 2 * bits + max(1, D.shape[1]).bit_length() < 62:
        D64 = D.astype(np.int64)
    return dict(n=len(nb), D=D, D64=D64, U=U, shift=2 * E - T + 1, T=T,
                pw_x=(pw_x, pw_e), cols={})


def _exact_col(g: dict, j: int) -> list:
    """Column j of B' (`_exact_geometry`), as Python ints, cached."""
    c = g["cols"].get(j)
    if c is None:
        if g["D64"] is not None:
            v = (g["D64"] @ g["D64"][j]).tolist()
        else:
            v = [int(t) for t in (g["D"] @ g["D"][j])] if g["D"].shape[1] else [0] * g["n"]
        s = g["shift"]
        c = [t << s for t in v]
        g["cols"][j] = c
    return c


def exact_decide(points: np.ndarray, power: Optional[np.ndarray], x: int,
                 nbrs: Sequence[int], J: Sequence[int], radius: float,
                 max_iter: Optional[int] = None, *, _geometry=None,
                 warm: Optional[Sequence[int]] = None) -> dict:
    """Is sigma = {x} u {nbrs[j] : j in J} in Alpha(points, radius)? EXACTLY.

    The algorithm of `_exact_decide_fractions` (the reference, below), step for
    step, on the integer form of the same data (`_exact_geometry`): B and U scaled
    by one positive power of two so that they are integers, the multipliers kept
    as Fractions, and the n residuals of an iteration evaluated over one common
    denominator. Every comparison has the same outcome (they are invariant under
    the scaling), so the verdict, c (in the input's units) and lambda are the same
    rationals — `tests/test_alpha.py` checks it on random, weighted and
    degenerate input. On a neighbourhood of 600 points in R^192 it was 14-19x faster
    (0.05 s against 0.6-1.0 s, measured 19 Nov 2026): the reference forms each Gram
    entry from m Fraction products and keeps at most 4096 of them, so a wide
    neighbourhood recomputed entries every iteration.

    Returns dict(accept, c, lam, reason) with c the optimum c* (or the lower bound
    that ruled sigma out) in the input's units, lam the multipliers over `nbrs`.
    """
    from fractions import Fraction as Q
    from math import lcm
    nb = [int(v) for v in nbrs]
    n = len(nb)
    geometry = {} if _geometry is None else _geometry
    if not geometry:
        geometry.update(_exact_geometry(points, power, x, nb))
    g = geometry
    U = g["U"]
    T = g["T"]
    alpha = Q(2) ** (1 - T)
    r = Q(float(radius))
    pxi, pxe = g["pw_x"]
    c1 = (r * r + Q(pxi) * Q(2) ** pxe) * Q(2) ** (-T)     # alpha * (r^2 + p(x)) / 2

    def B(i, j):
        return _exact_col(g, j)[i]

    def solve_W(W, rhs):
        if not W:
            return []
        return _fsolve([[Q(B(a, b)) for b in W] for a in W], [Q(v) for v in rhs])

    lam = [Q(0)] * n
    Jl = [int(j) for j in J]
    W: List[int] = []
    implied = set()
    for j in Jl:
        rj = solve_W(W, [B(w, j) for w in W])
        z2 = B(j, j) - sum(a * B(w, j) for a, w in zip(rj, W))
        if z2 == 0:
            if U[j] != sum(a * U[w] for a, w in zip(rj, W)):
                return dict(accept=False, c=None, lam=lam,
                            reason="no point is equidistant from the vertices")
            implied.add(j)
        else:
            W.append(j)
    eq = set(W)
    started = False
    if warm:
        # warm start (the floating-point solver's final support): the constraints of
        # `warm` that are independent of the working set join it; if the multipliers
        # of that equality system are >= 0 on every inequality, they are the optimum
        # of the subproblem with those constraints tight — a valid start of the same
        # dual active set (dual feasible, its constraints tight), so the loop below
        # reaches the same optimum c*, in fewer exact iterations. Otherwise: cold start.
        Wt = list(W)
        for j in warm:
            j = int(j)
            if j in eq or j in implied or j in Wt or not (0 <= j < n):
                continue
            rj = solve_W(Wt, [B(w, j) for w in Wt])
            if B(j, j) - sum(a * B(w, j) for a, w in zip(rj, Wt)) != 0:
                Wt.append(j)
        if len(Wt) > len(W):
            lt = solve_W(Wt, [U[w] for w in Wt])
            if all(v >= 0 for v, w in zip(lt, Wt) if w not in eq):
                W = Wt
                for w, v in zip(W, lt):
                    lam[w] = v
                started = True
    if not started:
        for w, v in zip(W, solve_W(W, [U[w] for w in W])):
            lam[w] = v
    limit = max_iter or 50 * (n + (np.asarray(points).shape[1]) + 10)
    Uo = np.empty(n, dtype=object)
    Uo[:] = U
    for _ in range(limit):
        # lambda_W = N / den over one denominator: S_i = den * (B lambda)_i is an
        # integer, and so is den * r_i = den U_i - S_i
        den = lcm(*(lam[w].denominator for w in W)) if W else 1
        Nw = [lam[w].numerator * (den // lam[w].denominator) for w in W]
        S = np.zeros(n, dtype=object)
        S[:] = [0] * n
        for N_w, w in zip(Nw, W):
            if N_w:
                col = np.empty(n, dtype=object)
                col[:] = _exact_col(g, w)
                S = S + col * N_w
        SW = [int(S[w]) for w in W]
        dual = (Q(sum(N_w * U[w] for N_w, w in zip(Nw, W)), den)
                - Q(sum(N_w * s for N_w, s in zip(Nw, SW)), 2 * den * den))
        if dual > c1:
            return dict(accept=False, c=dual / alpha, lam=lam,
                        reason="the dual bound passed the radius")
        vals = Uo * den - S                               # den * r_i
        inW = set(W)
        p, best = -1, 0
        for i in range(n):
            if i in inW or i in implied:
                continue
            v = vals[i]
            if v > best:
                p, best = i, v
        if p < 0:
            return dict(accept=bool(dual <= c1), c=dual / alpha, lam=lam, reason="optimal")
        resid_p = Q(int(best), den)
        while True:
            rr = solve_W(W, [B(w, p) for w in W])
            z2 = B(p, p) - sum(a * B(w, p) for a, w in zip(rr, W))
            t2 = resid_p / z2 if z2 > 0 else None
            t1, blk = None, None
            for a, w in zip(rr, W):
                if w not in eq and a > 0:
                    q = lam[w] / a
                    if t1 is None or q < t1:
                        t1, blk = q, w
            if t2 is None and t1 is None:
                return dict(accept=False, c=None, lam=lam,
                            reason="the Voronoi face is empty (primal infeasible)")
            t = t1 if (t2 is None or (t1 is not None and t1 < t2)) else t2
            for a, w in zip(rr, W):
                lam[w] -= t * a
            lam[p] += t
            resid_p -= t * z2
            if t2 is not None and t == t2:
                W.append(p)
                break
            lam[blk] = Q(0)
            W.remove(blk)
    raise AlphaUndecided(f"the exact solver did not terminate in {limit} iterations "
                         f"(it must, for a strictly convex primal): report this input")


def _exact_decide_fractions(points: np.ndarray, power: Optional[np.ndarray], x: int,
                            nbrs: Sequence[int], J: Sequence[int], radius: float,
                            max_iter: Optional[int] = None, *, _geometry=None) -> dict:
    """Is sigma = {x} u {nbrs[j] : j in J} in Alpha(points, radius)? EXACTLY.
    (The reference: `exact_decide` before 19 Nov 2026, kept to check it against.)

    The same dual active set (Goldfarb-Idnani) as the batched solver, run in
    rational arithmetic on the float64 input taken at face value (every float is
    a rational), so every test — a residual's sign, a dependence (|z|^2 == 0), a
    comparison with the radius — is decided exactly, ties included. It is the
    authority for the verdicts the floating-point path cannot make with a margin
    (see `_decide`), in the role CGAL's exact predicates play for Delaunay.

    Returns dict(accept, c, lam, reason) with c the optimum c* (or the lower bound
    that ruled sigma out) in the input's units, lam the multipliers over `nbrs`.
    Goldfarb-Idnani terminates for a strictly convex primal, which this is
    (min |y - x|^2 / 2), so `max_iter` is only a guard.
    """
    from fractions import Fraction as Q
    P = np.asarray(points, dtype=np.float64)
    m = P.shape[1]
    nb = [int(v) for v in nbrs]
    n = len(nb)
    geometry = {} if _geometry is None else _geometry
    if not geometry:
        fx = [Q(float(v)) for v in P[x]]
        D = [[Q(float(P[j, k])) - fx[k] for k in range(m)] for j in nb]
        pw_x = Q(0) if power is None else Q(float(power[x]))
        pw = [Q(0)] * n if power is None else [Q(float(power[j])) for j in nb]
        U = [(pw[i] - pw_x - sum(d * d for d in D[i])) / 2 for i in range(n)]
        geometry.update(D=D, U=U, pw_x=pw_x, gram={})
    D, U, pw_x, cache = (geometry[key] for key in ("D", "U", "pw_x", "gram"))
    r = Q(float(radius))
    c1 = (r * r + pw_x) / 2

    def B(i, j):
        key = (i, j) if i <= j else (j, i)
        v = cache.get(key)
        if v is None:
            v = sum(a * b for a, b in zip(D[i], D[j]))
            # Bound rational entries per neighborhood; uncached values remain exact.
            if len(cache) < 4096:
                cache[key] = v
        return v

    def solve_W(W, rhs):
        return _fsolve([[B(a, b) for b in W] for a in W], rhs) if W else []

    lam = [Q(0)] * n
    Jl = [int(j) for j in J]
    W: List[int] = []
    implied = set()
    # the equality block: independent rows enter, dependent rows must be implied
    for j in Jl:
        rj = solve_W(W, [B(w, j) for w in W])
        z2 = B(j, j) - sum(a * B(w, j) for a, w in zip(rj, W))
        if z2 == 0:
            if U[j] != sum(a * U[w] for a, w in zip(rj, W)):
                return dict(accept=False, c=None, lam=lam,
                            reason="no point is equidistant from the vertices")
            implied.add(j)
        else:
            W.append(j)
    eq = set(W)
    for w, v in zip(W, solve_W(W, [U[w] for w in W])):
        lam[w] = v
    limit = max_iter or 50 * (n + m + 10)
    for _ in range(limit):
        Bl = [sum(lam[w] * B(i, w) for w in W) for i in range(n)]
        dual = sum(lam[w] * U[w] for w in W) - sum(lam[w] * Bl[w] for w in W) / 2
        if dual > c1:
            return dict(accept=False, c=dual, lam=lam, reason="the dual bound passed the radius")
        p, best = -1, Q(0)
        inW = set(W)
        for i in range(n):
            if i in inW or i in implied:
                continue
            ri = U[i] - Bl[i]
            if ri > best:
                p, best = i, ri
        if p < 0:
            return dict(accept=bool(dual <= c1), c=dual, lam=lam, reason="optimal")
        resid_p = best
        while True:
            rr = solve_W(W, [B(w, p) for w in W])
            z2 = B(p, p) - sum(a * B(w, p) for a, w in zip(rr, W))
            t2 = resid_p / z2 if z2 > 0 else None
            t1, blk = None, None
            for a, w in zip(rr, W):
                if w not in eq and a > 0:
                    q = lam[w] / a
                    if t1 is None or q < t1:
                        t1, blk = q, w
            if t2 is None and t1 is None:
                return dict(accept=False, c=None, lam=lam,
                            reason="the Voronoi face is empty (primal infeasible)")
            t = t1 if (t2 is None or (t1 is not None and t1 < t2)) else t2
            for a, w in zip(rr, W):
                lam[w] -= t * a
            lam[p] += t
            resid_p -= t * z2
            if t2 is not None and t == t2:
                W.append(p)
                break
            lam[blk] = Q(0)
            W.remove(blk)
    raise AlphaUndecided(f"the exact solver did not terminate in {limit} iterations "
                         f"(it must, for a strictly convex primal): report this input")


# ------------------------------------------------- batched equality phase

def _eigh(M: torch.Tensor):
    """`torch.linalg.eigh`, on the CPU when the device has no kernel for it.

    MPS has no `aten::_linalg_eigh` before torch 2.14 (2.14 has a float32 one, which
    itself runs batches below batch * n^2 = 12288 on the CPU). Torch's own advice
    is the `PYTORCH_ENABLE_MPS_FALLBACK=1` environment variable, which is a global
    side effect on the whole process and silently changes where every
    unimplemented op runs — not something a library should switch on inside
    someone's session. This bounces the one call instead, and only when it has to.
    It is a guard, not the plan: by default `alpha_complex_dual` keeps the QP off
    MPS (see there), and with `qp_device="mps"` on torch >= 2.14 it never fires.
    """
    if M.device.type == "cuda":
        return _eigh_chunked(M)
    try:
        return torch.linalg.eigh(M)
    except NotImplementedError:
        w, Q = torch.linalg.eigh(M.cpu())
        return w.to(M.device), Q.to(M.device)


# cuSOLVER's batched symmetric eigensolvers (syevjBatched / XsyevBatched, which torch
# uses for batches of n <= 32) refuse large batches with CUSOLVER_STATUS_INVALID_VALUE
# from `cusolverDnXsyevBatched_bufferSize`. On the H200 (19 Nov 2026, torch 2.11 +
# cu128) 32768 matrices of size 1 or 2 were already refused, ~13 000 were not, and the
# reference's per-packet calls never were; the documented bound (n * lda * batch <=
# INT32_MAX) is far from that, so the real one is undocumented and may vary by version.
# The slice size is therefore LEARNED: it starts at `_EIGH_MAX_BATCH`, halves on every
# refusal (the refused slice is retried in halves on the GPU), and the size that worked
# is kept for the rest of the process. Below `_EIGH_MIN_BATCH` a slice goes to the CPU.
# Each matrix is decomposed on its own, so slicing changes no result.
_EIGH_MAX_BATCH = 1 << 15
_EIGH_MIN_BATCH = 256
_EIGH_WARNED = set()


def _eigh_warn(key, msg):
    if key not in _EIGH_WARNED:
        import warnings
        warnings.warn(msg, RuntimeWarning)
        _EIGH_WARNED.add(key)


def _eigh_chunked(M: torch.Tensor, max_batch: Optional[int] = None):
    """`torch.linalg.eigh` of a batch in slices of at most `max_batch` matrices (default:
    the learned `_EIGH_MAX_BATCH`). A slice the device's solver refuses is retried in
    halves, and the smaller size is remembered; a slice below `_EIGH_MIN_BATCH` that is
    still refused is decomposed on the CPU (float64 LAPACK; one `RuntimeWarning`)."""
    global _EIGH_MAX_BATCH
    learn = max_batch is None
    n = M.shape[-1]
    lead = M.shape[:-2]
    flat = M.reshape(-1, n, n)
    b = flat.shape[0]
    if b == 0:
        return (flat.new_empty((0, n)).reshape(*lead, n),
                flat.new_empty((0, n, n)).reshape(*lead, n, n))
    ws, Qs = [], []
    i = 0
    size = _EIGH_MAX_BATCH if learn else int(max_batch)
    halved = False
    mem_size = None                 # this call's slice cap after an out-of-memory (not learned)
    while i < b:
        take = size if mem_size is None else min(size, mem_size)
        if mem_size is not None and b - i - take == 1:
            take -= 1               # no slice of ONE matrix after a memory split (see below)
        part = flat[i:i + take]
        try:
            w, Q = torch.linalg.eigh(part)
            if halved:
                _eigh_warn("accepted", f"alpha: torch.linalg.eigh on {M.device} accepted "
                           f"{size} matrices of size {n} per call; "
                           + ("this size is kept for the rest of the process"
                              if learn else "for this call"))
                halved = False
        except (RuntimeError, NotImplementedError) as err:   # LinAlgError is a RuntimeError
            if is_cuda_oom(err):
                # Out of memory is not the solver's batch limit: it is not LEARNED (that would
                # slow the rest of the process). The solver's workspace grows with the slice
                # (cuSOLVER's batched solvers: ~90 KB per matrix measured on a T4, 9 Dec 2026,
                # 2.9 GiB for 32768 matrices, whatever the build's chunk budget), so THIS call
                # retries the slice in halves down to `_EIGH_MIN_BATCH`; below that the build is
                # retried whole with a smaller budget (`alpha_complex_dual`). Each matrix is
                # decomposed on its own, so the split changes no result; a one-matrix slice is
                # avoided because torch sends a single matrix to another solver (syevd).
                n_part = part.shape[0]
                if n_part > _EIGH_MIN_BATCH:
                    del part
                    release_cuda_cache()
                    mem_size = max(_EIGH_MIN_BATCH, n_part // 2)
                    _eigh_warn("oom", f"alpha: torch.linalg.eigh on {M.device} ran out of memory on "
                               f"{n_part} matrices of size {n}; this call continues in slices of "
                               f"{mem_size} (not kept for later calls)")
                    continue
                raise
            if take > _EIGH_MIN_BATCH:
                size = max(_EIGH_MIN_BATCH, take // 2)
                halved = True
                if learn:
                    _EIGH_MAX_BATCH = min(_EIGH_MAX_BATCH, size)
                _eigh_warn("halve", f"alpha: torch.linalg.eigh on {M.device} refused "
                           f"{part.shape[0]} matrices of size {n}; slices are halved until "
                           f"it accepts them (an undocumented cuSOLVER batch limit)")
                continue
            if part.device.type == "cpu":
                raise
            _eigh_warn("cpu", f"alpha: torch.linalg.eigh failed on {M.device} for a slice of "
                       f"{part.shape[0]} matrices of size {n} ({str(err)[:160]}); such "
                       f"slices are decomposed on the CPU")
            w, Q = torch.linalg.eigh(part.cpu())
            w, Q = w.to(M.device), Q.to(M.device)
        ws.append(w)
        Qs.append(Q)
        i += part.shape[0]
    w = ws[0] if len(ws) == 1 else torch.cat(ws)
    Q = Qs[0] if len(Qs) == 1 else torch.cat(Qs)
    return w.reshape(*lead, n), Q.reshape(*lead, n, n)


def _batched_pinv_solve(M: torch.Tensor, rhs: torch.Tensor, rtol: float, *,
                        return_cut: bool = False, scale_floor=None):
    """Minimum-norm solve of M x = rhs for a batch of symmetric M, with a
    consistency flag. `ok=False` means rhs left the range of M — for us, that the
    simplex has no equidistant point at all.

    Both tests are RELATIVE — the eigenvalue cutoff to M's largest eigenvalue, the
    consistency test to the size of rhs. With absolute thresholds (the first
    version clamped both scales at 1) the verdicts depended on the ratio of the
    point spacing to the radius: at a radius far above the spacing every entry of
    the rescaled Gram matrix is tiny, genuine eigenvalues fell under the cutoff and
    an inconsistent system could pass as consistent."""
    tiny = torch.finfo(M.dtype).tiny
    if M.shape[-1] == 0:                    # J empty (a vertex): nothing to solve
        result = (rhs.clone(), torch.ones(M.shape[:-2], dtype=torch.bool, device=M.device))
        return (*result, torch.zeros_like(result[1])) if return_cut else result
    w, Q = _eigh(M)
    scale = torch.clamp(w.abs().amax(dim=-1, keepdim=True), min=tiny)
    if scale_floor is not None:
        scale = torch.maximum(scale, torch.as_tensor(scale_floor, device=M.device, dtype=M.dtype))
    keep = w.abs() > rtol * scale
    coef = torch.einsum("bij,bi->bj", Q, rhs)
    resid = torch.linalg.vector_norm(torch.where(keep, torch.zeros_like(coef), coef), dim=-1)
    inv = torch.where(keep, 1.0 / torch.where(keep, w, torch.ones_like(w)), torch.zeros_like(w))
    x = torch.einsum("bij,bj->bi", Q, inv * coef)
    ok = resid <= 1e-6 * rhs.abs().amax(dim=-1)
    return (x, ok, (~keep).any(dim=-1)) if return_cut else (x, ok)


def _pinv_detail(M: torch.Tensor, rhs: torch.Tensor, rtol: float):
    """`_batched_pinv_solve`, plus what the gray-zone filter needs: the residual
    relative to rhs, and whether any eigenvalue was cut (a rank decision)."""
    tiny = torch.finfo(M.dtype).tiny
    if M.shape[-1] == 0:                    # J empty (a vertex): exact, no rank decision
        x, ok = _batched_pinv_solve(M, rhs, rtol)
        zero = torch.zeros(M.shape[:-2], dtype=M.dtype, device=M.device)
        return x, ok, zero, torch.zeros_like(ok)
    x, ok, cut = _batched_pinv_solve(M, rhs, rtol, return_cut=True)
    rel = torch.linalg.vector_norm(torch.einsum("bij,bj->bi", M, x) - rhs, dim=-1) / \
        torch.clamp(rhs.abs().amax(dim=-1), min=tiny)
    return x, ok, rel, cut


def _working_set_solve(B, wid, counts, pcur, s2, rtol):
    """Bucket active rows by capacity, retaining the old padding's rank scale."""
    width = wid.shape[1]
    result = torch.zeros(wid.shape, dtype=B.dtype, device=B.device)
    lower, capacity = 0, min(8, width)
    while capacity:
        ids = torch.nonzero((counts > lower) & (counts <= capacity), as_tuple=False).flatten()
        if ids.numel():
            W = wid[ids, :capacity]
            active = torch.arange(capacity, device=B.device)[None, :] < counts[ids, None]
            M = B[W[:, :, None], W[:, None, :]]
            pad = s2 * torch.eye(capacity, dtype=B.dtype, device=B.device)[None]
            M = torch.where(active[:, :, None] & active[:, None, :], M, pad)
            rhs = B[W, pcur[ids, None]] * active
            r, _ = _batched_pinv_solve(M, rhs, rtol,
                                       scale_floor=s2 if capacity < width else None)
            result[ids, :capacity] = r * active
        if capacity == width:
            break
        lower, capacity = capacity, min(2 * capacity, width)
    return result


# ------------------------------------------------------ Goldfarb-Idnani

def _active_set(B: torch.Tensor, U: torch.Tensor, Jpos: torch.Tensor,
                c1: float, w_max: int, max_iter: int, tol: float,
                lam_init: Optional[torch.Tensor] = None,
                bound_margin: float = 0.0, diag: Optional[dict] = None,
                u_err: Optional[torch.Tensor] = None):
    """Batched dual active set for max -1/2 l^T B l + U^T l, l >= 0 off J.

    One Goldfarb-Idnani step per iteration, over the whole batch at once. The
    equality block J is seeded into the working set and never leaves it; the
    inequality members enter when violated and leave when their multiplier would
    go negative. The running dual objective is a monotone LOWER bound on c*, which
    is what licenses `state = REJECT` the moment it passes c1 — the paper's whole
    reason for working in the dual.

    Returns (state, c, lam_dense) with

        0  did not finish inside `max_iter` — the caller must fall back
        1  optimal; c is c*
        2  ruled out on the LOWER BOUND: c* > c1 whatever happens next
        3  the working set outgrew `w_max`, or a dependence test was too close
           to call — the caller must fall back
        4  ruled out because the violated constraint p is (numerically) in the span
           of the working set with nothing that can leave it: sigma has no witness
           within the radius

    2 and 4 are kept apart because they are not equally trustworthy in low
    precision. State 2 comes from comparing a monotone lower bound against c1,
    which stays sound under rounding once `bound_margin` covers the error; state 4
    comes from a rank test on |z|^2, which does not. So float32 is allowed to keep
    its own 2s and nothing else.

    **State 4 is certified by a bound, not by the rank test alone.** |z|^2 <=
    eps |d_p|^2 says p is dependent on the working set only up to eps. If it is
    exactly dependent, the primal is infeasible; if it is merely NEARLY dependent,
    the full step would raise the dual by resid_p^2 / (2 |z|^2) >= resid_p^2 /
    (2 eps |d_p|^2). Either way c* is at least the current dual plus that amount,
    so sigma is ruled out when THAT exceeds c1; otherwise the verdict is left to
    the caller (state 3). All tolerances are relative to the problem's own scale
    (s^2 = the largest squared neighbour distance): the radius rescaling makes c1
    = 1/2, but the Gram entries scale with (spacing / radius)^2, and an absolute
    threshold on them declared feasible simplices infeasible at large radii.

    With `diag` (a dict), `diag["min_ratio"]` receives, per row, the smallest
    |z|^2 / |d_p|^2 of the constraints that entered the working set: how close to
    dependent the working set came, i.e. how ill-conditioned the final solve was.
    `_decide` sends a verdict reached through a nearly dependent working set to
    the exact solver.
    """
    dev, dt = B.device, B.dtype
    nb, k = Jpos.shape
    n = B.shape[0]
    big = float(np.sqrt(torch.finfo(dt).max))
    rtol = 1e-12 if dt == torch.float64 else 1e-6
    eps_dep = 1e-10 if dt == torch.float64 else 1e-5      # relative dependence test
    s2 = torch.clamp(torch.diagonal(B).max(), min=torch.finfo(dt).tiny) if n else 1.0
    tol_v = tol * s2 ** 0.5          # constraint residuals ~ (spacing) x (witness distance <= 1)

    wid = torch.zeros((nb, w_max), dtype=torch.long, device=dev)
    wid[:, :k] = Jpos
    wcnt = torch.full((nb,), k, dtype=torch.long, device=dev)
    # The equality block starts IN the working set and already satisfied. Seeding
    # lambda at zero instead would make y = x, which satisfies every Voronoi
    # inequality trivially, and the method would declare the very first iterate
    # optimal for every candidate — accepting the entire Cech graph.
    if lam_init is None:
        lam = torch.zeros((nb, n), dtype=dt, device=dev)
        if k:
            lamJ, _ = _batched_pinv_solve(B[Jpos[:, :, None], Jpos[:, None, :]], U[Jpos], rtol)
            lam.scatter_(1, Jpos, lamJ)
    else:
        lam = lam_init.clone()
    pend = torch.full((nb,), -1, dtype=torch.long, device=dev)     # constraint being added
    state = torch.zeros((nb,), dtype=torch.long, device=dev)
    in_w = torch.zeros((nb, n), dtype=torch.bool, device=dev)
    in_w.scatter_(1, Jpos, True)

    min_ratio = torch.full((nb,), float("inf"), dtype=dt, device=dev)
    slots = torch.arange(w_max, device=dev)[None, :]
    # inactive slots are padded with s^2 I, not I: padding at the wrong scale would
    # set the eigenvalue cutoff of every working-set solve
    c = torch.zeros((nb,), dtype=dt, device=dev)

    # Only the rows still running are carried into each iteration. Without this
    # the whole batch pays for its slowest member: the typical candidate settles
    # in two or three steps, a handful take dozens, and `max_iter` sweeps over
    # thousands of finished rows cost more than the solving does.
    live = torch.arange(nb, device=dev)
    for _ in range(max_iter):
        if live.numel() == 0:
            break
        lam_l, wid_l, wcnt_l = lam[live], wid[live], wcnt[live]
        nl = live.numel()
        act = slots[:, :w_max] < wcnt_l[:, None]
        rows = torch.arange(nl, device=dev)

        Blam = lam_l @ B
        resid = U[None, :] - Blam                     # = A y - V, satisfied when <= 0
        dual = -0.5 * (lam_l * Blam).sum(1) + (U[None, :] * lam_l).sum(1)
        c[live] = dual
        # dual feasible => `dual` is a LOWER bound on c*; passing c1 rules sigma out.
        # In float32 the bound must also clear its own evaluation error (in float64
        # `_decide` re-examines every bound verdict near c1 instead).
        if dt == torch.float64:
            done2 = dual > c1 + bound_margin + tol
        else:
            al = lam_l.abs()
            err = 64 * torch.finfo(dt).eps * ((al * U.abs()[None, :]).sum(1)
                                               + (al * (al @ B.abs())).sum(1))
            if u_err is not None:                     # U's own formation error
                err = err + al @ u_err
            done2 = dual - err > c1 + bound_margin + tol
        state[live[done2]] = 2

        has_p = pend[live] >= 0
        masked = resid.masked_fill(in_w[live], -big)
        maxviol, argp = masked.max(dim=1)
        done1 = (~done2) & (~has_p) & (maxviol <= tol_v)
        state[live[done1]] = 1
        start_add = (~done2) & (~has_p) & (maxviol > tol_v)
        pend[live[start_add]] = argp[start_add]

        keep = ~(done1 | done2)
        sub = live[keep]
        if sub.numel() == 0:
            live = sub
            continue
        dual_k = dual[keep]
        lam_l, wid_l, wcnt_l = lam_l[keep], wid_l[keep], wcnt_l[keep]
        resid, act = resid[keep], act[keep]
        nl = sub.numel()
        rows = torch.arange(nl, device=dev)
        pcur = pend[sub]

        # r = B_WW^+ B_{W,p};  z2 = |z|^2 = B_pp - r . B_{W,p}
        Bwp = B[wid_l, pcur[:, None]] * act
        r = _working_set_solve(B, wid_l, wcnt_l, pcur, s2, rtol)
        Bpp = B[pcur, pcur]
        z2 = Bpp - (r * Bwp).sum(1)
        # the dependence threshold grows with |r|^2, the size of the rounding error
        # in z2 = B_pp - r.B_Wp, so that "z2 <= thr" bounds the TRUE z2 too
        thr = eps_dep * Bpp * (1.0 + (r * r).sum(1))
        dep = z2 <= thr                               # p (numerically) in span(W)

        resid_p = torch.gather(resid, 1, pcur[:, None]).squeeze(1)
        t2 = torch.where(dep, torch.full_like(z2, big),
                         resid_p / torch.where(dep, torch.ones_like(z2), z2))
        lam_w = torch.gather(lam_l, 1, wid_l)
        ineq = act & (slots[:, :w_max] >= k)   # the equalities never block, never leave
        ratio = torch.where(ineq & (r > tol), lam_w / torch.clamp(r, min=tol),
                            torch.full_like(r, big))
        t1, argblock = ratio.min(dim=1)

        # p is dependent on W (up to eps_dep) and nothing can be dropped. Exactly
        # dependent: the primal is infeasible. Nearly dependent: the step would raise
        # the dual by at least resid_p^2 / (2 eps_dep B_pp). Either way c* exceeds
        # the current dual by that much — decisive when it passes c1, otherwise not.
        dead = dep & (t1 >= big / 2)
        jump = resid_p ** 2 / (2.0 * torch.clamp(thr, min=torch.finfo(dt).tiny))
        sure = dead & (dual_k + jump > c1 + bound_margin + tol)
        state[sub[sure]] = 4
        state[sub[dead & ~sure]] = 3

        t = torch.where(dead, torch.zeros_like(t1), torch.minimum(t1, t2))
        lam_l.scatter_add_(1, wid_l, -t[:, None] * r * act)
        lam_l.scatter_add_(1, pcur[:, None], t[:, None])
        lam[sub] = lam_l

        full = (~dead) & (t2 <= t1)
        ratio_in = z2 / torch.clamp(Bpp, min=torch.finfo(dt).tiny)
        min_ratio[sub[full]] = torch.minimum(min_ratio[sub[full]], ratio_in[full])
        overflow = full & (wcnt_l >= w_max)
        state[sub[overflow]] = 3
        do_put = full & (wcnt_l < w_max)
        wid_l[rows[do_put], wcnt_l[do_put]] = pcur[do_put]
        in_w[sub[do_put], pcur[do_put]] = True
        wcnt_l = torch.where(do_put, wcnt_l + 1, wcnt_l)
        pend[sub[full]] = -1

        part = (~dead) & (~full)               # the blocking inequality leaves, p stays
        bidx = wid_l[rows, argblock]
        lam[sub[part], bidx[part]] = 0.0
        in_w[sub[part], bidx[part]] = False
        wid_l[rows[part], argblock[part]] = wid_l[rows[part], (wcnt_l - 1)[part]]
        wcnt_l = torch.where(part, wcnt_l - 1, wcnt_l)

        wid[sub] = wid_l
        wcnt[sub] = wcnt_l
        live = sub[state[sub] == 0]

    Blam = lam @ B
    c = torch.where(state == 0, c, -0.5 * (lam * Blam).sum(1) + (U[None, :] * lam).sum(1))
    if diag is not None:
        diag["min_ratio"] = min_ratio
    return state, c, lam


# ------------------------------------------------------------ main entry

def alpha_complex_dual(points: np.ndarray, radius: float, max_dim: Optional[int] = None,
                       power: Optional[np.ndarray] = None,
                       device: "str | torch.device | None" = None,
                       qp_device: "str | torch.device | None" = None,
                       dtype: Optional[torch.dtype] = None,
                       w_max: Optional[int] = None, max_iter: int = 64,
                       max_simplices: Optional[int] = 2_000_000,
                       recheck_rel: Optional[float] = None,
                       batch: Optional[int] = None,
                       return_detail: bool = False,
                       witnesses: bool = True, build_complex: bool = True,
                       method: str = "batched", mem_budget: Optional[int] = None,
                       prior: "Optional[AlphaResult]" = None, weights: bool = True):
    """Alpha(S, radius) up to dimension `max_dim`, by Algorithm 1 of the paper.

    `radius` is a RADIUS, matching `complexes.alpha_complex(points, alpha)` and
    `build_complex(points, eps, method=...)`; internally a1 = radius^2 because the
    weighted formulation is in units of squared distance.

    `max_dim=None` builds every dimension until the candidate set empties. That is
    the honest default for the same reason `simplicial.py` gives: a complex capped
    at d has an inflated beta_d, and `SimplicialComplex.betti_is_exact` is what
    tells the difference. A cap is recorded in the returned complex's
    `truncation_dim`, so nothing downstream can mistake a truncated Betti number
    for a real one.

    Returns a `SimplicialComplex`, or an `AlphaResult` carrying the filtration
    weights and witness points too when `return_detail=True`. `witnesses=False`
    leaves `AlphaResult.witness` empty: a witness is m floats per simplex (1.5 kB
    in R^192, most of the memory of a large complex) and a filtration needs only
    the weights. The complex and the weights are the same either way.

    `method="batched"` (default) solves every candidate of a dimension, across all
    vertices, in one batched pipeline (see "THE BATCHED PIPELINE" below), in chunks
    of at most `batch` rows (default: as many as `mem_budget` bytes of working
    memory hold; default budget 512 MiB on the CPU and MPS, total / 8 up to 16 GiB
    on CUDA). `method="reference"` is the per-vertex implementation it replaced
    (`_alpha_complex_dual_reference`, `batch` = its streaming chunk, default 4096),
    kept to check the new one against: the same complex, the same weights up to
    float64 rounding (every verdict is exact either way).

    `weights=False` (requires `witnesses=False`): MEMBERSHIP ONLY — the same complex, every weight
    NaN. It lets the batched builder skip the QPs the Lean engine's theorems prove unnecessary (see
    "membership mode" below `_solve_grouped`: the top-down pass with look-ahead, `topDown_sound`); on unweighted input (power=None) only. The engine's Python
    reference (`dualalpha.verified.engine`) builds this way.
    """
    if method == "reference":
        if not weights:
            raise ValueError("weights=False is a mode of method='batched'")
        return _alpha_complex_dual_reference(
            points, radius, max_dim=max_dim, power=power, device=device,
            qp_device=qp_device, dtype=dtype, w_max=w_max, max_iter=max_iter,
            max_simplices=max_simplices, recheck_rel=recheck_rel,
            batch=4096 if batch is None else batch, return_detail=return_detail,
            witnesses=witnesses, build_complex=build_complex)
    if method != "batched":
        raise ValueError(f"method must be 'batched' or 'reference'; got {method!r}")
    # a build that runs out of GPU memory is rebuilt with half the chunk budget (module
    # note "GPU memory"); the retry happens OUTSIDE the except clause, so the failed
    # build's tensors (held by the traceback) are gone before the cache is released
    budget = mem_budget
    while True:
        retry = None
        try:
            out = _alpha_complex_dual_batched(
                points, radius, max_dim=max_dim, power=power, device=device,
                qp_device=qp_device, dtype=dtype, w_max=w_max, max_iter=max_iter,
                max_simplices=max_simplices, recheck_rel=recheck_rel, batch=batch,
                return_detail=return_detail, witnesses=witnesses,
                build_complex=build_complex, mem_budget=budget, prior=prior, weights=weights)
        except RuntimeError as exc:
            if not is_cuda_oom(exc):
                raise
            dev = torch.device(qp_device) if qp_device is not None else resolve_device(device)
            cur = int(budget) if budget is not None else _default_mem_budget(dev)
            if cur <= _OOM_MIN_BUDGET:
                raise
            retry = (max(_OOM_MIN_BUDGET, cur // 2), cur, str(exc).splitlines()[0][:200])
        if retry is None:
            if _empty_cache_after_build():
                release_cuda_cache()
            return out
        release_cuda_cache()
        budget = retry[0]
        OOM_EVENTS.append(dict(budget_from=retry[1], budget_to=retry[0], error=retry[2],
                               n_points=int(np.shape(points)[0]), radius=float(radius)))
        import warnings
        warnings.warn(f"alpha: GPU out of memory at a chunk budget of {retry[1] / 2**20:.0f} MiB "
                      f"({retry[2]}); rebuilding with {retry[0] / 2**20:.0f} MiB", RuntimeWarning)


def _alpha_complex_dual_reference(points: np.ndarray, radius: float,
                                  max_dim: Optional[int] = None,
                                  power: Optional[np.ndarray] = None,
                                  device: "str | torch.device | None" = None,
                                  qp_device: "str | torch.device | None" = None,
                                  dtype: Optional[torch.dtype] = None,
                                  w_max: Optional[int] = None, max_iter: int = 64,
                                  max_simplices: Optional[int] = 2_000_000,
                                  recheck_rel: Optional[float] = None,
                                  batch: int = 4096,
                                  return_detail: bool = False,
                                  witnesses: bool = True, build_complex: bool = True):
    """`alpha_complex_dual` as it was until 19 Nov 2026: candidates from a Python
    generator, grouped by smallest vertex, one `_decide` (equality phase, active
    set, float64 authority, exact solver — the Fraction one) per vertex packet,
    results in per-simplex dicts. The reference the batched pipeline is checked
    against (`tests/test_alpha.py`, docs/findings/alpha_dual_gpu_2026-11-19)."""
    if not build_complex and not return_detail:
        raise ValueError("build_complex=False requires return_detail=True")
    if batch < 1:
        raise ValueError("batch must be positive")
    P_in = np.asarray(points, dtype=np.float64)
    if P_in.ndim != 2:
        raise ValueError(f"points must be (N, m); got {P_in.shape}")
    if not (radius > 0):
        raise ValueError(f"radius must be positive; got {radius}")
    N, m = P_in.shape
    graph_dev = resolve_device(device)
    # WHERE EACH HALF RUNS, AND WHY THEY ARE NOT THE SAME PLACE.
    #
    # The Cech graph is one big pairwise pass — genuinely parallel, genuinely large —
    # and its tests are rigorous bounds in any precision (`_cech_graph`), so it runs
    # on the GPU whenever there is one, MPS included.
    #
    # The QP is many small eigendecompositions, and on MPS it can only ever SCREEN:
    # Metal has no double, so everything the float32 pass cannot reject on a lower
    # bound is re-decided in float64 on the CPU anyway (trap 2). Torch >= 2.14 has
    # `eigh` on MPS, and `qp_device="mps"` runs the screen there and returns the
    # identical complex — but measured, 20-90x slower than the float64 QP on the
    # CPU. Not because of eigh: the per-vertex batches are tens of rows, and each
    # active-set step is dozens of tiny kernels and host syncs. And there is little
    # to win: the float64 authority on the 70-88% of candidates the screen passes
    # costs about a whole float64 run, so even a free GPU screen saves <= ~14%.
    #
    # So on MPS: graph on the GPU, QP on the CPU in float64, unless `qp_device` says
    # otherwise. CUDA has float64 and keeps both halves.
    dev = torch.device(qp_device) if qp_device is not None else (
        torch.device("cpu") if graph_dev.type == "mps" else graph_dev)
    dt = _working_dtype(dev, dtype)
    if dev.type == "mps" and dt == torch.float64:
        raise ValueError("MPS has no float64 (Metal has no double): the QP runs there "
                         "in float32, as a screen only — leave `dtype` unset")
    pw_in = np.zeros(N) if power is None else np.asarray(power, dtype=np.float64)

    # WORK IN UNITS OF THE RADIUS. An active set method compares residuals against
    # fixed tolerances, so its verdicts are not scale invariant — the reference
    # MAPLE implementation refuses outright to run at a radius outside [0.1, 10]
    # ("since active set methods use tolerance variables, it's better to rescale
    # so that the radius is around 1.0", DualAlpha/DualAlpha:getalpha). Rescaling
    # here rather than refusing keeps the caller's units: the point cloud is
    # divided by the power of two nearest the radius (so a1 = (radius/scale)^2 is
    # in [1/2, 2]), and the weights and witnesses are put back on the way out.
    # Power is in squared-distance units, hence scale^2.
    #
    # A POWER OF TWO, because dividing by one is exact in binary floating point:
    # the rescaled cloud is the input, not a rounded copy of it. Rounding the
    # coordinates by 1e-16 is harmless for a fat simplex and not for a flat one —
    # the alpha value of a tetrahedron of height 1e-6 x its size moves by ~1e-4
    # under it — and the exact solver must see the same points as the float path.
    scale = _reference_scale(P_in, radius)
    P = P_in / scale
    pw_np = pw_in / (scale * scale)
    a1 = (float(radius) / scale) ** 2

    gdt = _working_dtype(graph_dev, None)
    tol = 1e-11 if dt == torch.float64 else 1e-5
    if recheck_rel is None:
        recheck_rel = 1e-9 if dt == torch.float64 else 1e-3

    adj = _cech_graph(P, a1, pw_np, graph_dev, gdt)
    stats = dict(n_points=N, m=m, radius=float(radius), graph_device=str(graph_dev),
                 graph_dtype=str(gdt).replace("torch.", ""),
                 n_candidates=0, n_accepted=0,
                 n_equality_only=0, n_active_set=0, n_exact_fallback=0, n_undecided=0,
                 n_exact_rational=0, n_screened=0,
                 max_degree=int(max(len(a) for a in adj)) if N else 0,
                 dim_sizes=[])

    weight: Dict[Simplex, float] = {}
    witness: Dict[Simplex, np.ndarray] = {}
    gram_cache = {}
    exact_cache = {}
    stats["gram_cache_bytes"] = 0
    stats["gram_cache_hits"] = 0

    # k = 0. THE HIDDEN-VERTEX BUG THAT WAS HERE (fixed 26 Oct 2026). The old code
    # accepted every x whose ball is nonempty, -p(x) <= a1, as a vertex with witness
    # x itself and weight -p(x):
    #
    #     alive = [i for i in range(N) if a1 + pw_np[i] >= 0]
    #     for i in alive:
    #         weight[(i,)] = -p(x_i); witness[(i,)] = x_i; accepted.add((i,))
    #
    # "The witness is x itself" holds only when x lies in its OWN power cell V_x,
    # i.e. |x - y|^2 - p(y) >= -p(x) for every other site y. With equal powers that
    # is always true, which is why no unweighted test could see it. With unequal
    # powers, a point whose ball is swallowed by bigger neighbouring balls is HIDDEN:
    # V_x meets no part of its ball U_x, so x is not a vertex of the weighted alpha
    # complex. It was kept anyway, as an isolated vertex, one spurious beta_0 each.
    # Multiplicative radii t * s_i (`geometry.conformal.ball_cover_args`) hide many
    # points: against gudhi, 30 extra vertices out of 60 and beta_0 = 32 for 2. A
    # point outside its own cell whose cell still meets its ball also got the wrong
    # weight and witness (the minimum of the power distance over V_x is not at x).
    #
    # Neither the paper nor its code does this. Algorithm 1 only PROPOSES these
    # vertices in step 1(a) and tests every candidate in step 2, k = 0 included, with
    # the QP over V_x and J = {}. The reference MAPLE code does the same
    # (DualAlpha:getalpha runs addalpha on X:-getmat(0): setface([]) for each vertex).
    # The bug was in this port only. Now:
    #   * x in V_x (every Cech-neighbour constraint U_j <= 0 holds at y = x, with a
    #     margin): the optimum IS y = x, c* = 0, so the old answer is right. That is
    #     every vertex when the powers are equal, so unweighted complexes are unchanged;
    #   * otherwise the QP with J = {} decides x, like every other simplex, with the
    #     exact solver behind it in the gray zone.
    alive = [i for i in range(N) if a1 + pw_np[i] >= 0]
    accepted: set = set()
    to_test: List[Simplex] = []
    for i in alive:
        nb = adj[i]
        if len(nb):
            d2 = ((P[nb] - P[i]) ** 2).sum(1)
            Uj = 0.5 * (pw_np[nb] - pw_np[i] - d2)
            if not np.all(Uj < -1e-9 * (np.abs(pw_np[nb]) + abs(pw_np[i]) + d2)):
                to_test.append((i,))
                continue
        weight[(i,)] = float(-pw_in[i])
        if witnesses:
            witness[(i,)] = P_in[i]
        accepted.add((i,))
    stats["n_vertices_tested"] = len(to_test)
    if to_test:
        stats["n_candidates"] += len(to_test)
        acc, wgt, wit = _test_dimension(to_test, P, pw_np, adj, a1, 0, m, dev, dt,
                                        w_max, max_iter, tol, recheck_rel, batch, stats,
                                        exact_ctx=(P_in, None if power is None else pw_in,
                                                   float(radius), scale),
                                        witnesses=witnesses, gram_cache=gram_cache,
                                        exact_cache=exact_cache)
        weight.update({t: v * scale * scale for t, v in wgt.items()})
        witness.update({t: v * scale for t, v in wit.items()})
        accepted.update(acc)
    stats["n_hidden"] = len(alive) - len(accepted)
    stats["dim_sizes"].append(len(accepted))
    stats["n_accepted"] += len(accepted)

    nbr = [set(a.tolist()) for a in adj]
    prev: List[Simplex] = sorted(accepted)
    k = 1
    while prev and (max_dim is None or k <= max_dim):
        candidates = iter(_iter_candidates(prev, nbr, k, set(prev)))
        next_dim, count = [], 0
        base_count = len(weight)
        while True:
            # Never allocate an entire dimension's candidate list before checking a budget.
            limit = batch
            if max_simplices is not None:
                limit = min(limit, max(1, max_simplices - base_count - count + 1))
            chunk = list(itertools.islice(candidates, limit))
            if not chunk:
                break
            count += len(chunk)
            if max_simplices is not None and count + base_count > max_simplices:
                raise AlphaBudgetExceeded(f"dimension {k}: candidates plus prior simplices "
                                          f"exceed budget {max_simplices}; dense clouds above their "
                                          f"circumradius can generate combinatorially many simplices")
            stats["n_candidates"] += len(chunk)
            stats["peak_candidate_chunk"] = max(stats.get("peak_candidate_chunk", 0), len(chunk))
            acc, wgt, wit = _test_dimension(chunk, P, pw_np, adj, a1, k, m, dev, dt,
                                            w_max, max_iter, tol, recheck_rel, batch, stats,
                                            exact_ctx=(P_in, None if power is None else pw_in,
                                                       float(radius), scale),
                                            witnesses=witnesses, gram_cache=gram_cache,
                                            exact_cache=exact_cache)
            weight.update({t: v * scale * scale for t, v in wgt.items()})
            witness.update({t: v * scale for t, v in wit.items()})
            next_dim.extend(acc)
        if count == 0:
            break
        stats["dim_sizes"].append(len(next_dim))
        stats["n_accepted"] += len(next_dim)
        prev = sorted(next_dim)
        k += 1

    K = SimplicialComplex(weight, close=False, truncation_dim=max_dim) if build_complex else None
    if not return_detail:
        return K
    return AlphaResult(complex=K, weight=weight, witness=witness,
                       device=str(dev), dtype=str(dt).replace("torch.", ""), stats=stats)


def _iter_candidates(prev: List[Simplex], nbr, k: int, prev_set: set):
    """Sigma_k = (Lazy_{k-1}(X))_k: every (k-1)-face already accepted.

    Generated once each, as tau + {u} with tau = sigma minus its largest vertex,
    so no deduplication pass is needed.
    """
    for tau in prev:
        common = None
        for v in tau:
            common = nbr[v] if common is None else (common & nbr[v])
            if not common:
                break
        if not common:
            continue
        for u in common:
            if u <= tau[-1]:
                continue
            sig = tau + (u,)
            if all(f in prev_set for f in itertools.combinations(sig, k)):
                yield sig

def _candidates(prev, nbr, k, prev_set):
    """Materialized form for callers that need a list; builds use the iterator."""
    return list(_iter_candidates(prev, nbr, k, prev_set))


def _exact_callback(exact_ctx, x, nbrs, Jrows, exact_cache=None):
    """The `exact_fn` handed to `_decide`: re-decide rows of this batch with
    `exact_decide` on the ORIGINAL input, returning c in the solver's units (the
    input's divided by the internal power-of-two scale, squared)."""
    if exact_ctx is None:
        return None
    P0, pw0, rad, scale = exact_ctx

    def exact_fn(rows):
        from fractions import Fraction
        s2 = Fraction(float(scale)) ** 2
        out = []
        geometry = {}
        if exact_cache is not None and len(nbrs) * P0.shape[1] <= 16384:
            if x not in exact_cache:
                if len(exact_cache) >= 4:
                    exact_cache.pop(next(iter(exact_cache)))
                exact_cache[x] = geometry
            geometry = exact_cache[x]
        for i in rows:
            e = _exact_decide_fractions(P0, pw0, x, nbrs, Jrows[i], rad, _geometry=geometry)
            c = None if e["c"] is None else float(e["c"] / s2)
            out.append((e["accept"], c, [float(v) for v in e["lam"]]))
        return out
    return exact_fn


def _packet_equalities(packets):
    """One small-matrix solve across vertices; no replicated neighborhood Grams."""
    matrices, rhs = [], []
    for q in packets:
        B, U, J = q["B"], q["U"], q["Jpos"]
        matrices.append(B[J[:, :, None], J[:, None, :]])
        rhs.append(U[J])
    sizes = [len(x) for x in rhs]
    M, v = torch.cat(matrices), torch.cat(rhs)
    answer = _pinv_detail(M, v, 1e-12 if M.dtype == torch.float64 else 1e-6)
    split = [t.split(sizes) for t in answer]
    return [(matrices[i], rhs[i], *(t[i] for t in split)) for i in range(len(packets))]


def _test_dimension(cands, P, pw_np, adj, a1, k, m_dim, dev, dt, w_max,
                    max_iter, tol, recheck_rel, batch, stats, exact_ctx=None,
                    witnesses=True, gram_cache=None, exact_cache=None):
    """Run the QP for every candidate, grouped by the candidate's smallest vertex.

    `exact_ctx` = (original points, original power or None, radius, the internal
    scale): what the exact solver needs to re-decide a gray-zone candidate from
    the input as given, and to report c in the solver's units.
    """
    by_vertex: Dict[int, List[Simplex]] = {}
    for s in cands:
        by_vertex.setdefault(s[0], []).append(s)

    accepted: List[Simplex] = []
    weight: Dict[Simplex, float] = {}
    witness: Dict[Simplex, np.ndarray] = {}

    packets, packet_bytes = [], 0

    def flush():
        if not packets:
            return
        equalities = _packet_equalities(packets)
        stats["equality_batches"] = stats.get("equality_batches", 0) + 1
        stats["peak_vertices_per_batch"] = max(stats.get("peak_vertices_per_batch", 0),
                                                len({q["x"] for q in packets}))
        for q, equality in zip(packets, equalities):
            res = _decide(q["B"], q["U"], q["Jpos"], q["c1"], q["wm"], max_iter,
                          tol, recheck_rel, q["Bx"], q["Ux"], stats,
                          exact_fn=q["exact_fn"], u_err=q["u_err"], equality=equality,
                          return_lam=witnesses)
            for i, simplex in enumerate(q["sub"]):
                if res["accept"][i]:
                    accepted.append(simplex)
                    weight[simplex] = float(2.0 * res["c"][i] - q["px"])
                    if witnesses:
                        witness[simplex] = P[q["x"]] - res["lam"][i] @ q["Dnp"]
        packets.clear()

    for x, group in by_vertex.items():
        nb = adj[x]
        if len(nb) == 0:
            continue
        pos = {int(v): i for i, v in enumerate(nb)}
        # At the optimum the active constraints span at most m directions, so a
        # working set much wider than m + k is dead weight in the batched eigh.
        # Overflow is not a wrong answer, it is state 3 and a float64 retry at
        # twice the width, so this is safe to tune.
        wm = int(min(len(nb), max(m_dim + k + 2, 8), 64)) if w_max is None else w_max
        Jrows = []
        keep_group = []
        for s in group:
            try:
                Jrows.append([pos[v] for v in s[1:]])
                keep_group.append(s)
            except KeyError:
                continue                        # a vertex left the Cech neighbourhood
        if not Jrows:
            continue
        group = keep_group

        px = float(pw_np[x])
        c1 = (a1 + px) / 2.0
        # B and U are formed ONCE, in float64 from the ORIGINAL coordinates, and the
        # working copy is their rounding. The authority uses them as they are (a
        # float64 solve on float32 inputs would still be a float32 answer). Forming
        # the working copy from a float32 cast of the cloud instead, as the first
        # version did, gave every entry the cast error of coordinates |x| from the
        # origin — eps |x| |D|, not eps |D|^2, ~1e-3 relative on TabPFN layer 1 —
        # which the float32 screen's error term does not see; a rounding of B and U
        # it does. Their own float64 formation error is below that term too: for B,
        # gamma_{m+2} (sum |lambda_i| |D_i|)^2 <= n gamma_{m+2} |lambda|^T|B||lambda|,
        # under 64 eps32 |lambda|^T|B||lambda| for any n below ~7e10 / (m + 2); for U
        # it is absolute where powers cancel, so it is carried as `u_err`.
        idxn = np.asarray(nb, dtype=np.int64)
        Dnp = P[idxn] - P[x]
        cached = None if gram_cache is None else gram_cache.get(x)
        if cached is not None:
            Bx, Ux, B, U, u_err = cached
            stats["gram_cache_hits"] += 1
        else:
            Bx = torch.as_tensor(Dnp @ Dnp.T, dtype=torch.float64)
            Ux = torch.as_tensor(0.5 * (pw_np[idxn] - px - (Dnp * Dnp).sum(1)),
                                 dtype=torch.float64)
            B, U, u_err = Bx, Ux, None
            if dt != torch.float64:
                big = torch.finfo(dt).max / 4
                # a neighbourhood whose B or U the working dtype cannot hold is decided
                # in float64 on the host instead (MPS eigh raises on inf)
                if float(Bx.abs().max()) < big and float(Ux.abs().max()) < big:
                    B, U = Bx.to(dt).to(dev), Ux.to(dt).to(dev)     # cast, then move
                    g64 = 4 * (m_dim + 4) * 2.0 ** -53
                    u_err = torch.as_tensor(0.5 * g64 * (np.abs(pw_np[idxn]) + abs(px)
                                                         + np.diagonal(Bx.numpy())),
                                            dtype=dt, device=dev)
            elif dev.type != "cpu":
                B, U = Bx.to(dev), Ux.to(dev)
            if gram_cache is not None:
                tensors = {id(t): t for t in (Bx, Ux, B, U, u_err) if t is not None}
                size = sum(t.numel() * t.element_size() for t in tensors.values())
                if stats["gram_cache_bytes"] + size <= 64 * 1024**2:
                    gram_cache[x] = (Bx, Ux, B, U, u_err)
                    stats["gram_cache_bytes"] += size

        for lo in range(0, len(group), batch):
            sub = group[lo:lo + batch]
            Jb = Jrows[lo:lo + batch]
            Jpos = torch.as_tensor(np.asarray(Jb, dtype=np.int64), device=B.device)
            # Bound retained matrices; packets never mix device or precision.
            size = sum(t.numel() * t.element_size() for t in (B, U, Bx, Ux))
            if packets and (packet_bytes + size > 64 * 1024**2 or
                            packets[0]["B"].device != B.device or packets[0]["B"].dtype != B.dtype):
                flush()
                packet_bytes = 0
            packets.append(dict(B=B, U=U, Jpos=Jpos, Bx=Bx, Ux=Ux, c1=c1, wm=wm,
                                x=x, sub=sub, px=px, Dnp=Dnp if witnesses else None,
                                exact_fn=_exact_callback(exact_ctx, x, idxn, Jb, exact_cache),
                                u_err=u_err))
            packet_bytes += size
    flush()
    accepted.sort()
    return accepted, weight, witness


def _state_to_how(st: torch.Tensor) -> torch.Tensor:
    """Active-set state -> how the verdict was reached (see `_decide`)."""
    return torch.where(st == 1, 2, torch.where(st == 2, 1, torch.where(st == 4, 4, 0)))


def _decide(B, U, Jpos, c1, w_max, max_iter, tol, recheck_rel, Bx, Ux, stats,
            exact_fn=None, u_err=None, equality=None, return_lam=True):
    """Equality phase on the batch, then the active set, then the float64 authority,
    then the EXACT solver for everything floating point could not decide with a
    margin.

    Which tier may produce a VERDICT depends on the precision. float32 may only
    screen simplices out on a lower bound; everything else is re-decided in float64
    on the CPU. A float64 verdict stands only when it clears a margin. A candidate
    whose verdict sits in the gray zone — a witness at (numerically) the radius, a
    tie with a point outside sigma, a rank decision on a (nearly) degenerate
    simplex — or that did not resolve at all, is decided by `exact_decide` in
    rational arithmetic (through `exact_fn`, which knows the original coordinates).
    Without `exact_fn` such a candidate raises `AlphaUndecided`.

    `how` records how each verdict was reached:
        0 unresolved     1 a lower bound passed c1     2 the optimum c* (vs c1)
        3 no point is equidistant from sigma's vertices
        4 the dependence bound of `_active_set` (state 4)

    `u_err` (float32 path): per neighbour, the absolute float64 formation error of
    U, which the float32 screen adds to its own error term.
    """
    dev, dt = B.device, B.dtype
    nb_, k = Jpos.shape
    n = B.shape[0]
    rtol = 1e-12 if dt == torch.float64 else 1e-6
    big = float(np.sqrt(torch.finfo(dt).max))
    # the same relative residual tolerance as the active set (see `_active_set`)
    tol_v = tol * torch.clamp(torch.diagonal(B).max(), min=torch.finfo(dt).tiny) ** 0.5
    exact = dt == torch.float64
    cert_dev = dev if exact and dev.type == "cuda" else torch.device("cpu")
    margin = recheck_rel * max(1.0, abs(c1))

    # --- equality phase: the witness of the unrestricted circumcentre ---------
    if equality is None:
        Bjj = B[Jpos[:, :, None], Jpos[:, None, :]]
        Uj = U[Jpos]
        lamJ, consistent, rel_eq, cut_eq = _pinv_detail(Bjj, Uj, rtol)
    else:
        Bjj, Uj, lamJ, consistent, rel_eq, cut_eq = equality
    # the dual objective AT lamJ — a valid lower bound on c* for any lamJ. (The
    # shortcut 1/2 lamJ.U_J assumes B_JJ lamJ = U_J exactly, and on an
    # ill-conditioned block the solve's residual made it overshoot c*.)
    c0 = (lamJ * Uj).sum(1) - 0.5 * (lamJ * torch.einsum("bij,bj->bi", Bjj, lamJ)).sum(1)
    lam = torch.zeros((nb_, n), dtype=dt, device=dev)
    lam.scatter_(1, Jpos, lamJ)
    resid = U[None, :] - lam @ B
    in_j = torch.zeros((nb_, n), dtype=torch.bool, device=dev)
    in_j.scatter_(1, Jpos, True)
    maxviol = resid.masked_fill(in_j, -big).max(dim=1).values

    accept = torch.zeros((nb_,), dtype=torch.bool, device=dev)
    c_out = c0.clone()
    lam_out = lam
    how = torch.zeros((nb_,), dtype=torch.long, device=cert_dev)
    # float64 facts about each row's equality block and working set, for the
    # gray-zone filter
    rel64 = torch.zeros((nb_,), dtype=torch.float64, device=cert_dev)
    cut64 = torch.zeros((nb_,), dtype=torch.bool, device=cert_dev)
    ratio64 = torch.full((nb_,), float("inf"), dtype=torch.float64, device=cert_dev)

    # The one verdict float32 is allowed to reach on its own. c0 is a LOWER bound
    # on c* (lambda = (lambda_J, 0) is dual feasible), so c0 > c1 rules sigma out
    # whatever happens later; widening the test by `margin` covers the working
    # precision's error in c0 itself. Everything else — every acceptance, every
    # infeasibility claim — is decided in float64, because a float32 verdict on a
    # comparison of two squared lengths is the `det J` mistake of
    # open_questions.md R10 wearing different clothes.
    if exact:
        screened = consistent & (c0 > c1 + margin)
    else:
        # in float32 the bound is itself computed with an error of order
        # eps |lambda|^T (|U| + |B| |lambda|); a screen must clear it
        aJ = lamJ.abs()
        err = 64 * torch.finfo(dt).eps * ((aJ * Uj.abs()).sum(1) + (
            aJ * torch.einsum("bij,bj->bi", Bjj.abs(), aJ)).sum(1))
        if u_err is not None:
            err = err + (aJ * u_err[Jpos]).sum(1)
        screened = consistent & (c0 - err > c1 + margin)
    stats["n_screened"] += int(screened.sum())
    how[screened.to(cert_dev)] = 1

    fallback = []
    if exact:
        rel64, cut64 = rel_eq.to(cert_dev).double(), cut_eq.to(cert_dev)
        how[(~consistent).to(cert_dev)] = 3
        clean = consistent & (maxviol <= tol_v)   # circumcentre already lies in V_sigma
        accept = clean & (~screened) & (c0 <= c1)
        how[(clean & (~screened)).to(cert_dev)] = 2
        stats["n_equality_only"] += int((clean & (~screened)).sum())
        idx = torch.nonzero((~clean) & (~screened) & consistent, as_tuple=False).flatten()
    else:
        # the active set runs purely as a screen: only its lower-bound rejections
        # (state 2, widened by `margin`) are kept, and nothing is accepted here —
        # not even "no equidistant point", which is a float64 decision below.
        idx = torch.nonzero(~screened, as_tuple=False).flatten()

    if idx.numel():
        stats["n_active_set"] += int(idx.numel())
        per_row = 8 * (6 * w_max * w_max + 12 * n)
        scratch_budget = 32 * 1024**2
        if dev.type == "cuda":
            scratch_budget = min(256 * 1024**2, torch.cuda.get_device_properties(dev).total_memory // 64)
        active_batch = max(1, min(4096 if dev.type == "cuda" else 512,
                                  scratch_budget // max(1, per_row)))
        for lo in range(0, idx.numel(), active_batch):
            sl = idx[lo:lo + active_batch]
            ok_rows = consistent[sl]
            dg: dict = {}
            st, c_as, lam_as = _active_set(B, U, Jpos[sl], c1, w_max, max_iter, tol,
                                           lam_init=lam[sl],
                                           bound_margin=0.0 if exact else margin, diag=dg,
                                           u_err=u_err)
            if exact:
                ratio64[sl.to(cert_dev)] = dg["min_ratio"].to(cert_dev).double()
            if not exact:
                # a row whose equality block was inconsistent in float32 has no
                # meaningful dual start; it goes to the float64 authority as is
                st = torch.where(ok_rows, st, torch.zeros_like(st))
            c_out[sl] = c_as
            lam_out[sl] = lam_as
            if exact:
                accept[sl] = (st == 1) & (c_as <= c1)
                how[sl.to(cert_dev)] = _state_to_how(st).to(cert_dev)
                fallback.append(sl[(st != 1) & (st != 2) & (st != 4)])
            else:
                stats["n_screened"] += int((st == 2).sum())
                how[sl.to(cert_dev)] = torch.where(st == 2, 1, 0).to(cert_dev)
                fallback.append(sl[st != 2])

    # --- float64 CPU authority ----------------------------------------------
    # Same algorithm, float64 from the ORIGINAL coordinates, a bigger budget. Its
    # own equality phase first: "no equidistant point" is a float64 verdict.
    fb = [f for f in fallback if f.numel()]
    auth = None
    if fb:
        fb = torch.unique(torch.cat(fb)).cpu()
        stats["n_exact_fallback"] += int(fb.numel())
        J64 = Jpos[fb.to(dev)].cpu()
        lamJ64, ok64, r64, c_64 = _pinv_detail(Bx[J64[:, :, None], J64[:, None, :]], Ux[J64], 1e-12)
        rel64[fb.to(cert_dev)], cut64[fb.to(cert_dev)] = r64.to(cert_dev), c_64.to(cert_dev)
        how[fb[~ok64].to(cert_dev)] = 3
        accept[fb[~ok64].to(dev)] = False
        rows = fb[ok64]
        if rows.numel():
            J_ok = J64[ok64]
            lam0 = torch.zeros((rows.numel(), n), dtype=torch.float64)
            lam0.scatter_(1, J_ok, lamJ64[ok64])
            dg = {}
            st, c_ex, lam_ex = _active_set(Bx, Ux, J_ok, c1, min(n, 2 * w_max),
                                           8 * max_iter, 1e-11, lam_init=lam0, diag=dg)
            ratio64[rows.to(cert_dev)] = dg["min_ratio"].to(cert_dev).double()
            rd = rows.to(dev)
            accept[rd] = ((st == 1) & (c_ex <= c1)).to(dev)
            c_out[rd] = c_ex.to(dt).to(dev)
            lam_out[rd] = lam_ex.to(dt).to(dev)
            how[rows.to(cert_dev)] = _state_to_how(st).to(cert_dev)
            auth = (rows, c_ex, lam_ex)

    # --- the gray zone ---------------------------------------------------------
    # Margins are measured in float64, against the size of the terms the decisive
    # numbers are made of.
    # The error scale of a computed B lambda is |B| |lambda| — the size of the terms
    # BEFORE they cancel. On a flat simplex lambda is huge and B lambda ~ U is
    # tiny, so measuring the margins against |B lambda| (after cancellation)
    # would call a rounding artefact a margin. It also covers the input's own
    # rounding (B and U are formed from rounded differences), which has the same
    # shape. Margins are 1e-9 of these scales: seven orders above float64's
    # resolution.
    #
    # Certification stays in float64 on CUDA when possible; CPU handles MPS
    # and float32 authority results. The authority's c and
    # lambda are taken as IT computed them, not as their rounding into the working
    # dtype. Reading them back from float32 (as the first version did) rounded c by
    # ~3e-8 c1, past both 1e-9 bands: an exact tie (c* = c1) then fell on either
    # side of the radius, outside the gray zone, and 40 of 167 constructed ties were
    # decided wrong on the float32 path. (Cast before moving, too: MPS has no
    # float64, so `.double()` on an MPS tensor raises — which is why `qp_device=
    # "mps"` crashed here from the day it was added.)
    lam64 = lam_out.to(cert_dev).double()
    c64 = c_out.to(cert_dev).double()
    if auth is not None:
        lam64[auth[0].to(cert_dev)] = auth[2].to(cert_dev)
        c64[auth[0].to(cert_dev)] = auth[1].to(cert_dev)
    Bcert, Ucert = (B, U) if cert_dev.type == "cuda" else (Bx, Ux)
    Bl = lam64 @ Bcert
    res64 = Ucert[None, :] - Bl
    absBl = lam64.abs() @ Bcert.abs()                          # |lambda| |B|
    cscale = ((lam64.abs() * Ucert.abs()[None, :]).sum(1) + (lam64.abs() * absBl).sum(1))
    cscale = torch.clamp(cscale, min=max(abs(c1), 1e-300))
    near_radius = (c64 - c1).abs() <= 1e-9 * cscale
    inJ = torch.zeros((nb_, n), dtype=torch.bool, device=cert_dev)
    inJ.scatter_(1, Jpos.to(cert_dev), True)
    off = (~inJ) & (lam64 == 0)
    vscale = torch.clamp(Ucert.abs()[None, :] + absBl, min=1e-300)   # per constraint
    tie = (res64 > -1e-9 * vscale).masked_fill(~off, False).any(1)
    # "no equidistant point" (how 3) is always a rank decision — an eigenvalue of
    # B_JJ was cut — and a cut eigenvalue can be a genuine one of a very flat
    # simplex (points near a plane in a wider space: relative eigenvalue 1e-12 at a
    # noise of 1e-6). So it is never a float verdict.
    # An optimum or a dependence verdict reached through an ill-conditioned solve
    # (the equality block's relative residual, or a working-set member that entered
    # nearly dependent) carries errors past the margins above: exact too. Lower
    # bounds are exempt — the dual objective bounds c* at ANY dual-feasible point,
    # however inaccurately that point was solved for.
    ill = (rel64 > 1e-10) | (ratio64 < 1e-6)
    gray = ((how == 0)
            | ((how == 1) & near_radius)
            | ((how == 2) & (near_radius | tie | cut64 | ill))
            | (how == 3)
            | ((how == 4) & ill))
    gi = torch.nonzero(gray, as_tuple=False).flatten().tolist()
    if gi:
        stats["n_undecided"] += int((how == 0).sum())
        if exact_fn is None:
            raise AlphaUndecided(
                f"{len(gi)} candidate simplices could not be decided in floating point "
                f"with a margin, and no exact solver was supplied.")
        stats["n_exact_rational"] = stats.get("n_exact_rational", 0) + len(gi)
        for i, (acc_i, c_i, lam_i) in zip(gi, exact_fn(gi)):
            accept[i] = bool(acc_i)
            c64[i] = float(c_i) if c_i is not None else float("inf")
            lam64[i] = torch.as_tensor(np.asarray(lam_i, dtype=np.float64), device=cert_dev)

    return dict(accept=accept.cpu().numpy(), c=c64.cpu().numpy(),
                lam=lam64.cpu().numpy() if return_lam else None)


# =====================================================================================
# THE BATCHED PIPELINE (19 Nov 2026): one solve per dimension
# =====================================================================================
#
# "One system for the whole complex" is not literally possible — every candidate is
# its own QP, with its own equality block and its own active set — but it is one
# BATCH per dimension. The reference above groups candidates by their smallest vertex
# x and runs `_decide` per vertex packet: tens of rows at a time, each active-set step
# dozens of tiny kernels and host syncs, so on a GPU the launch overhead was the run
# (5.4 h for one table on the H200) and on a CPU the Python per packet was most of it.
# Here every candidate of dimension k, across all vertices, goes through ONE pipeline:
#
#   * candidates: (Lazy_{k-1})_k as array joins (`_candidates_batched`): two accepted
#     (k-1)-simplices with the same first k-1 vertices give one candidate, kept when
#     its other k-1 facets are accepted too (mixed-radix keys + searchsorted). The
#     same set as `_iter_candidates` (see there for why the common-neighbour test is
#     implied for k >= 2), on the QP's device;
#   * Grams: B_x and U_x of every vertex in a chunk, padded to the chunk's largest
#     neighbourhood (`_Grams`), in float64 from the scaled ORIGINAL coordinates, as
#     before: per vertex in NumPy on the CPU (bit for bit the reference's), one
#     batched matmul on CUDA. Padding columns are inert: B = U = 0 there and they
#     are masked out of every max, every tie test and every violation search;
#   * every row carries its vertex's parameters (c1, s^2, w_max, the margins), so
#     the equality phase, the active set (`_active_set_rows`, with the live rows
#     compacted every iteration so the batch never pays for its slowest member),
#     the float64 authority and the gray-zone filter (`_decide_rows`) run once per
#     chunk instead of once per vertex. Chunks are sized by `mem_budget`;
#   * the gray zone is collected per chunk, grouped by vertex (one integer geometry
#     per vertex), and decided by `exact_decide`;
#   * the output is arrays per dimension (simplices, weights, optionally
#     witnesses), and the complex is built from them (`SimplicialComplex.
#     from_sorted_arrays`).
#
# WHY THE OUTPUT IS THE SAME. The pipeline is the reference's algorithm row by row:
# the same equality phase, the same Goldfarb-Idnani steps with the same per-vertex
# tolerances (`tol * s`, `eps_dep`, the bucketed working-set solve with the same s^2
# padding and eigenvalue floors), the same thresholds (formed in float64 and rounded
# to the working dtype exactly as Python scalars are), the same float64 authority
# budget (2 w_max, 8 max_iter), and the same verdict rules: float32 may only reject on
# a margin-widened lower bound; a float64 verdict stands only outside the 1e-9 gray
# zone (radius, ties, cut eigenvalues, ill-conditioned solves); everything else is
# decided in exact arithmetic. What differs is the ORDER of floating-point sums
# (B lambda over the working set instead of a dense matmul; on CUDA the Gram's own
# summation order), i.e. differences of a few ulps, seven orders below the margins:
# a verdict either clears its margin in both or is sent to the exact solver, whose
# answer is the answer. So the simplices are identical and the weights agree to
# float64 rounding; `tests/test_alpha.py` and docs/findings/alpha_dual_gpu_2026-11-19
# check it against the reference on generic, weighted, flat and degenerate input.
#
# CUDA stays lazy: nothing here runs at import; the device is resolved per call.

_GATHER_BYTES = 64 * 1024 ** 2     # scratch for one block of gathered Gram rows (x16 on CUDA)
_GRAM_BATCHED_MATMUL = None        # None: the batched Gram matmul on CUDA only (tests set True)


def _sync(dev: torch.device):
    """Wait for the device, so a stage's wall time is its own (CUDA is asynchronous)."""
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _default_mem_budget(dev: torch.device) -> int:
    """Chunk budget of the batched pipeline. The peak is about twice the budget (16 GiB
    at the 8.75 GiB default on a 70 GiB H200 slice, 19 Nov 2026). Processes that share
    one GPU (notebook 3's forked workers) divide it: `DUALALPHA_GPU_SHARE` = their number.

    The default follows the device (min(16 GiB, total / 8): 8.75 GiB on the 70 GiB slice, 16 GiB on a
    full H200). The chunking changes no simplex, only the last bits of the weights (see "GPU memory"
    below), so a launch that must chunk exactly as a run on another device did pins the budget with
    `DUALALPHA_MEM_BUDGET_GIB` (e.g. 8.75 for the slice's)."""
    share = max(1, int(os.environ.get("DUALALPHA_GPU_SHARE", "1") or 1))
    if dev.type == "cuda":
        pinned = os.environ.get("DUALALPHA_MEM_BUDGET_GIB", "").strip()
        if pinned:       # the whole budget in GiB (before the division among workers): to repeat another device's chunks
            return int(float(pinned) * 1024 ** 3) // share
        total = torch.cuda.get_device_properties(dev).total_memory
        return int(min(16 * 1024 ** 3, total // 8) // share)
    return 512 * 1024 ** 2


# ------------------------------------------------- GPU memory: bounds, release, OOM retry
#
# Why a worker's GPU use far exceeded its chunk budget (Flautim, 24 Nov 2026: 9-20 GB per
# worker against ~2.2 GiB of budget): (1) the budget bounds only the chunk loop of
# `_solve_dimension`; a dimension's candidate rows (`cand`, plus `torch.cat` of its parts),
# their neighbour positions (`q`, `pos`, the gathered keys, `Jall`) and the accepted rows
# live beside it unbudgeted, ~(k+1) x 8 B x 5 per candidate: 3-4 GB at 20 M candidates of
# dimension 4; (2) PyTorch's caching allocator keeps every freed block RESERVED for the
# process, at its high-water mark, fragmented by chunk shapes that change with the
# neighbourhood width: another process cannot use it, and a process frees its own cache
# only when one of ITS allocations fails; (3) the CUDA context and cuBLAS/cuSOLVER
# workspaces, ~0.5-1 GB a process. So four workers' reserved high-water marks add up
# to the whole slice, and whichever allocates next fails — in the MIG container through
# the allocator's OOM report, which asserts on NVML (`NVML_SUCCESS == r INTERNAL ASSERT
# FAILED`), a plain RuntimeError, not torch.OutOfMemoryError. (On CUDA `_Grams` caches
# nothing: the failure in `ctx["grams"].get` of 24 Nov was only where a chunk's largest
# single tensor, B = V x w x w float64, is allocated.) Measured 25 Nov 2026 on the slice:
# a build peaks at 2.2-4.3x its chunk budget, and a worker that keeps its cache holds
# its peak (9.5 GiB at the 2.18 GiB budget) between builds.
#
# The bound: `cap_process_memory(fraction)` (notebook 3's workers: about 0.92 / workers)
# makes the allocator itself refuse past the cap, so a worker only ever fails on its own
# use, after releasing its own cache; the chunk budget is cut to the headroom left under
# the cap when `DUALALPHA_LIVE_BUDGET=1` (`_live_budget`: it accounts the unbudgeted
# candidate arrays already allocated; off by default, see there); the cache is released after every build (`DUALALPHA_EMPTY_CACHE`, default on
# when workers share the GPU) so the other workers can use it; and a build that still
# fails for memory is rebuilt with half the chunk budget (`alpha_complex_dual`), down to
# `_OOM_MIN_BUDGET`. Chunk sizes change no verdict (the rows are decided independently),
# only the weights' last bits (2e-8 relative at worst, measured): a retried build is logged.

_OOM_MIN_BUDGET = 64 * 1024 ** 2
_OOM_MARKERS = ("CUDA out of memory", "CUDA error: out of memory", "NVML_SUCCESS == r",
                "CUBLAS_STATUS_ALLOC_FAILED", "CUSOLVER_STATUS_ALLOC_FAILED",
                "cudaErrorMemoryAllocation")
OOM_EVENTS: List[dict] = []          # one record per retried build, this process
_PROCESS_CAP: Dict[int, int] = {}    # device index -> bytes (`cap_process_memory`)


def is_cuda_oom(exc: BaseException) -> bool:
    """A GPU allocation failure, in any of the forms it takes: torch.OutOfMemoryError,
    the allocator's NVML assert when NVML is not permitted (MIG containers), a cuBLAS /
    cuSOLVER workspace that could not be allocated."""
    oom_t = getattr(torch, "OutOfMemoryError", None) or getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_t is not None and isinstance(exc, oom_t):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc)
    return any(m in msg for m in _OOM_MARKERS)


def cap_process_memory(fraction: float, device=None) -> Optional[int]:
    """Cap this process's CUDA allocations at `fraction` of the device (the allocator
    refuses past it, after releasing this process's own cached blocks); returns the cap
    in bytes, or None without CUDA. Initialises CUDA: call it in a worker, not in a
    parent that forks."""
    if not torch.cuda.is_available():
        return None
    dev = torch.device("cuda") if device is None else torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    torch.cuda.set_per_process_memory_fraction(float(fraction), idx)
    cap = int(float(fraction) * torch.cuda.get_device_properties(idx).total_memory)
    _PROCESS_CAP[idx] = cap
    return cap


def release_cuda_cache() -> None:
    """Return this process's cached, unused GPU blocks to the device (no-op without an
    initialised CUDA). Only blocks no tensor references are released."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def _empty_cache_after_build() -> bool:
    v = os.environ.get("DUALALPHA_EMPTY_CACHE", "").strip()
    if v:
        return v not in ("0", "false", "no")
    return int(os.environ.get("DUALALPHA_GPU_SHARE", "1") or 1) > 1


def _live_budget(budget: int, dev: torch.device) -> int:
    """The chunk budget, cut to what is left under this process's cap (the arrays
    already allocated — a dimension's candidates, positions, accepted rows — included):
    a quarter of 80 % of the headroom, since a build peaks at 2.2-4.3x its chunk budget
    (measured on the H200 slice, 25 Nov 2026: 4.9-9.4 GiB allocated at the 2.18 GiB
    budget of four workers, on 0.27-1.7 M simplex rungs of naitzat_d1 states; the working-
    set solves and `_rows_times`' 1 GiB gather blocks are not in the chunk plan).

    Off unless `DUALALPHA_LIVE_BUDGET=1`: the chunking changes no simplex but does change
    the weights' last bits (measured on the slice: up to 2e-8 relative at 1/3 of the
    budget, every simplex the same), and a budget read off the allocator's state would
    make them depend on what else the process holds. By default the budget is fixed and
    only a build that fails is rebuilt smaller (logged in `OOM_EVENTS`)."""
    if dev.type != "cuda" or os.environ.get("DUALALPHA_LIVE_BUDGET", "0") in ("", "0"):
        return budget
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cap = _PROCESS_CAP.get(idx)
    if cap is None:
        return budget
    head = cap - torch.cuda.memory_allocated(idx)
    return int(max(_OOM_MIN_BUDGET // 4, min(budget, int(0.8 * head) // 4)))


def _row_keys(rows: torch.Tensor, base: int) -> Optional[torch.Tensor]:
    """Mixed-radix int64 key of each row (entries in [0, base)); key order is the
    lexicographic order of the rows. None when base^k would overflow int64."""
    k = rows.shape[1]
    if base ** max(k, 1) > (1 << 62):
        return None
    if k == 0:
        return torch.zeros(rows.shape[0], dtype=torch.long, device=rows.device)
    key = rows[:, 0].clone()
    for j in range(1, k):
        key = key * base + rows[:, j]
    return key


def _void_rows(a: np.ndarray) -> np.ndarray:
    """Rows of a non-negative int array as single big-endian byte strings: their byte
    order (what NumPy sorts and searches void arrays by) is the lexicographic order."""
    a = np.ascontiguousarray(np.asarray(a, dtype=">i8"))
    return a.view(np.dtype((np.void, 8 * max(a.shape[1], 1)))).ravel() if a.shape[1] else \
        np.zeros(a.shape[0], dtype=np.dtype((np.void, 8)))


def _lex_order(rows: torch.Tensor, base: int) -> torch.Tensor:
    """Permutation sorting the rows lexicographically."""
    key = _row_keys(rows, base)
    if key is not None:
        return torch.argsort(key, stable=True)
    v = _void_rows(rows.cpu().numpy())
    return torch.as_tensor(np.argsort(v, kind="stable"), device=rows.device)


class _RowSet:
    """Membership of k-tuples in a set of k-tuples (rows sorted lexicographically)."""

    def __init__(self, rows: torch.Tensor, base: int):
        self.base = base
        self.keys = _row_keys(rows, base)
        self.void = None if self.keys is not None else _void_rows(rows.cpu().numpy())

    def contains(self, q: torch.Tensor) -> torch.Tensor:
        if self.keys is not None:
            if self.keys.numel() == 0:
                return torch.zeros(q.shape[0], dtype=torch.bool, device=q.device)
            qk = _row_keys(q, self.base)
            pos = torch.searchsorted(self.keys, qk).clamp(max=self.keys.numel() - 1)
            return self.keys[pos] == qk
        if len(self.void) == 0:
            return torch.zeros(q.shape[0], dtype=torch.bool, device=q.device)
        qv = _void_rows(q.cpu().numpy())
        pos = np.clip(np.searchsorted(self.void, qv), 0, len(self.void) - 1)
        return torch.as_tensor(self.void[pos] == qv, device=q.device)


def _candidates_batched(prev: torch.Tensor, k: int, N: int, indptr: torch.Tensor,
                        indices: torch.Tensor, alive: torch.Tensor,
                        pair_chunk: int = 1 << 20):
    """(Lazy_{k-1})_k as arrays: yields (c, k + 1) int64 chunks of the k-simplices
    all of whose (k-1)-faces are in `prev` ((M, k), sorted lexicographically), in
    lexicographic order, each generated once. No more than ~`pair_chunk` joined
    pairs are held at a time, so a budget can stop the enumeration early.

    k = 1: the Cech edges (x, u), x < u, both endpoints accepted vertices (`alive`).
    k >= 2: sigma = pre + (a, b) for pre + (a,), pre + (b,) in prev, a < b — the
    facets without b and without a — kept when the other k - 1 facets are in prev."""
    dev = prev.device
    if k == 1:
        deg = indptr[1:] - indptr[:-1]
        row = torch.repeat_interleave(torch.arange(N, device=dev), deg)
        keep = (indices > row) & alive[row] & alive[indices]
        yield torch.stack([row[keep], indices[keep]], 1)
        return
    M = prev.shape[0]
    if M < 2:
        return
    members = _RowSet(prev, N)
    new = torch.ones(M, dtype=torch.bool, device=dev)
    new[1:] = (prev[1:, :k - 1] != prev[:-1, :k - 1]).any(1)
    gid = torch.cumsum(new.long(), 0) - 1
    starts = torch.nonzero(new, as_tuple=False).flatten()
    ends = torch.cat([starts[1:], torch.tensor([M], device=dev)])
    cnt = ends[gid] - 1 - torch.arange(M, device=dev)        # partners after row i
    cum = torch.cumsum(cnt, 0).cpu().numpy()
    i = 0
    while i < M:
        base = int(cum[i - 1]) if i else 0
        j = int(np.searchsorted(cum, base + pair_chunk, side="right"))
        j = min(M, max(j, i + 1))
        npairs = int(cum[j - 1]) - base
        if npairs:
            c = cnt[i:j]
            first = torch.repeat_interleave(torch.arange(i, j, device=dev), c)
            excl = torch.cumsum(c, 0) - c
            second = first + 1 + (torch.arange(npairs, device=dev)
                                  - torch.repeat_interleave(excl, c))
            cand = torch.cat([prev[first], prev[second, k - 1:]], 1)
            ok = torch.ones(npairs, dtype=torch.bool, device=dev)
            for drop in range(k - 1):
                ok &= members.contains(torch.cat([cand[:, :drop], cand[:, drop + 1:]], 1))
            yield cand[ok]
        i = j


class _Grams:
    """B_x = D D^T and U_x (D = the neighbours minus x, in the scaled float64 input) of
    a set of vertices, padded to a common width with zeros, in float64 on `dev64`.

    On the CPU each vertex's block is the reference's own NumPy product (bit for
    bit), cached across dimensions up to `cache_bytes`; on CUDA one batched matmul
    per group of vertices (exactly symmetric: the lower triangle mirrored), cheap
    enough to recompute in every dimension."""

    def __init__(self, P, pw, indptr, indices, dev64, cache_bytes, scratch_bytes,
                 batched_matmul=None):
        self.P, self.pw = P, pw
        self.indptr, self.indices = indptr, indices
        self.deg = np.diff(indptr)
        self.dev64 = dev64
        self.cache, self.cache_bytes, self.budget = {}, 0, cache_bytes
        self.hits = 0
        self.scratch = scratch_bytes
        # the batched matmul is the CUDA path; `batched_matmul=True` runs it on the CPU
        # too (`tests/test_alpha.py` checks it there against the per-vertex blocks)
        self.bmm = dev64.type == "cuda" if batched_matmul is None else bool(batched_matmul)
        if self.bmm:
            self.Pd = torch.as_tensor(P, device=dev64)
            self.pwd = torch.as_tensor(pw, device=dev64)

    def nbr_index(self, verts: np.ndarray, width: int) -> np.ndarray:
        """(V, width) global neighbour ids, padded with the vertex itself."""
        d = self.deg[verts]
        cols = np.arange(width)[None, :]
        flat = np.minimum(self.indptr[verts][:, None] + cols, max(len(self.indices) - 1, 0))
        out = self.indices[flat] if len(self.indices) else np.zeros((len(verts), width), np.int64)
        return np.where(cols < d[:, None], out, verts[:, None])

    def get(self, verts: np.ndarray, width: int):
        V = len(verts)
        if self.bmm:
            m = self.P.shape[1]
            B = torch.empty((V, width, width), dtype=torch.float64, device=self.dev64)
            U = torch.empty((V, width), dtype=torch.float64, device=self.dev64)
            pwn = torch.empty((V, width), dtype=torch.float64, device=self.dev64)
            I_all = torch.as_tensor(self.nbr_index(verts, width), device=self.dev64)
            v_all = torch.as_tensor(verts, device=self.dev64)
            step = max(1, self.scratch // max(1, 8 * width * (m + width)))
            for a in range(0, V, step):
                I, v = I_all[a:a + step], v_all[a:a + step]
                D = self.Pd[I] - self.Pd[v][:, None, :]
                G = D @ D.mT
                B[a:a + step] = torch.tril(G) + torch.tril(G, -1).mT
                pn = self.pwd[I]
                U[a:a + step] = 0.5 * (pn - self.pwd[v][:, None] - (D * D).sum(2))
                pwn[a:a + step] = pn
            pad = torch.arange(width, device=self.dev64)[None, :] >= \
                torch.as_tensor(self.deg[verts], device=self.dev64)[:, None]
            return B, U, pwn.masked_fill(pad, 0.0), pad
        B = np.zeros((V, width, width))
        U = np.zeros((V, width))
        pwn = np.zeros((V, width))
        for i, x in enumerate(verts.tolist()):
            nb = self.indices[self.indptr[x]:self.indptr[x + 1]]
            hit = self.cache.get(x)
            if hit is None:
                px = float(self.pw[x])
                Dnp = self.P[nb] - self.P[x]
                hit = (Dnp @ Dnp.T, 0.5 * (self.pw[nb] - px - (Dnp * Dnp).sum(1)))
                size = hit[0].nbytes + hit[1].nbytes
                if self.cache_bytes + size <= self.budget:
                    self.cache[x] = hit
                    self.cache_bytes += size
            else:
                self.hits += 1
            d = len(nb)
            B[i, :d, :d] = hit[0]
            U[i, :d] = hit[1]
            pwn[i, :d] = self.pw[nb]
        pad = np.arange(width)[None, :] >= self.deg[verts][:, None]
        return (torch.from_numpy(B), torch.from_numpy(U), torch.from_numpy(pwn),
                torch.from_numpy(pad))


def _rows_times(B: torch.Tensor, vrow: torch.Tensor, cols: torch.Tensor, coef: torch.Tensor,
                absolute: bool = False):
    """sum_s coef[b, s] B[vrow[b], cols[b, s], :] (and with `absolute` also
    sum_s |coef| |B[...]|): lambda B over a row's support, one gathered row of B
    per slot instead of a dense (n x n) product per candidate."""
    nb = vrow.shape[0]
    V, n = B.shape[0], B.shape[-1]
    S = cols.shape[1]
    if S == 0 or nb == 0:
        out = torch.zeros((nb, n), dtype=B.dtype, device=B.device)
        return out, (torch.zeros_like(out) if absolute else None)
    out = torch.empty((nb, n), dtype=B.dtype, device=B.device)
    aout = torch.empty((nb, n), dtype=B.dtype, device=B.device) if absolute else None
    flat = B.reshape(V * n, n)
    room = _GATHER_BYTES * (16 if B.device.type == "cuda" else 1)
    step = max(1, room // max(1, 8 * S * n))
    for a in range(0, nb, step):
        idx = (vrow[a:a + step, None] * n + cols[a:a + step]).reshape(-1)
        G = flat.index_select(0, idx).view(-1, S, n)          # the rows of B on the support
        if _CANON_WIDTH:
            # a sum over the support axis (not a bmm): its order is the slot order, so
            # zero-padded slots (S is the batch's widest support) change no bit
            c = coef[a:a + step, :, None]
            out[a:a + step] = (c * G).sum(1)
            if absolute:
                aout[a:a + step] = (c.abs() * G.abs()).sum(1)
        else:
            c = coef[a:a + step, None, :]
            out[a:a + step] = torch.bmm(c, G).squeeze(1)
            if absolute:
                aout[a:a + step] = torch.bmm(c.abs(), G.abs()).squeeze(1)
    return out, aout


def _support(lam: torch.Tensor):
    """(cols, coef): the columns where lam is nonzero (NaN included), compacted to the
    left, and lam there; zero-padded. Works on any device (cumsum + scatter)."""
    if lam.device.type == "mps":                    # int64 cumsum: done on the host
        cols, coef = _support(lam.cpu())
        return cols.to(lam.device), coef.to(lam.device)
    nb, n = lam.shape
    nz = lam != 0
    S = int(nz.sum(1).max()) if nb and n else 0
    if S == 0:
        return (torch.zeros((nb, 0), dtype=torch.long, device=lam.device),
                torch.zeros((nb, 0), dtype=lam.dtype, device=lam.device))
    pos = torch.cumsum(nz.long(), 1) - 1
    pos = torch.where(nz, pos, torch.full_like(pos, S))       # zeros go to a dump column
    cols = torch.zeros((nb, S + 1), dtype=torch.long, device=lam.device)
    cols.scatter_(1, pos, torch.arange(n, device=lam.device).expand(nb, n).contiguous())
    cols = cols[:, :S]
    live = torch.arange(S, device=lam.device)[None, :] < nz.sum(1, keepdim=True)
    cols = torch.where(live, cols, torch.zeros_like(cols))
    coef = torch.where(live, lam.gather(1, cols), torch.zeros((), dtype=lam.dtype,
                                                               device=lam.device))
    return cols, coef


def _ws_solve_rows(B, vrow, wid, counts, pcur, s2, width, rtol):
    """`_working_set_solve` for rows of many vertices: r = B_WW^+ B_Wp, each row's
    working set bucketed by the capacities its vertex's packet would have used
    (min(width, 8, 16, 32, ...)), padded with s^2 I, eigenvalue floor s^2 below
    the full width — the reference's numbers, row for row."""
    nl, Wc = wid.shape
    result = torch.zeros((nl, Wc), dtype=B.dtype, device=B.device)
    if nl == 0:
        return result
    cap = torch.full_like(counts, 8)
    for _ in range(max(1, int(np.ceil(np.log2(max(Wc, 8) / 8))) + 1)):
        cap = torch.where(cap < counts, cap * 2, cap)
    cap = torch.minimum(cap, width)
    use = counts > 0
    for capacity in np.unique(cap[use].cpu().numpy()).tolist():
        ids = torch.nonzero(use & (cap == capacity), as_tuple=False).flatten()
        W = wid[ids, :capacity]
        v = vrow[ids]
        active = torch.arange(capacity, device=B.device)[None, :] < counts[ids, None]
        M = B[v[:, None, None], W[:, :, None], W[:, None, :]]
        pad = s2[ids, None, None] * torch.eye(capacity, dtype=B.dtype, device=B.device)[None]
        M = torch.where(active[:, :, None] & active[:, None, :], M, pad)
        rhs = B[v[:, None], W, pcur[ids, None]] * active
        floor = torch.where(capacity < width[ids], s2[ids], torch.zeros_like(s2[ids]))[:, None]
        r, _ = _batched_pinv_solve(M, rhs, rtol, scale_floor=floor)
        result[ids, :capacity] = r * active
    return result


def _active_set_rows(B, U, pad, vrow, Jpos, thr, w_max, max_iter, tol, lam_init, s2v,
                     diag=None, u_err=None):
    """`_active_set` for rows of many vertices at once (see there for the method and
    the states). B (V, n, n), U (V, n), pad (V, n) are the chunk's Grams in the
    working dtype; row b solves vertex vrow[b]'s QP with equality block Jpos[b],
    threshold thr[b] = c1 + bound_margin + tol (in the working dtype, as the
    reference's Python scalar is), working-set width w_max[b], from lam_init[b].

    Rows that finish leave the batch (stream compaction), and lambda B is formed
    over each row's support (the working set and the constraint being added; it is
    exactly zero elsewhere), not as a dense product."""
    dev, dt = B.device, B.dtype
    nb, k = Jpos.shape
    n = B.shape[-1]
    big = float(np.sqrt(torch.finfo(dt).max))
    tiny = torch.finfo(dt).tiny
    rtol = 1e-12 if dt == torch.float64 else 1e-6
    eps_dep = 1e-10 if dt == torch.float64 else 1e-5
    eps = torch.finfo(dt).eps
    s2 = s2v[vrow]
    tol_v = tol * s2 ** 0.5
    Wc = max(int(w_max.max()) if nb else k, k, 1)
    if _CANON_WIDTH and nb:
        # chunks hold one canonical width n, and w_max = min(degree, cap) per row, so
        # its canonical width is the same for every chunk a row can land in
        Wc = max(min(int(_canon_width(Wc)), max(n, k, 1)), k, 1)

    wid = torch.zeros((nb, Wc), dtype=torch.long, device=dev)
    wid[:, :k] = Jpos
    wcnt = torch.full((nb,), k, dtype=torch.long, device=dev)
    lam = lam_init.clone()
    pend = torch.full((nb,), -1, dtype=torch.long, device=dev)
    state = torch.zeros((nb,), dtype=torch.long, device=dev)
    in_w = torch.zeros((nb, n), dtype=torch.bool, device=dev)
    in_w.scatter_(1, Jpos, True)
    min_ratio = torch.full((nb,), float("inf"), dtype=dt, device=dev)
    c = torch.zeros((nb,), dtype=dt, device=dev)
    slots = torch.arange(Wc, device=dev)[None, :]

    live = torch.arange(nb, device=dev)
    for _ in range(max_iter):
        if live.numel() == 0:
            break
        v_l = vrow.index_select(0, live)
        lam_l, wid_l = lam.index_select(0, live), wid.index_select(0, live)
        wcnt_l, pend_l = wcnt.index_select(0, live), pend.index_select(0, live)
        act = slots < wcnt_l[:, None]
        U_l = U.index_select(0, v_l)
        Wl = int(wcnt_l.max())
        has_p = pend_l >= 0
        cols = torch.cat([wid_l[:, :Wl], pend_l.clamp(min=0)[:, None]], 1)
        mask = torch.cat([act[:, :Wl], has_p[:, None]], 1)
        coef = torch.where(mask, lam_l.gather(1, cols), torch.zeros((), dtype=dt, device=dev))
        Blam, aBlam = _rows_times(B, v_l, cols, coef, absolute=dt != torch.float64)
        resid = U_l - Blam                                 # = A y - V, satisfied when <= 0
        dual = -0.5 * (lam_l * Blam).sum(1) + (U_l * lam_l).sum(1)
        c[live] = dual
        if dt == torch.float64:
            done2 = dual > thr[live]
        else:
            al = lam_l.abs()
            err = 64 * eps * ((al * U_l.abs()).sum(1) + (al * aBlam).sum(1))
            if u_err is not None:
                err = err + (al * u_err[v_l]).sum(1)
            done2 = dual - err > thr[live]
        masked = resid.masked_fill(in_w.index_select(0, live) | pad.index_select(0, v_l), -big)
        maxviol, argp = masked.max(dim=1)
        done1 = (~done2) & (~has_p) & (maxviol <= tol_v[live])
        start_add = (~done2) & (~has_p) & (maxviol > tol_v[live])
        pend_l = torch.where(start_add, argp, pend_l)
        st_l = torch.where(done2, 2, torch.where(done1, 1, 0))
        # (index tensors of known size from here on: a boolean mask as an index
        # would cost a host-device sync per update on CUDA)
        kidx = torch.nonzero(~(done1 | done2), as_tuple=False).flatten()
        sub = live[kidx]
        nl = sub.numel()
        if nl == 0:
            state[live] = st_l
            pend[live] = pend_l
            live = sub
            continue
        dual_k = dual[kidx]
        lam_l, wid_l, wcnt_l = lam_l.index_select(0, kidx), wid_l[kidx], wcnt_l[kidx]
        resid, act, v_k = resid.index_select(0, kidx), act[kidx], v_l[kidx]
        pcur = pend_l[kidx]
        wm_k = w_max[sub]

        Bwp = B[v_k[:, None], wid_l, pcur[:, None]] * act
        r = _ws_solve_rows(B, v_k, wid_l, wcnt_l, pcur, s2[sub], wm_k, rtol)
        Bpp = B[v_k, pcur, pcur]
        z2 = Bpp - (r * Bwp).sum(1)
        thr_dep = eps_dep * Bpp * (1.0 + (r * r).sum(1))
        dep = z2 <= thr_dep

        resid_p = torch.gather(resid, 1, pcur[:, None]).squeeze(1)
        t2 = torch.where(dep, torch.full_like(z2, big),
                         resid_p / torch.where(dep, torch.ones_like(z2), z2))
        lam_w = torch.gather(lam_l, 1, wid_l)
        ineq = act & (slots >= k)
        ratio = torch.where(ineq & (r > tol), lam_w / torch.clamp(r, min=tol),
                            torch.full_like(r, big))
        t1, argblock = ratio.min(dim=1)

        dead = dep & (t1 >= big / 2)
        jump = resid_p ** 2 / (2.0 * torch.clamp(thr_dep, min=tiny))
        sure = dead & (dual_k + jump > thr[sub])
        st_k = torch.where(sure, 4, torch.where(dead, 3, 0))

        t = torch.where(dead, torch.zeros_like(t1), torch.minimum(t1, t2))
        lam_l.scatter_add_(1, wid_l, -t[:, None] * r * act)
        lam_l.scatter_add_(1, pcur[:, None], t[:, None])

        full = (~dead) & (t2 <= t1)
        ratio_in = z2 / torch.clamp(Bpp, min=tiny)
        mr = min_ratio[sub]
        min_ratio[sub] = torch.where(full, torch.minimum(mr, ratio_in), mr)
        overflow = full & (wcnt_l >= wm_k)
        st_k = torch.where(overflow, 3, st_k)
        do_put = full & (wcnt_l < wm_k)
        at = wcnt_l.clamp(max=Wc - 1)[:, None]
        wid_l.scatter_(1, at, torch.where(do_put[:, None], pcur[:, None], wid_l.gather(1, at)))
        in_w[sub, pcur] = in_w[sub, pcur] | do_put
        wcnt_l = torch.where(do_put, wcnt_l + 1, wcnt_l)
        pcur_next = torch.where(full, -1, pcur)

        part = (~dead) & (~full)              # the blocking inequality leaves, p stays
        ab = argblock[:, None]
        bidx = wid_l.gather(1, ab).squeeze(1)
        lam_l.scatter_(1, bidx[:, None], torch.where(part[:, None], torch.zeros_like(lam_w[:, :1]),
                                                      lam_l.gather(1, bidx[:, None])))
        in_w[sub, bidx] = in_w[sub, bidx] & ~part
        last = wid_l.gather(1, (wcnt_l - 1).clamp(min=0)[:, None])
        wid_l.scatter_(1, ab, torch.where(part[:, None], last, wid_l.gather(1, ab)))
        wcnt_l = torch.where(part, wcnt_l - 1, wcnt_l)

        lam.index_copy_(0, sub, lam_l)
        wid.index_copy_(0, sub, wid_l)
        wcnt[sub] = wcnt_l
        st_l[kidx] = st_k
        state[live] = st_l
        pend[live] = pend_l
        pend[sub] = pcur_next
        live = sub[torch.nonzero(st_k == 0, as_tuple=False).flatten()]

    # the dual at the final lambda (an overflowing row's last constraint carries a
    # multiplier outside its working set, so the support is read off lambda itself)
    cols, coef = _support(lam)
    Blam, _ = _rows_times(B, vrow, cols, coef)
    Ur = U[vrow]
    c = torch.where(state == 0, c, -0.5 * (lam * Blam).sum(1) + (Ur * lam).sum(1))
    if diag is not None:
        diag["min_ratio"] = min_ratio
    return state, c, lam


def _decide_rows(Bw, Uw, padw, B64, U64, pad64, vrow, Jpos, c1, wm, deg, max_iter, tol,
                 recheck_rel, stats, exact_fn=None, u_err=None, timings=None):
    """`_decide` for rows of many vertices at once: the equality phase, the active set,
    the float64 authority, the gray-zone filter and the exact solver, with every
    rule of `_decide`, each row with its own vertex's parameters.

    Bw/Uw/padw: the chunk's Grams in the working dtype on the working device; B64/
    U64/pad64 the float64 ones (the same tensors in a float64 run; on the CPU for
    MPS). vrow, Jpos on the working device; c1 (float64), wm, deg (int) as NumPy
    arrays per row. Returns (accept, c64, lam64) on B64's device."""
    T = timings if timings is not None else {}
    dev, dt = Bw.device, Bw.dtype
    dev64 = B64.device
    nb_, k = Jpos.shape
    n = Bw.shape[-1]
    rtol = 1e-12 if dt == torch.float64 else 1e-6
    big = float(np.sqrt(torch.finfo(dt).max))
    tiny = torch.finfo(dt).tiny
    exact = dt == torch.float64
    s2v = torch.clamp(torch.diagonal(Bw, dim1=-2, dim2=-1).amax(-1), min=tiny)
    tol_v = tol * s2v[vrow] ** 0.5
    margin = recheck_rel * np.maximum(1.0, np.abs(c1))

    def as_dt(a):                     # a Python-float threshold, as torch rounds one
        return torch.as_tensor(np.asarray(a, dtype=np.float64)).to(dt).to(dev)

    c1_w = as_dt(c1)
    thr_screen = as_dt(c1 + margin)
    thr_as = as_dt((c1 + (0.0 if exact else margin)) + tol)
    wm_t = torch.as_tensor(np.asarray(wm, dtype=np.int64), device=dev)
    vrow64, Jpos64 = vrow.to(dev64), Jpos.to(dev64)

    t0 = time.perf_counter()
    # --- equality phase ---------------------------------------------------------
    Bjj = Bw[vrow[:, None, None], Jpos[:, :, None], Jpos[:, None, :]]
    Uj = Uw[vrow[:, None], Jpos]
    lamJ, consistent, rel_eq, cut_eq = _pinv_detail(Bjj, Uj, rtol)
    c0 = (lamJ * Uj).sum(1) - 0.5 * (lamJ * torch.einsum("bij,bj->bi", Bjj, lamJ)).sum(1)
    lam = torch.zeros((nb_, n), dtype=dt, device=dev)
    lam.scatter_(1, Jpos, lamJ)
    Blam, _ = _rows_times(Bw, vrow, Jpos, lamJ)
    resid = Uw[vrow] - Blam
    in_j = torch.zeros((nb_, n), dtype=torch.bool, device=dev)
    in_j.scatter_(1, Jpos, True)
    maxviol = resid.masked_fill(in_j | padw[vrow], -big).max(dim=1).values

    accept = torch.zeros((nb_,), dtype=torch.bool, device=dev)
    c_out = c0.clone()
    lam_out = lam
    how = torch.zeros((nb_,), dtype=torch.long, device=dev64)
    rel64 = torch.zeros((nb_,), dtype=torch.float64, device=dev64)
    cut64 = torch.zeros((nb_,), dtype=torch.bool, device=dev64)
    ratio64 = torch.full((nb_,), float("inf"), dtype=torch.float64, device=dev64)

    if exact:
        screened = consistent & (c0 > thr_screen)
    else:
        aJ = lamJ.abs()
        err = 64 * torch.finfo(dt).eps * ((aJ * Uj.abs()).sum(1) + (
            aJ * torch.einsum("bij,bj->bi", Bjj.abs(), aJ)).sum(1))
        if u_err is not None:
            err = err + (aJ * u_err[vrow[:, None], Jpos]).sum(1)
        screened = consistent & (c0 - err > thr_screen)
    stats["n_screened"] += int(screened.sum())
    how[screened.to(dev64)] = 1

    if exact:
        rel64, cut64 = rel_eq.to(dev64).double(), cut_eq.to(dev64)
        how[(~consistent).to(dev64)] = 3
        clean = consistent & (maxviol <= tol_v)
        accept = clean & (~screened) & (c0 <= c1_w)
        how[(clean & (~screened)).to(dev64)] = 2
        stats["n_equality_only"] += int((clean & (~screened)).sum())
        idx = torch.nonzero((~clean) & (~screened) & consistent, as_tuple=False).flatten()
    else:
        idx = torch.nonzero(~screened, as_tuple=False).flatten()
    _sync(dev)
    T["equality"] = T.get("equality", 0.0) + time.perf_counter() - t0

    t0 = time.perf_counter()
    fb = None
    if idx.numel():
        stats["n_active_set"] += int(idx.numel())
        dg: dict = {}
        st, c_as, lam_as = _active_set_rows(Bw, Uw, padw, vrow[idx], Jpos[idx], thr_as[idx],
                                            wm_t[idx], max_iter, tol, lam[idx], s2v,
                                            diag=dg, u_err=u_err)
        i64 = idx.to(dev64)
        if exact:
            ratio64[i64] = dg["min_ratio"].to(dev64).double()
        else:
            st = torch.where(consistent[idx], st, torch.zeros_like(st))
        c_out[idx] = c_as
        lam_out[idx] = lam_as
        if exact:
            accept[idx] = (st == 1) & (c_as <= c1_w[idx])
            how[i64] = _state_to_how(st).to(dev64)
            fb = idx[(st != 1) & (st != 2) & (st != 4)]
        else:
            stats["n_screened"] += int((st == 2).sum())
            how[i64] = torch.where(st == 2, 1, 0).to(dev64)
            fb = idx[st != 2]
    _sync(dev)
    T["active_set"] = T.get("active_set", 0.0) + time.perf_counter() - t0

    # --- float64 authority ------------------------------------------------------
    t0 = time.perf_counter()
    auth = None
    c1_64 = torch.as_tensor(np.asarray(c1, dtype=np.float64), device=dev64)
    if fb is not None and fb.numel():
        fb = fb.to(dev64)
        stats["n_exact_fallback"] += int(fb.numel())
        v64, J64 = vrow64[fb], Jpos64[fb]
        lamJ64, ok64, r64, c_64 = _pinv_detail(
            B64[v64[:, None, None], J64[:, :, None], J64[:, None, :]], U64[v64[:, None], J64],
            1e-12)
        rel64[fb], cut64[fb] = r64, c_64
        how[fb[~ok64]] = 3
        accept[fb[~ok64].to(dev)] = False
        rows = fb[ok64]
        if rows.numel():
            J_ok = J64[ok64]
            lam0 = torch.zeros((rows.numel(), n), dtype=torch.float64, device=dev64)
            lam0.scatter_(1, J_ok, lamJ64[ok64])
            rows_np = rows.cpu().numpy()
            wa = torch.as_tensor(np.minimum(deg[rows_np], 2 * np.asarray(wm)[rows_np]),
                                 device=dev64)
            thr_auth = torch.as_tensor((c1[rows_np] + 0.0) + 1e-11, device=dev64)
            s2v64 = torch.clamp(torch.diagonal(B64, dim1=-2, dim2=-1).amax(-1),
                                min=torch.finfo(torch.float64).tiny)
            dg = {}
            st, c_ex, lam_ex = _active_set_rows(B64, U64, pad64, vrow64[rows], J_ok, thr_auth,
                                                wa, 8 * max_iter, 1e-11, lam0, s2v64, diag=dg)
            ratio64[rows] = dg["min_ratio"].double()
            rd = rows.to(dev)
            accept[rd] = ((st == 1) & (c_ex <= c1_64[rows])).to(dev)
            c_out[rd] = c_ex.to(dt).to(dev)
            lam_out[rd] = lam_ex.to(dt).to(dev)
            how[rows] = _state_to_how(st)
            auth = (rows, c_ex, lam_ex)
    _sync(dev64)
    T["authority"] = T.get("authority", 0.0) + time.perf_counter() - t0

    # --- the gray zone (see `_decide` for each rule) -----------------------------
    t0 = time.perf_counter()
    lam64 = lam_out.to(dev64).double()
    c64 = c_out.to(dev64).double()
    if auth is not None:
        lam64[auth[0]] = auth[2]
        c64[auth[0]] = auth[1]
    # the scale of c: |lambda|^T |U| + |lambda|^T |B| |lambda|, over lambda's support
    # (it is zero elsewhere) — the reference's sums without the zero terms
    cols, coef = _support(lam64)
    ac = coef.abs()
    v3 = vrow64[:, None, None]
    BSS = B64[v3, cols[:, :, None], cols[:, None, :]].abs()
    cscale = (ac * U64[vrow64[:, None], cols].abs()).sum(1) + \
        (ac * torch.einsum("bst,bt->bs", BSS, ac)).sum(1)
    cscale = torch.maximum(cscale, torch.as_tensor(np.maximum(np.abs(c1), 1e-300),
                                                   device=dev64))
    near_radius = (c64 - c1_64).abs() <= 1e-9 * cscale
    # ties are only a question for verdicts at the optimum (how 2): the residual of
    # every constraint off the support, against |U| + |B| |lambda|, on those rows only
    tie = torch.zeros((nb_,), dtype=torch.bool, device=dev64)
    i2 = torch.nonzero(how == 2, as_tuple=False).flatten()
    if i2.numel():
        v2 = vrow64[i2]
        Bl, absBl = _rows_times(B64, v2, cols[i2], coef[i2], absolute=True)
        Ur = U64.index_select(0, v2)
        res64 = Ur - Bl
        lam2 = lam64.index_select(0, i2)
        inJ = torch.zeros((i2.numel(), n), dtype=torch.bool, device=dev64)
        inJ.scatter_(1, Jpos64[i2], True)
        off = (~inJ) & (lam2 == 0) & (~pad64.index_select(0, v2))
        vscale = torch.clamp(Ur.abs() + absBl, min=1e-300)
        tie[i2] = ((res64 > -1e-9 * vscale) & off).any(1)
    ill = (rel64 > 1e-10) | (ratio64 < 1e-6)
    gray = ((how == 0)
            | ((how == 1) & near_radius)
            | ((how == 2) & (near_radius | tie | cut64 | ill))
            | (how == 3)
            | ((how == 4) & ill))
    gi = torch.nonzero(gray, as_tuple=False).flatten()
    if gi.numel():                       # why rows went to the exact solver (diagnostics)
        gr = stats.setdefault("gray_reasons", dict(unresolved=0, near_radius=0, tie=0, cut=0,
                                                   ill_rel=0, ill_ratio=0, no_point=0))
        gr["unresolved"] += int((how == 0).sum())
        gr["near_radius"] += int(((how == 1) | (how == 2)).logical_and(near_radius).sum())
        gr["tie"] += int(((how == 2) & tie).sum())
        gr["cut"] += int(((how == 2) & cut64).sum())
        gr["ill_rel"] += int((((how == 2) | (how == 4)) & (rel64 > 1e-10)).sum())
        gr["ill_ratio"] += int((((how == 2) | (how == 4)) & (ratio64 < 1e-6)).sum())
        gr["no_point"] += int((how == 3).sum())
    hv = stats.setdefault("verdicts_by_how", [0] * 5)    # unresolved, bound, optimum, no point, dependence
    for i, v in enumerate(torch.bincount(how, minlength=5).tolist()):
        hv[i] += int(v)
    accept64 = accept.to(dev64)
    _sync(dev64)
    T["certify"] = T.get("certify", 0.0) + time.perf_counter() - t0
    if gi.numel():
        t0 = time.perf_counter()
        stats["n_undecided"] += int((how == 0).sum())
        if exact_fn is None:
            raise AlphaUndecided(
                f"{gi.numel()} candidate simplices could not be decided in floating point "
                f"with a margin, and no exact solver was supplied.")
        stats["n_exact_rational"] = stats.get("n_exact_rational", 0) + int(gi.numel())
        gl = gi.cpu().numpy()
        warm = None
        if _EXACT_WARM:
            lg = lam64[gi].cpu().numpy()
            warm = [np.flatnonzero(np.isfinite(r_) & (r_ != 0)).tolist() for r_ in lg]
        out = exact_fn(gl, warm) if warm is not None else exact_fn(gl)
        acc_g = np.array([bool(a) for a, _, _ in out], dtype=bool)
        c_g = np.array([float(cc) if cc is not None else np.inf for _, cc, _ in out])
        lam_g = np.zeros((len(gl), n))
        for i, (_, _, li) in enumerate(out):
            lam_g[i, :len(li)] = li
        accept64[gi] = torch.as_tensor(acc_g, device=dev64)
        c64[gi] = torch.as_tensor(c_g, device=dev64)
        lam64[gi] = torch.as_tensor(lam_g, device=dev64)
        T["exact"] = T.get("exact", 0.0) + time.perf_counter() - t0
    return accept64, c64, lam64


def _exact_rows(exact_ctx, indptr, indices, x_rows, J_rows, exact_cache):
    """The gray-zone rows of a chunk, decided by `exact_decide` on the ORIGINAL input,
    grouped by vertex so that each vertex's integer geometry is built once. Returns
    (accept, c in the solver's units, lambda over the vertex's neighbours) per row."""
    from fractions import Fraction
    P0, pw0, rad, scale = exact_ctx
    s2 = Fraction(float(scale)) ** 2

    J_host = []

    def fn(rows, warm=None):
        if not J_host:                       # to the host only when the exact solver runs
            J_host.append(J_rows.cpu().numpy() if torch.is_tensor(J_rows) else J_rows)
        Jh = J_host[0]
        out = [None] * len(rows)
        order = sorted(range(len(rows)), key=lambda i: int(x_rows[rows[i]]))
        cur, geometry, nbrs = None, None, None
        for i in order:
            r = rows[i]
            x = int(x_rows[r])
            if x != cur:
                nbrs = indices[indptr[x]:indptr[x + 1]]
                geometry = exact_cache.get(x)
                if geometry is None:
                    geometry = {}
                    if len(nbrs) * P0.shape[1] <= 1 << 18:
                        if len(exact_cache) >= 8:
                            exact_cache.pop(next(iter(exact_cache)))
                        exact_cache[x] = geometry
                cur = x
            e = exact_decide(P0, pw0, x, nbrs, [int(j) for j in Jh[r]], rad,
                             _geometry=geometry, warm=None if warm is None else warm[i])
            c = None if e["c"] is None else float(e["c"] / s2)
            out[i] = (e["accept"], c, [float(v) for v in e["lam"]])
        return out
    return fn


def _solve_dimension(cand: torch.Tensor, k: int, ctx: dict, stats: dict, T: dict,
                     on_chunk=None):
    """Every candidate of one dimension through the batched pipeline. Returns the
    accepted rows (on the candidates' device, in processing order), their weights
    (float64, the caller's units) and witnesses (or None), as NumPy for the last two.
    `on_chunk(acc_rows, rows_done)`, if given, is called after every chunk with the rows
    accepted so far; it reads them and may raise (`_EarlyRefusal`), nothing else."""
    dev, dt, dev64 = ctx["dev"], ctx["dt"], ctx["dev64"]
    N, m = ctx["N"], ctx["m"]
    deg_np, indptr_np = ctx["deg"], ctx["indptr"]
    pw_np, a1, scale = ctx["pw"], ctx["a1"], ctx["scale"]
    R = cand.shape[0]
    t0 = time.perf_counter()
    x_all = cand[:, 0]
    # neighbour positions of sigma's other vertices in adj[x] (every pair of a
    # candidate is a Cech edge: `_candidates_batched`)
    if k:
        q = x_all[:, None] * N + cand[:, 1:]
        pos = torch.searchsorted(ctx["edge_keys"], q.reshape(-1)).reshape(q.shape)
        if not bool((ctx["edge_keys"][pos.clamp(max=ctx["edge_keys"].numel() - 1)] == q).all()):
            raise RuntimeError("a candidate's vertex is not a Cech neighbour of its "
                               "smallest vertex: report this input")
        Jall = pos - ctx["indptr_t"][x_all][:, None]
    else:
        Jall = torch.zeros((R, 0), dtype=torch.long, device=cand.device)
    x_np = x_all.cpu().numpy()
    has_nb = deg_np[x_np] > 0
    order = np.argsort(deg_np[x_np], kind="stable")
    order = order[has_nb[order]]
    T["positions"] = T.get("positions", 0.0) + time.perf_counter() - t0

    # chunk plan: rows by neighbourhood width; rows and vertices bounded by the budget,
    # itself bounded by the headroom under the process's cap (`_live_budget`)
    budget = _live_budget(ctx["budget"], dev64)
    stats["live_budget_min"] = min(stats.get("live_budget_min", budget), budget)
    wcap = 64 if ctx["w_max"] is None else int(ctx["w_max"])
    per_row = lambda w: 8 * (28 * w + 2 * (k + 1) * w + 16 * wcap + 512)        # noqa: E731
    per_vertex = lambda w: 8 * w * w * (2 if dt != torch.float64 else 1) + 24 * w  # noqa: E731
    xo = x_np[order]
    do = _canon_width(deg_np[xo])                 # nondecreasing, as the degrees
    first = np.r_[True, xo[1:] != xo[:-1]] if len(xo) else np.zeros(0, bool)
    vcount = np.cumsum(first)
    chunks = []
    i = 0
    while i < len(order):
        cap = max(1, (budget // 2) // per_row(int(do[min(len(do) - 1, i)])))
        end = min(len(order), i + cap)
        cap = max(1, (budget // 2) // per_row(int(do[end - 1])))
        if ctx["batch"] is not None:
            cap = min(cap, int(ctx["batch"]))
        end = min(len(order), i + cap)
        vmax = max(1, (budget // 2) // per_vertex(int(do[end - 1])))
        before = int(vcount[i - 1]) if i else 0
        end = max(i + 1, min(end, int(np.searchsorted(vcount, before + vmax, side="right"))))
        end = min(end, int(np.searchsorted(do, do[i], side="right")))   # one width a chunk
        chunks.append((i, end))
        i = end

    xs_t = torch.as_tensor(x_np, device=dev64)
    acc_rows, acc_w, acc_wit = [], [], []
    rows_done = 0
    for lo, hi in chunks:
        rows_np = order[lo:hi]
        rows_c = torch.as_tensor(rows_np, device=cand.device)
        xr = x_np[rows_np]
        verts, vrow_np = np.unique(xr, return_inverse=True)
        width = int(_canon_width(int(deg_np[verts].max())))
        stats["equality_batches"] = stats.get("equality_batches", 0) + 1
        stats["peak_vertices_per_batch"] = max(stats.get("peak_vertices_per_batch", 0),
                                               len(verts))
        stats["peak_candidate_chunk"] = max(stats.get("peak_candidate_chunk", 0),
                                            len(rows_np))
        t0 = time.perf_counter()
        B64, U64, pwn64, pad64 = ctx["grams"].get(verts, width)
        _sync(dev64)
        T["gram"] = T.get("gram", 0.0) + time.perf_counter() - t0

        px = pw_np[xr]
        c1 = (a1 + px) / 2.0
        dg = deg_np[xr]
        wm = np.minimum(dg, max(m + k + 2, 8)).clip(max=64) if ctx["w_max"] is None else \
            np.full(len(xr), int(ctx["w_max"]))
        J = Jall[rows_c]
        vrow = torch.as_tensor(vrow_np, device=dev)
        Jw = J.to(dev)
        exact_fn = _exact_rows(ctx["exact_ctx"], ctx["indptr"], ctx["indices"], xr, J,
                               ctx["exact_cache"])
        accept = torch.zeros(len(rows_np), dtype=torch.bool, device=dev64)
        c64 = torch.zeros(len(rows_np), dtype=torch.float64, device=dev64)
        lam64 = torch.zeros((len(rows_np), width), dtype=torch.float64, device=dev64)
        if dt == torch.float64:
            groups = [(np.ones(len(rows_np), bool), B64, U64, pad64, None, ctx["tol"],
                       ctx["recheck_rel"])]
        else:
            t0 = time.perf_counter()
            big = torch.finfo(dt).max / 4
            fits = ((B64.abs().amax((1, 2)) < big) & (U64.abs().amax(1) < big)).cpu().numpy()
            B32 = B64.to(dt).to(dev)                                # cast, then move
            U32 = U64.to(dt).to(dev)
            g64 = 4 * (m + 4) * 2.0 ** -53
            dB = torch.diagonal(B64, dim1=-2, dim2=-1)
            pxv = torch.as_tensor(pw_np[verts], dtype=torch.float64, device=dev64)
            u_err = (0.5 * g64 * (pwn64.abs() + pxv.abs()[:, None] + dB)).to(dt).to(dev)
            fr = fits[vrow_np]
            groups = [(fr, B32, U32, pad64.to(dev), u_err, ctx["tol"], ctx["recheck_rel"]),
                      (~fr, B64, U64, pad64, None, ctx["tol"], ctx["recheck_rel"])]
            _sync(dev)
            T["gram"] = T.get("gram", 0.0) + time.perf_counter() - t0
        for sel, Bw, Uw, padw, u_err, tol, rr in groups:
            if not sel.any():
                continue
            si = np.flatnonzero(sel)
            sw = torch.as_tensor(si, device=Bw.device)
            sub_exact = (lambda rows, warm=None, _si=si, _fn=exact_fn: _fn(_si[rows], warm))
            a, c, lm = _decide_rows(Bw, Uw, padw, B64, U64, pad64, vrow.to(Bw.device)[sw],
                                    Jw.to(Bw.device)[sw], c1[si], wm[si], dg[si],
                                    ctx["max_iter"], tol, rr, stats, exact_fn=sub_exact,
                                    u_err=u_err, timings=T)
            s64 = torch.as_tensor(si, device=dev64)
            accept[s64], c64[s64], lam64[s64] = a, c, lm
        t0 = time.perf_counter()
        ia = torch.nonzero(accept, as_tuple=False).flatten()
        if ia.numel():
            ia_np = ia.cpu().numpy()
            acc_rows.append(cand[rows_c[torch.as_tensor(ia_np, device=cand.device)]])
            w = (2.0 * c64[ia].cpu().numpy() - px[ia_np]) * scale * scale
            acc_w.append(w)
            if ctx["witnesses"]:
                # Phi(sigma) = x - sum_j lambda_j (x_j - x), over lambda's support, in
                # blocks of rows (the gathered neighbours are S x m floats a row)
                cols, coef = _support(lam64[ia])
                xa = xs_t[torch.as_tensor(rows_np[ia_np], device=dev64)]
                P64 = ctx["P64"]
                Sw = max(1, cols.shape[1])
                room = _GATHER_BYTES * (16 if dev64.type == "cuda" else 1)
                step = max(1, room // (8 * Sw * max(1, m)))
                for a in range(0, len(ia_np), step):
                    Px = P64[xa[a:a + step]]
                    if cols.shape[1]:
                        g = ctx["indices_64"][ctx["indptr_64"][xa[a:a + step]][:, None]
                                              + cols[a:a + step]]
                        Px = Px - torch.einsum("bs,bsm->bm", coef[a:a + step],
                                               P64[g] - Px[:, None, :])
                    acc_wit.append((Px * scale).cpu().numpy())
        T["assembly"] = T.get("assembly", 0.0) + time.perf_counter() - t0
        rows_done += len(rows_np)
        if on_chunk is not None:
            on_chunk(acc_rows, rows_done)
    if acc_rows:
        S = torch.cat(acc_rows)
        W = np.concatenate(acc_w)
        Wit = np.concatenate(acc_wit) if ctx["witnesses"] else None
    else:
        S = torch.zeros((0, k + 1), dtype=torch.long, device=cand.device)
        W = np.zeros(0)
        Wit = np.zeros((0, m)) if ctx["witnesses"] else None
    return S, W, Wit


_EXACT_WARM = os.environ.get("DUALALPHA_EXACT_WARM", "1") not in ("0", "")
_CANON_WIDTH = os.environ.get("DUALALPHA_CANON_WIDTH", "1") not in ("0", "")


def _canon_width(w):
    """The padded width a row of neighbourhood width w is ALWAYS solved at (with
    `DUALALPHA_CANON_WIDTH`, default on): the next of 8, 12, 16, 24, 32, 48, ... (steps
    of 1.5 and 4/3). The batched kernels' reductions run over the padded width, so a
    width that depended on the chunk's other rows (its widest vertex) made the weights
    depend on the chunk budget in the last bits (measured: 1e-10 relative, `DUALALPHA_JOBS`
    dependent on CUDA); with a canonical width a row's arithmetic is the same in every
    chunk. Chunks never mix two canonical widths."""
    w = np.asarray(w, dtype=np.int64)
    if not _CANON_WIDTH:
        return w
    k = np.ceil(np.log2(np.maximum(w, 8) / 8.0) * 2 - 1e-9).astype(np.int64)  # half-octaves
    base = 8 * 2 ** (k // 2)
    out = np.where(k % 2 == 0, base, base * 3 // 2)
    out = np.where(out < w, np.where(k % 2 == 0, base * 3 // 2, base * 2), out)
    return out.astype(np.int64)


def _exact_rows_link(exact_ctx, x_rows, g_rows, nbrs_of, J_rows, exact_cache):
    """`_exact_rows` for link-restricted rows: row r is decided at its vertex x_rows[r]
    against the constraints nbrs_of[g_rows[r]] (global ids), J_rows[r] positions in it."""
    from fractions import Fraction
    P0, pw0, rad, scale = exact_ctx
    s2 = Fraction(float(scale)) ** 2
    J_host = []

    def fn(rows, warm=None):
        if not J_host:
            J_host.append(J_rows.cpu().numpy() if torch.is_tensor(J_rows) else J_rows)
        Jh = J_host[0]
        out = [None] * len(rows)
        order = sorted(range(len(rows)), key=lambda i: int(g_rows[rows[i]]))
        cur, geometry, nbrs = None, None, None
        for i in order:
            r = rows[i]
            g = int(g_rows[r])
            x = int(x_rows[r])
            if g != cur:
                nbrs = nbrs_of[g]
                key = ("link", x, nbrs.tobytes())
                geometry = exact_cache.get(key)
                if geometry is None:
                    geometry = {}
                    if len(nbrs) * P0.shape[1] <= 1 << 18:
                        if len(exact_cache) >= 8:
                            exact_cache.pop(next(iter(exact_cache)))
                        exact_cache[key] = geometry
                cur = g
            e = exact_decide(P0, pw0, x, nbrs, [int(j) for j in Jh[r]], rad,
                             _geometry=geometry, warm=None if warm is None else warm[i])
            c = None if e["c"] is None else float(e["c"] / s2)
            out[i] = (e["accept"], c, [float(v) for v in e["lam"]])
        return out
    return fn


def _link_sets(tau: np.ndarray, ctx: dict):
    """For each (k-1)-simplex tau = (x, u_1, ..) (rows, x smallest): the positions, in
    x's alpha-neighbour list, of the constraints its cofaces' QPs need — tau's other
    vertices and the common alpha neighbours of all of tau's vertices (see
    `_solve_dimension_link`). Returns (indptr over tau, positions)."""
    indptr, indices, adj = ctx["indptr"], ctx["indices"], ctx["adj"]
    nt, kk = tau.shape
    cnt = np.zeros(nt, dtype=np.int64)
    pos_parts, id_parts = [], []
    order = np.argsort(tau[:, 0], kind="stable")
    xs = tau[order, 0]
    bounds = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        ids = order[a:b]
        x = int(xs[a])
        L = indices[indptr[x]:indptr[x + 1]]
        if kk == 1:
            ok = np.ones((len(ids), len(L)), dtype=bool)
        else:
            others = tau[ids, 1:]                                   # (n, kk - 1)
            ok = adj[others[:, 0]][:, L]
            for c in range(1, kk - 1):
                ok &= adj[others[:, c]][:, L]
            ok |= (L[None, None, :] == others[:, :, None]).any(1)   # tau's own vertices
        r, c = np.nonzero(ok)                   # row-major: each tau's positions ascending
        cnt[ids] = np.bincount(r, minlength=len(ids))
        pos_parts.append(c)
        id_parts.append(ids[r])
    ip = np.zeros(nt + 1, dtype=np.int64)
    np.cumsum(cnt, out=ip[1:])
    if not nt or not pos_parts:
        return ip, np.zeros(0, dtype=np.int64)
    pos, tid = np.concatenate(pos_parts), np.concatenate(id_parts)
    o = np.argsort(tid, kind="stable")              # by tau, positions still ascending
    return ip, pos[o].astype(np.int64)


def _solve_dimension_link(cand: torch.Tensor, k: int, ctx: dict, stats: dict, T: dict,
                          on_chunk=None, prefix: Optional[int] = None):
    """`_solve_dimension` for k >= 2 with each candidate's QP restricted to the LINK of
    its facet tau = sigma minus its largest vertex: the constraints of tau's other
    vertices and of the common alpha neighbours of all of tau's vertices.

    Why that is exact. tau is accepted, so its restricted face F_tau = B n V_tau is
    nonempty, and F_tau = B n {y : pow(y, x) = pow(y, u), u in tau} n {pow(y, x) <=
    pow(y, j) : j in C}, C = the common alpha neighbours of tau's vertices: walk from a
    point of F_tau to a point y of the right-hand side; at the last point w of the
    segment in F_tau some constraint j turns violated, so w lies in B n V_tau n V_j:
    tau + j is in the alpha complex, so j is an alpha neighbour of every vertex of tau,
    j is in C, and its constraint holds on [w, y] — a contradiction. sigma's face is
    F_tau cut by one more equality, so the QP over C has the same feasible set inside
    B as the full one: the same verdict, the same optimum c* when it is <= c1 (the
    argument of `_restrict_to_alpha_edges`, one dimension up). Candidates sharing tau
    (consecutive in the lazy enumeration) share its Gram block: tau plays the role
    the vertex plays in `_solve_dimension`.

    `prefix=p` (p < k): tau is sigma's first `p` vertices, a face
    of sigma containing x that is KNOWN to be accepted (the top-down pass,
    `_top_down_known`, uses the accepted triangles, p = 3). The argument above holds for
    any accepted face of sigma containing x (sigma's face is F_tau cut by more
    equalities): Lean `Synthetic.qp_lift` (`qp_restrict_link`, the link of a member face)."""
    t0 = time.perf_counter()
    m = ctx["m"]
    c_np = cand.cpu().numpy()
    R = len(c_np)
    if R == 0:
        S = torch.zeros((0, k + 1), dtype=torch.long, device=cand.device)
        return S, np.zeros(0), (np.zeros((0, m)) if ctx["witnesses"] else None)
    tau_all = c_np[:, :(k if prefix is None else int(prefix))]
    new = np.r_[True, (tau_all[1:] != tau_all[:-1]).any(1)]
    gid = np.cumsum(new) - 1                         # candidates come grouped by tau
    utau = tau_all[new]
    # the link sets of all taus at once can be large (the top-down pass at large radii: tens of millions
    # of positions); taus are taken in slices whose link widths (bounded by deg x) sum to at most
    # budget / 128 entries. A row's arithmetic does not depend on the slice (canonical widths)
    ub = np.cumsum(ctx["deg"][utau[:, 0]])
    cap = max(1, int(ctx["budget"]) // 128)
    T["positions"] = T.get("positions", 0.0) + time.perf_counter() - t0
    if ub[-1] <= cap:
        t0 = time.perf_counter()
        ip, flat = _link_sets(utau, ctx)
        T["positions"] = T.get("positions", 0.0) + time.perf_counter() - t0
        return _solve_grouped(cand, c_np, k, ctx, stats, T, gid, utau[:, 0], ip, flat, on_chunk=on_chunk)
    outs, acc_before, done_before = [], [], 0
    g0 = 0
    while g0 < len(utau):
        g1 = max(g0 + 1, int(np.searchsorted(ub, (ub[g0 - 1] if g0 else 0) + cap, side="right")))
        r0, r1 = int(np.searchsorted(gid, g0)), int(np.searchsorted(gid, g1))
        t0 = time.perf_counter()
        ip, flat = _link_sets(utau[g0:g1], ctx)
        T["positions"] = T.get("positions", 0.0) + time.perf_counter() - t0
        cb = None
        if on_chunk is not None:
            cb = (lambda acc, done, _a=list(acc_before), _d=done_before: on_chunk(_a + acc, _d + done))
        out = _solve_grouped(cand[r0:r1], c_np[r0:r1], k, ctx, stats, T, gid[r0:r1] - g0, utau[g0:g1, 0],
                             ip, flat, on_chunk=cb)
        outs.append(out)
        acc_before.append(out[0])
        done_before += r1 - r0
        g0 = g1
    S = torch.cat([o[0] for o in outs])
    W = np.concatenate([o[1] for o in outs])
    Wit = np.concatenate([o[2] for o in outs]) if ctx["witnesses"] else None
    return S, W, Wit


def _solve_grouped(cand: torch.Tensor, c_np: np.ndarray, k: int, ctx: dict, stats: dict,
                   T: dict, gid: np.ndarray, xt: np.ndarray, ip: np.ndarray, flat: np.ndarray,
                   on_chunk=None):
    """The QPs of the candidates `cand` (rows sigma, smallest vertex first), each solved at
    its smallest vertex x against an explicit constraint set: the rows come in groups
    (`gid`, nondecreasing; rows of a group are consecutive), group g at vertex xt[g] with
    the constraints flat[ip[g]:ip[g+1]] — increasing POSITIONS in x's current neighbour
    list (`ctx["indices"]`), which must contain sigma's other vertices. The caller proves
    the set exact (`_solve_dimension_link`: the link of an accepted face). Rows of a group
    share the group's Gram block. Returns what `_solve_dimension` returns."""
    dev, dt, dev64 = ctx["dev"], ctx["dt"], ctx["dev64"]
    N, m = ctx["N"], ctx["m"]
    indptr_np, indices_np, deg_np = ctx["indptr"], ctx["indices"], ctx["deg"]
    pw_np, a1, scale = ctx["pw"], ctx["a1"], ctx["scale"]
    t0 = time.perf_counter()
    R = len(c_np)
    ngroups = len(xt)
    cw = np.diff(ip)                                 # constraint-set width per group
    # positions of sigma's other vertices inside its tau's link list
    Jloc = np.empty((R, k), dtype=np.int64)
    glob = indices_np[indptr_np[xt][np.repeat(np.arange(ngroups), cw)] + flat]  # global ids
    for c in range(k):
        v = c_np[:, c + 1]
        lo = ip[gid]
        # binary search of v in the tau's (sorted) global list
        hi_ = ip[gid + 1]
        a_, b_ = lo.copy(), hi_.copy()
        while True:
            act = a_ < b_
            if not act.any():
                break
            mid = (a_ + b_) // 2
            go = act & (glob[np.minimum(mid, len(glob) - 1)] < v)
            a_ = np.where(go, mid + 1, a_)
            b_ = np.where(act & ~go, mid, b_)
        if not np.all((a_ < hi_) & (glob[np.minimum(a_, len(glob) - 1)] == v)):
            raise RuntimeError("a candidate's vertex is not in its facet's link: report this input")
        Jloc[:, c] = a_ - lo
    T["positions"] = T.get("positions", 0.0) + time.perf_counter() - t0

    budget = _live_budget(ctx["budget"], dev64)
    stats["live_budget_min"] = min(stats.get("live_budget_min", budget), budget)
    wcap = 64 if ctx["w_max"] is None else int(ctx["w_max"])
    per_row = lambda w: 8 * (28 * w + 2 * (k + 1) * w + 16 * wcap + 512)        # noqa: E731
    per_group = lambda w: 8 * w * w * (2 if dt != torch.float64 else 1) + 24 * w  # noqa: E731
    # taus grouped by vertex (vertices by degree, as `_solve_dimension` orders rows): a
    # chunk holds its rows, its taus' link Grams and its vertices' full Gram blocks
    cwc = _canon_width(np.maximum(cw, 1))            # the width every tau is solved at
    gorder = np.lexsort((xt, deg_np[xt], cwc))
    rows_of = np.argsort(gid, kind="stable")       # rows grouped by tau (already are)
    rstart = np.searchsorted(gid[rows_of], np.arange(ngroups))
    rcount = np.bincount(gid, minlength=ngroups)
    # chunks: lists of (tau, first row, end row); a tau's rows are split only when they
    # alone exceed the row cap
    chunks, cur = [], []
    nrows, wmax, nv, last_x, ntau = 0, 1, 0, -1, 0
    for g in gorder:
        if cur and int(cwc[g]) != wmax:             # one canonical width a chunk
            chunks.append(cur)
            cur, nrows, wmax, nv, last_x, ntau = [], 0, 1, 0, -1, 0
        w2 = max(wmax, int(cwc[g]))
        nv2 = nv + (xt[g] != last_x)
        dmax = int(deg_np[xt[g]])
        cap = max(1, (budget // 2) // per_row(w2))
        if ctx["batch"] is not None:
            cap = min(cap, int(ctx["batch"]))
        nr = nrows + int(rcount[g])
        if cur and (nr > cap or (ntau + 1) * per_group(w2) > budget // 4
                    or nv2 * per_group(dmax) > budget // 4):
            chunks.append(cur)
            cur, nrows, wmax, nv, last_x, ntau = [], 0, 1, 0, -1, 0
            w2, nv2 = max(1, int(cwc[g])), 1
            cap = max(1, (budget // 2) // per_row(w2))
            if ctx["batch"] is not None:
                cap = min(cap, int(ctx["batch"]))
        r0, r1 = int(rstart[g]), int(rstart[g] + rcount[g])
        while r1 - r0 > cap - nrows:               # the tau alone overflows: split it
            take = cap - nrows
            cur.append((g, r0, r0 + take))
            chunks.append(cur)
            cur, nrows, ntau = [], 0, 0
            r0 += take
        if r1 > r0:
            cur.append((g, r0, r1))
            nrows += r1 - r0
            ntau += 1
        wmax, nv, last_x = w2, nv2, xt[g]
    if cur:
        chunks.append(cur)

    acc_rows, acc_w, acc_wit = [], [], []
    rows_done = 0
    for parts in chunks:
        gs = np.array([g for g, _, _ in parts], dtype=np.int64)
        _, first_g = np.unique(gs, return_index=True)
        gs_u = gs[np.sort(first_g)]
        rows_np = np.concatenate([rows_of[r0:r1] for _, r0, r1 in parts])
        gs = gs_u
        loc_of = np.full(ngroups, -1, dtype=np.int64)
        loc_of[gs] = np.arange(len(gs))
        vrow_np = loc_of[gid[rows_np]]
        xr = c_np[rows_np, 0]
        width = int(cwc[gs].max())
        stats["equality_batches"] = stats.get("equality_batches", 0) + 1
        stats["peak_candidate_chunk"] = max(stats.get("peak_candidate_chunk", 0), len(rows_np))
        t0 = time.perf_counter()
        verts, vix = np.unique(xt[gs], return_inverse=True)
        Bv, Uv, pwnv, _ = ctx["grams"].get(verts, int(_canon_width(int(deg_np[verts].max()))))
        slots = np.arange(width)[None, :]
        live = slots < cw[gs][:, None]
        cidx = np.where(live, flat[np.minimum(ip[gs][:, None] + slots, max(len(flat) - 1, 0))], 0)
        vt = torch.as_tensor(vix, device=dev64)
        ct = torch.as_tensor(cidx, device=dev64)
        lt = torch.as_tensor(live, device=dev64)
        B64 = Bv[vt[:, None, None], ct[:, :, None], ct[:, None, :]]
        B64 = torch.where(lt[:, :, None] & lt[:, None, :], B64, torch.zeros((), dtype=B64.dtype, device=dev64))
        U64 = torch.where(lt, Uv[vt[:, None], ct], torch.zeros((), dtype=Uv.dtype, device=dev64))
        pwn64 = torch.where(lt, pwnv[vt[:, None], ct], torch.zeros((), dtype=Uv.dtype, device=dev64))
        pad64 = ~lt
        nbr_glob = np.where(live, indices_np[indptr_np[xt[gs]][:, None] + cidx], -1)
        _sync(dev64)
        T["gram"] = T.get("gram", 0.0) + time.perf_counter() - t0

        px = pw_np[xr]
        c1 = (a1 + px) / 2.0
        dg = cw[gid[rows_np]]
        wm = np.minimum(dg, max(m + k + 2, 8)).clip(max=64) if ctx["w_max"] is None else \
            np.full(len(xr), int(ctx["w_max"]))
        J = torch.as_tensor(Jloc[rows_np], device=dev)
        vrow = torch.as_tensor(vrow_np, device=dev)
        nbrs_of = [nbr_glob[g][:cw[gs[g]]] for g in range(len(gs))]
        exact_fn = _exact_rows_link(ctx["exact_ctx"], xr, vrow_np, nbrs_of, J, ctx["exact_cache"])
        accept = torch.zeros(len(rows_np), dtype=torch.bool, device=dev64)
        c64 = torch.zeros(len(rows_np), dtype=torch.float64, device=dev64)
        lam64 = torch.zeros((len(rows_np), width), dtype=torch.float64, device=dev64)
        if dt == torch.float64:
            groups = [(np.ones(len(rows_np), bool), B64, U64, pad64, None, ctx["tol"],
                       ctx["recheck_rel"])]
        else:
            t0 = time.perf_counter()
            big = torch.finfo(dt).max / 4
            fits = ((B64.abs().amax((1, 2)) < big) & (U64.abs().amax(1) < big)).cpu().numpy()
            B32 = B64.to(dt).to(dev)
            U32 = U64.to(dt).to(dev)
            g64 = 4 * (m + 4) * 2.0 ** -53
            dB = torch.diagonal(B64, dim1=-2, dim2=-1)
            pxv = torch.as_tensor(pw_np[xt[gs]], dtype=torch.float64, device=dev64)
            u_err = (0.5 * g64 * (pwn64.abs() + pxv.abs()[:, None] + dB)).to(dt).to(dev)
            fr = fits[vrow_np]
            groups = [(fr, B32, U32, pad64.to(dev), u_err, ctx["tol"], ctx["recheck_rel"]),
                      (~fr, B64, U64, pad64, None, ctx["tol"], ctx["recheck_rel"])]
            _sync(dev)
            T["gram"] = T.get("gram", 0.0) + time.perf_counter() - t0
        for sel, Bw, Uw, padw, u_err, tol, rr in groups:
            if not sel.any():
                continue
            si = np.flatnonzero(sel)
            sw = torch.as_tensor(si, device=Bw.device)
            sub_exact = (lambda rows, warm=None, _si=si, _fn=exact_fn: _fn(_si[rows], warm))
            a, c, lm = _decide_rows(Bw, Uw, padw, B64, U64, pad64, vrow.to(Bw.device)[sw],
                                    J.to(Bw.device)[sw], c1[si], wm[si], dg[si],
                                    ctx["max_iter"], tol, rr, stats, exact_fn=sub_exact,
                                    u_err=u_err, timings=T)
            s64 = torch.as_tensor(si, device=dev64)
            accept[s64], c64[s64], lam64[s64] = a, c, lm
        t0 = time.perf_counter()
        ia = torch.nonzero(accept, as_tuple=False).flatten()
        if ia.numel():
            ia_np = ia.cpu().numpy()
            acc_rows.append(cand[torch.as_tensor(rows_np[ia_np], device=cand.device)])
            acc_w.append((2.0 * c64[ia].cpu().numpy() - px[ia_np]) * scale * scale)
            if ctx["witnesses"]:
                cols, coef = _support(lam64[ia])
                P64 = ctx["P64"]
                xa = torch.as_tensor(xr[ia_np], device=dev64)
                ng = torch.as_tensor(nbr_glob, device=dev64)[torch.as_tensor(vrow_np[ia_np], device=dev64)]
                Px = P64[xa]
                if cols.shape[1]:
                    g = ng.gather(1, cols).clamp(min=0)
                    Px = Px - torch.einsum("bs,bsm->bm", coef, P64[g] - Px[:, None, :])
                acc_wit.append((Px * scale).cpu().numpy())
        T["assembly"] = T.get("assembly", 0.0) + time.perf_counter() - t0
        rows_done += len(rows_np)
        if on_chunk is not None:
            on_chunk(acc_rows, rows_done)
    if acc_rows:
        S = torch.cat(acc_rows)
        W = np.concatenate(acc_w)
        Wit = np.concatenate(acc_wit) if ctx["witnesses"] else None
    else:
        S = torch.zeros((0, k + 1), dtype=torch.long, device=cand.device)
        W = np.zeros(0)
        Wit = np.zeros((0, m)) if ctx["witnesses"] else None
    return S, W, Wit


# ------------------------------------------------ membership mode: work the Lean proofs let us skip
#
# `alpha_complex_dual(weights=False)` / `alpha_complex_delta(weights=False)` return the complex only
# (the rows; every weight NaN). That is what the engine's Python reference needs (`dualalpha.verified.
# engine.alpha_complex`, `carried_alpha.delta_step`: rows and the delta record, never weights), and it
# frees the builder to skip QPs whose verdict is already implied — as the Lean engine does
# (`lean/Synthetic`, "Work the proofs let the program skip"). Each shortcut below changes WHICH QPs are
# solved and against WHICH constraint set, never how a verdict is certified: every QP still goes
# through `_decide_rows` (float64 with margins, exact rational fallback). The output must equal the
# engine's and the weights=True build's (tests/test_alpha.py, tests/test_engine.py; findings
# `docs/findings/python_from_lean_geometry_2026-12-10.md`). Unweighted input only (power=None: the Lean
# engine's setting), link mode only (`ctx["link"]`). Switch for measurements: DUALALPHA_TOPDOWN=0.
# Tried and dropped (findings): restricting each edge's QP to the common 2r ball of its two vertices
# (`qp_lift`; exact, half the constraints) made no QP faster here and cost a Gram block per edge.
_TOP_DOWN = os.environ.get("DUALALPHA_TOPDOWN", "1") not in ("0", "")


def _facets(rows: np.ndarray) -> np.ndarray:
    """Every facet of the (sorted) rows, each a sorted row, with repetitions (`isin_rows` allows them)."""
    if not len(rows):
        return np.zeros((0, max(rows.shape[1] - 1, 0)), dtype=np.int64)
    return np.concatenate([np.delete(rows, i, axis=1) for i in range(rows.shape[1])])


def _top_down_known(ctx: dict, A2: np.ndarray, n_edges: int, max_dim: int, stats: dict,
                    T: dict) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """THE TOP-DOWN PASS WITH LOOK-AHEAD (Lean `Synthetic.topDown`; `topDown_sound`, `pseudo_ok_from`,
    `clique_sound`, `decideKnown_sound`). Returns known verdicts {d: (accepted rows, rejected rows)},
    both lexicographic, for d = 3 .. the top level reached; the builder then looks every candidate
    of dimension >= 3 up here and solves a QP only for the ones not known.

    Levels (look-ahead). G_3 = the lazy cofaces of the accepted triangles A2 (decided exactly before,
    as now), G_{d+1} = the lazy cofaces of G_d — NO verdicts in between — up to dimension
    max(max_dim, m) (a simplex above max_dim is never output, but its one witness certifies all its
    faces). Stop rule (Lean's): a level beyond max_dim that is larger than the one below, or any
    level above 64 (|edges| + N) rows, is dropped with everything above it.

    Top-down. From the top level down: a row of G_d that is a facet of an accepted row of G_{d+1}
    is ACCEPTED WITH NO QP (an alpha complex is closed under faces: `Carried.alphaMem_face`, used by
    `topDown_sound`); every other row is decided by its QP. Every decided row of G_d is a clique of
    alpha edges whose triangles are in A2, so its QP is solved against the link of its first
    triangle (`_solve_dimension_link(prefix=3)`, exact by `qp_lift` / `qp_restrict_link`).

    Exactness. Every true d-simplex of the alpha complex (d >= 3) lies in G_d (its faces are
    members, so its triangles are in A2, and by induction its facets in G_{d-1}); so the known
    verdicts cover every candidate of the bottom-up builder at the dimensions reached, and the
    complex is the same set: each verdict is either a certified QP (as before) or a face of a
    certified accepted simplex (mathematically exact). In floating point the only question is
    whether the Python's certified verdicts are themselves exact (they are meant to be: margins +
    exact rational fallback); a contradiction (a known-accepted row that is not a candidate) raises."""
    t0 = time.perf_counter()
    N, m = ctx["N"], ctx["m"]
    cdev = ctx["indptr_t"].device
    top = max(int(max_dim), int(m))
    cap = 64 * (int(n_edges) + N)
    levels = []
    F = torch.as_tensor(np.asarray(A2, dtype=np.int64).reshape(-1, 3), device=cdev)
    for d in range(3, top + 1):
        parts, count, over = [], 0, False
        for c in _candidates_batched(F, d, N, None, None, None):
            count += int(c.shape[0])
            if count > cap or (d > max_dim and count > F.shape[0]):
                over = True                  # the stop rule
                break
            parts.append(c)
        if over or count == 0:
            break
        F = torch.cat(parts)
        levels.append((d, F))
    T["topdown_levels"] = T.get("topdown_levels", 0.0) + time.perf_counter() - t0
    info = dict(levels=[int(G.shape[0]) for _, G in levels], qps=[], inherited=[], seconds=[])
    known: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    faces = None
    for d, G in reversed(levels):
        t0 = t_level = time.perf_counter()
        G_np = G.cpu().numpy()
        inh = isin_rows(G_np, faces) if faces is not None and len(faces) else np.zeros(len(G_np), bool)
        todo = np.flatnonzero(~inh)
        T["topdown_faces"] = T.get("topdown_faces", 0.0) + time.perf_counter() - t0
        acc = inh.copy()
        if len(todo):
            S, _, _ = _solve_dimension_link(G[torch.as_tensor(todo, device=G.device)], d, ctx, stats, T,
                                            prefix=3)
            S_np = S.cpu().numpy()
            if len(S_np):
                acc |= isin_rows(G_np, S_np)
        t0 = time.perf_counter()
        info["qps"].insert(0, int(len(todo)))
        info["inherited"].insert(0, int(inh.sum()))
        info["seconds"].insert(0, round(time.perf_counter() - t_level, 3))
        if d <= max_dim:
            known[d] = (G_np[acc], G_np[~acc])
        faces = _facets(G_np[acc])
        T["topdown_faces"] = T.get("topdown_faces", 0.0) + time.perf_counter() - t0
    stats["topdown"] = info
    return known


def _decide_known(cand: torch.Tensor, k: int, known, ctx: dict, stats: dict, T: dict):
    """The candidates of dimension k (lexicographic) with the known verdicts of the top-down pass
    (Lean `Cfg.decideKnown`, `decideKnown_sound`): known ones are looked up, the others (none when
    the look-ahead reached k) are solved as usual. Returns the accepted rows IN CANDIDATE ORDER
    (lexicographic: no sort needed, Lean `build_sorted`) and NaN weights."""
    t0 = time.perf_counter()
    c_np = cand.cpu().numpy()
    acc, rej = known
    ina = isin_rows(c_np, acc)
    inr = isin_rows(c_np, rej)
    unk = np.flatnonzero(~(ina | inr))
    stats["n_known"] = stats.get("n_known", 0) + int(len(c_np) - len(unk))
    T["known"] = T.get("known", 0.0) + time.perf_counter() - t0
    keep = ina.copy()
    if len(unk):
        S, _, _ = _solve_dimension_link(cand[torch.as_tensor(unk, device=cand.device)], k, ctx, stats, T)
        if S.shape[0]:
            keep[unk] = isin_rows(c_np[unk], S.cpu().numpy())
    if int(ina.sum()) != len(acc):
        raise RuntimeError(f"dimension {k}: {len(acc) - int(ina.sum())} simplices accepted by the "
                           "top-down pass are not candidates (a face was rejected): inconsistent float "
                           "verdicts, report this input (DUALALPHA_TOPDOWN=0 avoids the pass)")
    S = cand[torch.as_tensor(np.flatnonzero(keep), device=cand.device)]
    return S, np.full(int(S.shape[0]), np.nan)


def _input_digest(P: np.ndarray, power) -> str:
    import hashlib
    h = hashlib.blake2b(np.ascontiguousarray(P, dtype=np.float64).tobytes(), digest_size=16)
    h.update(b"none" if power is None else np.ascontiguousarray(power, dtype=np.float64).tobytes())
    return h.hexdigest()


_PRUNE_TO_ALPHA_EDGES = os.environ.get("DUALALPHA_PRUNE", "1") not in ("0", "")
# "link": from dimension 2 the QP of sigma keeps the constraints of the link of its facet
# (`_solve_dimension_link`); "vertex": of the alpha neighbours of its smallest vertex
_PRUNE_MODE = os.environ.get("DUALALPHA_PRUNE_MODE", "link").strip().lower()


def _budget_message(k: int, max_simplices: int) -> str:
    """The text of the batched builder's budget refusal at dimension k (the only text)."""
    return (f"dimension {k}: candidates plus prior simplices exceed budget {max_simplices}; "
            f"dense clouds above their circumradius can generate combinatorially many simplices")


# DUALALPHA_EARLY_REFUSAL=0: decide a budget refusal only where it was decided before
_EARLY_REFUSAL = os.environ.get("DUALALPHA_EARLY_REFUSAL", "1") not in ("0", "")


class _EarlyRefusal:
    """The refusal of dimension k + 1, decided while dimension k is still being solved.

    The builder refuses dimension k + 1 when, enumerating its candidates (the lazy
    expansion of the accepted k-simplices A_k, `_candidates_batched`), their count c
    plus the n simplices accepted in dimensions <= k exceeds the budget B: at the first
    candidate slice where the running count does, so exactly when c >= 1 and
    c + n > B (c = 0 ends the build instead). Before this, every QP of dimension k was
    solved first, then the refusal came; for the dense classes of dimension 3 the
    QPs of the dimension below the refused one were hours of the 26 Nov 2026 run.

    Why deciding it early is exact. Let A' be the k-simplices accepted so far (the
    prior build's, `known`, are accepted from the start) and n_0 the simplices of
    dimensions < k. (1) A' is a subset of A_k: the verdicts of the remaining chunks
    only add rows. (2) The candidates of dimension k + 1 >= 2 are the (k+1)-sets all of
    whose k-faces lie in A_k (`_candidates_batched`: two of them generate the pair, the
    others are checked), a condition monotone in A_k: c(A') <= c(A_k). The Cech graph
    is not read there (only at k = 1, and k + 1 >= 2 here). (3) Hence if c(A') >= 1 and
    c(A') + n_0 + |A'| > B, then c(A_k) >= 1 and c(A_k) + n_0 + |A_k| > B: the build
    WILL refuse at dimension k + 1, which it reaches (A_k is nonempty, k + 1 <=
    max_dim: the caller's condition), with the same text (`_budget_message`: no counts
    in it). Nothing between the two points can end the build otherwise except an
    error (an exact solve that does not terminate, an out-of-memory below the last
    retry): such a build used to crash, and is now refused when the refusal is
    proven before the failing chunk. The GPU's out-of-memory retries rebuild the same
    simplices, so the decision does not depend on them.

    The check enumerates c(A') only up to the first count that proves the refusal, at
    row fractions spaced geometrically (wider when the projection is far below the
    budget), so a build that is not refused pays a fraction of one enumeration of
    dimension k + 1 (which it makes anyway). Measured (30 Nov 2026): it fires late (~98 % of
    the rows of dimension 3 on a test cloud), because the chunks run by link width ascending
    and the dense part, where the next dimension's candidates are, comes last; the chunk order
    is not changed for it (on CUDA a chunk's composition can move the weights' last bits)."""

    def __init__(self, k, n_before, budget, N, n_rows, known, stats, T):
        self.k, self.n0, self.B, self.N = int(k), int(n_before), int(budget), int(N)
        self.R = max(1, int(n_rows))
        self.known = known
        self.next = max(1, self.R // 16)
        self.stats, self.T = stats, T

    def __call__(self, acc_rows, rows_done):
        if rows_done < self.next or rows_done >= self.R:
            return            # at the end the builder decides it itself, as always
        t0 = time.perf_counter()
        parts = ([self.known] if self.known is not None and self.known.shape[0] else []) + \
            [a for a in acc_rows if a.shape[0]]
        n_acc = sum(int(a.shape[0]) for a in parts)
        need = max(0, self.B - self.n0 - n_acc) + 1        # c(A') >= need: refused
        count = 0
        if n_acc >= 2:
            prev = torch.cat([a.to(parts[0].device) for a in parts])
            prev = prev[_lex_order(prev, max(self.N, 1))]
            self.stats["early_refusal_checks"] = self.stats.get("early_refusal_checks", 0) + 1
            for c in _candidates_batched(prev, self.k + 1, self.N, None, None, None,
                                         pair_chunk=int(min(1 << 20, max(4096, need)))):
                count += int(c.shape[0])
                if count >= need:
                    self.T["early_refusal"] = self.T.get("early_refusal", 0.0) + time.perf_counter() - t0
                    self.stats["early_refusal_at"] = round(rows_done / self.R, 4)
                    raise AlphaBudgetExceeded(_budget_message(self.k + 1, self.B))
            del prev
        f = rows_done / self.R
        proj = self.n0 + (n_acc + count) / f
        self.next = rows_done + max(1, int(rows_done * (0.5 if proj > 0.5 * self.B else 3.0)))
        self.T["early_refusal"] = self.T.get("early_refusal", 0.0) + time.perf_counter() - t0


def _dense_adjacency(N: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    A = np.zeros((N, N), dtype=bool)
    A[a, b] = True
    return A


def _restrict_to_alpha_edges(ctx: dict, edges: np.ndarray, budget: int):
    """From dimension 2 on, each vertex's QP keeps only the constraints of its ALPHA
    neighbours (the accepted edges), not every Cech neighbour.

    Why that is exact. Let x be an accepted vertex, R_x = B_x n V_x its restricted
    power cell (nonempty) and R'_x = B_x n {y : pow(y, x) <= pow(y, j) for every j
    with {x, j} accepted}. R_x is a subset of R'_x. If some y were in R'_x but not in
    R_x, walk from a point z of R_x to y (R'_x is convex): at the last point w of the
    segment still in R_x, some constraint j becomes violated just past w, so
    pow(w, j) = pow(w, x) <= a1 — w lies in B_x n B_j n V_x n V_j, so {x, j} is an
    alpha edge, and its constraint holds on all of [w, y] (w on its boundary, y
    inside: convexity), a contradiction. So R_x = R'_x, and for every simplex sigma
    with smallest vertex x the face V_sigma n B is the same set computed either way:
    the QP's optimum c* is the same whenever either one is <= c1 (the cutoff), and
    both are above it otherwise. The verdicts are the same, the accepted weights the
    same optimum. The edges are exact (every verdict of dimension 1 is certified),
    so nothing here rests on floating point. The constraints dropped are those of
    Cech neighbours whose bisector never reaches R_x: slack at every optimum."""
    N = ctx["N"]
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    a = np.concatenate([E[:, 0], E[:, 1]])
    b = np.concatenate([E[:, 1], E[:, 0]])
    o = np.lexsort((b, a))
    a, b = a[o], b[o]
    indptr = np.zeros(N + 1, dtype=np.int64)
    np.add.at(indptr, a + 1, 1)
    indptr = np.cumsum(indptr)
    indices = b.copy()
    deg = np.diff(indptr)
    cdev = ctx["indptr_t"].device
    old = ctx["grams"]
    link = _PRUNE_MODE == "link" and N <= 30000          # a dense N x N adjacency
    ctx.update(indptr=indptr, indices=indices, deg=deg,
               indptr_t=torch.as_tensor(indptr, device=cdev),
               edge_keys=torch.as_tensor(np.repeat(np.arange(N, dtype=np.int64), deg) * N
                                         + indices, device=cdev),
               exact_cache={}, link=link,
               adj=_dense_adjacency(N, a, b) if link else None,
               grams=_Grams(old.P, old.pw, indptr, indices, ctx["dev64"],
                            cache_bytes=budget // 4, scratch_bytes=budget // 4,
                            batched_matmul=old.bmm))
    if ctx["witnesses"]:
        ctx.update(indptr_64=torch.as_tensor(indptr, device=ctx["dev64"]),
                   indices_64=torch.as_tensor(indices, device=ctx["dev64"]))


#: the float reference works in units of the radius (`scale`, a power of two) and squares it (`scale * scale`,
#: the power weights, the witnesses); outside these exponents those products underflow / overflow
SCALE_EXP_LIMIT = 500


class ReferenceScaleError(ValueError):
    """The Python float reference cannot represent this input faithfully (extreme scale or subnormal
    coordinates). It used to return a WRONG complex silently (e.g. 0 vertices at radius 1e-300: scale**2
    underflowed to 0 and the vertex weights became NaN); now it refuses. The Lean engine (exact dyadic
    arithmetic, `dualalpha.verified.engine`, DUALALPHA_ENGINE=lean) has no such limit."""


def _reference_scale(P_in: np.ndarray, radius: float) -> float:
    """The power of two nearest the radius (dividing by it is exact), or ReferenceScaleError when the
    float reference would silently lose the input: |log2 radius| > SCALE_EXP_LIMIT (scale**2 is then
    subnormal / zero / infinite), coordinates more than 2**SCALE_EXP_LIMIT radii away from 0 (squared
    distances overflow), or subnormal nonzero coordinates (they carry fewer than 53 bits)."""
    r = float(radius)
    if not (np.isfinite(r) and r > 0):
        raise ValueError(f"radius must be positive and finite; got {radius}")
    e = int(np.round(np.log2(r)))
    if abs(e) > SCALE_EXP_LIMIT:
        raise ReferenceScaleError(
            f"radius {r:.3g} = 2^{e}: outside the Python float reference's range (|log2 r| <= "
            f"{SCALE_EXP_LIMIT}; its scale**2 would under/overflow and the complex would be silently wrong). "
            "Use the Lean engine (DUALALPHA_ENGINE=lean, exact), or rescale the input by a power of two.")
    scale = float(2.0 ** e)
    P = np.asarray(P_in, dtype=np.float64)
    if P.size:
        a = np.abs(P)
        if not np.isfinite(a).all():
            raise ValueError("points must be finite")
        if float(a.max()) / scale > 2.0 ** SCALE_EXP_LIMIT:
            raise ReferenceScaleError(
                f"coordinates up to {float(a.max()):.3g} at radius {r:.3g}: squared distances in units of the "
                "radius overflow in the Python float reference. Use the Lean engine (DUALALPHA_ENGINE=lean).")
        tiny = (a > 0) & (a < np.finfo(np.float64).tiny)
        if tiny.any():
            raise ReferenceScaleError(
                f"{int(tiny.sum())} subnormal coordinate(s) (|x| < 2^-1022): the Python float reference "
                "loses their bits silently. Use the Lean engine (DUALALPHA_ENGINE=lean, exact).")
    return scale


def _batched_setup(P_in, radius, power=None, device=None, qp_device=None, dtype=None,
                   w_max=None, max_iter=64, recheck_rel=None, batch=None, witnesses=True,
                   mem_budget=None) -> dict:
    """The first half of the batched builder, shared with `alpha_complex_delta`: the
    scaling, the Cech graph, the QP context `ctx` and the vertices (dimension 0). Every
    later dimension is decided against the `ctx` returned here, so two callers that use
    it decide every candidate with the same arithmetic."""
    if P_in.ndim != 2:
        raise ValueError(f"points must be (N, m); got {P_in.shape}")
    if not (radius > 0):
        raise ValueError(f"radius must be positive; got {radius}")
    N, m = P_in.shape
    graph_dev = resolve_device(device)
    # where each half runs: see `_alpha_complex_dual_reference` — graph on the GPU (MPS
    # included), QP on CUDA or the CPU in float64, or `qp_device="mps"` for a float32
    # screen with the float64 authority and certification on the CPU
    dev = torch.device(qp_device) if qp_device is not None else (
        torch.device("cpu") if graph_dev.type == "mps" else graph_dev)
    dt = _working_dtype(dev, dtype)
    if dev.type == "mps" and dt == torch.float64:
        raise ValueError("MPS has no float64 (Metal has no double): the QP runs there "
                         "in float32, as a screen only — leave `dtype` unset")
    dev64 = dev if dev.type in ("cpu", "cuda") else torch.device("cpu")
    cdev = dev if dev.type == "cuda" else torch.device("cpu")      # candidate arrays
    pw_in = np.zeros(N) if power is None else np.asarray(power, dtype=np.float64)
    # units of the radius, by a power of two (exact): see the reference
    scale = _reference_scale(P_in, radius)
    P = P_in / scale
    pw_np = pw_in / (scale * scale)
    a1 = (float(radius) / scale) ** 2
    gdt = _working_dtype(graph_dev, None)
    tol = 1e-11 if dt == torch.float64 else 1e-5
    if recheck_rel is None:
        recheck_rel = 1e-9 if dt == torch.float64 else 1e-3
    budget = int(mem_budget) if mem_budget is not None else _default_mem_budget(dev)
    T: Dict[str, float] = {}

    t0 = time.perf_counter()
    indptr, indices = _cech_graph(P, a1, pw_np, graph_dev, gdt, csr=True)
    _sync(graph_dev)
    T["cech_graph"] = time.perf_counter() - t0
    deg = np.diff(indptr)
    stats = dict(n_points=N, m=m, radius=float(radius), graph_device=str(graph_dev),
                 graph_dtype=str(gdt).replace("torch.", ""),
                 n_candidates=0, n_accepted=0,
                 n_equality_only=0, n_active_set=0, n_exact_fallback=0, n_undecided=0,
                 n_exact_rational=0, n_screened=0,
                 max_degree=int(deg.max()) if N else 0,
                 dim_sizes=[], method="batched", mem_budget=budget,
                 input_digest=_input_digest(P_in, power))
    grams = _Grams(P, pw_np, indptr, indices, dev64, cache_bytes=budget // 4,
                   scratch_bytes=budget // 4, batched_matmul=_GRAM_BATCHED_MATMUL)
    ctx = dict(dev=dev, dt=dt, dev64=dev64, N=N, m=m, deg=deg, indptr=indptr,
               indices=indices, pw=pw_np, a1=a1, scale=scale, budget=budget, batch=batch,
               w_max=w_max, max_iter=max_iter, tol=tol, recheck_rel=recheck_rel,
               witnesses=witnesses, grams=grams, exact_cache={},
               exact_ctx=(P_in, None if power is None else pw_in, float(radius), scale),
               indptr_t=torch.as_tensor(indptr, device=cdev),
               edge_keys=torch.as_tensor(np.repeat(np.arange(N, dtype=np.int64), deg) * N
                                         + indices, device=cdev))
    if witnesses:
        ctx.update(P64=torch.as_tensor(P, device=dev64),
                   indptr_64=torch.as_tensor(indptr, device=dev64),
                   indices_64=torch.as_tensor(indices, device=dev64))

    # k = 0: as in the reference (the hidden-vertex test), the QP for the vertices
    # not certainly inside their own power cell
    t0 = time.perf_counter()
    alive = [i for i in range(N) if a1 + pw_np[i] >= 0]
    direct, to_test = [], []
    for i in alive:
        nb = indices[indptr[i]:indptr[i + 1]]
        if len(nb):
            d2 = ((P[nb] - P[i]) ** 2).sum(1)
            Uj = 0.5 * (pw_np[nb] - pw_np[i] - d2)
            if not np.all(Uj < -1e-9 * (np.abs(pw_np[nb]) + abs(pw_np[i]) + d2)):
                to_test.append(i)
                continue
        direct.append(i)
    T["vertices"] = time.perf_counter() - t0
    stats["n_vertices_tested"] = len(to_test)
    v_rows = [np.asarray(direct, dtype=np.int64)]
    v_w = [-pw_in[np.asarray(direct, dtype=np.int64)]]
    v_wit = [P_in[np.asarray(direct, dtype=np.int64)]] if witnesses else None
    if to_test:
        stats["n_candidates"] += len(to_test)
        cand = torch.as_tensor(np.asarray(to_test, dtype=np.int64)[:, None], device=cdev)
        S, W, Wit = _solve_dimension(cand, 0, ctx, stats, T)
        v_rows.append(S[:, 0].cpu().numpy())
        v_w.append(W)
        if witnesses:
            v_wit.append(Wit)
    vr = np.concatenate(v_rows)
    o = np.argsort(vr, kind="stable")
    arrays = {0: (vr[o][:, None], np.concatenate(v_w)[o])}
    wit_arrays = {0: np.concatenate(v_wit)[o].reshape(len(vr), m)} if witnesses else None
    stats["n_hidden"] = len(alive) - len(vr)
    stats["dim_sizes"].append(len(vr))
    stats["n_accepted"] += len(vr)
    n_total = len(vr)
    return dict(N=N, m=m, cdev=cdev, ctx=ctx, stats=stats, T=T, arrays=arrays,
                wit_arrays=wit_arrays, n_total=n_total, vr=vr, o=o, indices=indices,
                grams=grams, budget=budget)


def _alpha_complex_dual_batched(points, radius, max_dim=None, power=None, device=None,
                                qp_device=None, dtype=None, w_max=None, max_iter=64,
                                max_simplices=2_000_000, recheck_rel=None, batch=None,
                                return_detail=False, witnesses=True, build_complex=True,
                                mem_budget=None, prior=None, weights=True):
    """`alpha_complex_dual(method="batched")`. Same arguments, same results."""
    if not build_complex and not return_detail:
        raise ValueError("build_complex=False requires return_detail=True")
    if batch is not None and batch < 1:
        raise ValueError("batch must be positive")
    if not weights and witnesses:
        raise ValueError("weights=False (membership only) requires witnesses=False")
    t_start = time.perf_counter()
    P_in = np.asarray(points, dtype=np.float64)
    prior_arrays = None
    if prior is not None:
        if witnesses:
            raise ValueError("prior= is for witnesses=False builds")
        if prior.stats.get("weights") is False:
            raise ValueError("prior= needs a build with weights (this one was built with weights=False)")
        pp = prior.stats
        if pp.get("n_points") != len(P_in) or not (float(pp.get("radius", np.inf)) <= float(radius)):
            raise ValueError("prior must be a build on the same points at a radius <= this one")
        if pp.get("input_digest") != _input_digest(P_in, power):
            raise ValueError("prior was built on other points or powers")
        prior_arrays = prior.arrays
    S0 = _batched_setup(P_in, radius, power=power, device=device, qp_device=qp_device,
                        dtype=dtype, w_max=w_max, max_iter=max_iter, recheck_rel=recheck_rel,
                        batch=batch, witnesses=witnesses, mem_budget=mem_budget)
    N, cdev, ctx, stats, T = S0["N"], S0["cdev"], S0["ctx"], S0["stats"], S0["T"]
    dev, dt = ctx["dev"], ctx["dt"]
    arrays, wit_arrays, n_total, vr, o = S0["arrays"], S0["wit_arrays"], S0["n_total"], S0["vr"], S0["o"]
    indices, grams, budget = S0["indices"], S0["grams"], S0["budget"]

    acc_vertex = torch.zeros(N, dtype=torch.bool, device=cdev)
    acc_vertex[torch.as_tensor(vr, device=cdev)] = True
    prev = torch.as_tensor(vr[o][:, None], device=cdev)
    indices_c = torch.as_tensor(indices, device=cdev)
    # membership mode (weights=False): the top-down pass of `_top_down_known`
    member = (not weights) and power is None and prior is None
    stats["weights"] = bool(weights)
    top_down = member and _TOP_DOWN and max_simplices is None
    known_td: dict = {}
    m = ctx["m"]
    k = 1
    while prev.shape[0] and (max_dim is None or k <= max_dim):
        t0 = time.perf_counter()
        parts, count = [], 0
        # joined pairs are generated in slices no larger than the budget left (so a
        # refused dimension is never materialised whole), but not below 4096
        pair_chunk = 1 << 20 if max_simplices is None else \
            int(min(1 << 20, max(4096, max_simplices - n_total + 1)))
        _progress("dual", k, n_total, None, N)
        for c in _candidates_batched(prev, k, N, ctx["indptr_t"], indices_c, acc_vertex,
                                     pair_chunk=pair_chunk):
            count += int(c.shape[0])
            if max_simplices is not None and count + n_total > max_simplices:
                raise AlphaBudgetExceeded(_budget_message(k, max_simplices))
            parts.append(c)
        T["candidates"] = T.get("candidates", 0.0) + time.perf_counter() - t0
        if count == 0:
            break
        cand = torch.cat(parts)
        del parts
        stats["n_candidates"] += count
        _progress("dual", k, n_total, count, N)
        known = None
        if prior_arrays is not None and k in prior_arrays and len(prior_arrays[k][0]):
            # simplices of the prior build (same points and powers, a smaller radius):
            # in the complex here with the same weight (the alpha filtration of a fixed
            # power diagram), so their QPs are not solved again
            t0 = time.perf_counter()
            pk = torch.as_tensor(np.asarray(prior_arrays[k][0], dtype=np.int64), device=cdev)
            hit = _RowSet(pk, max(N, 1)).contains(cand)
            if bool(hit.any()):
                if int(hit.sum()) != pk.shape[0]:
                    raise RuntimeError("prior: a simplex of the prior build is not a "
                                       "candidate here (not the same points and powers?)")
                known = (pk, np.asarray(prior_arrays[k][1], dtype=np.float64))
                cand = cand[~hit]
                stats["n_reused"] = stats.get("n_reused", 0) + int(pk.shape[0])
            T["reuse"] = T.get("reuse", 0.0) + time.perf_counter() - t0
        early = None
        if max_simplices is not None and _EARLY_REFUSAL and (max_dim is None or k + 1 <= max_dim):
            # the next dimension's budget refusal, decided while this one is solved
            # (exact: `_EarlyRefusal`)
            early = _EarlyRefusal(k, n_total, max_simplices, N, int(cand.shape[0]),
                                  None if known is None else known[0], stats, T)
        if k == 3 and top_down and ctx.get("link") and not known_td:
            # the top-down pass over dimensions 3 .. max(max_dim, m) (Lean `topDown_sound`)
            known_td.update(_top_down_known(ctx, arrays[2][0], len(arrays[1][0]),
                                            m if max_dim is None else max_dim, stats, T))
        if k in known_td:
            S, W = _decide_known(cand, k, known_td[k], ctx, stats, T)
            arrays[k] = (S.cpu().numpy(), W)          # candidate order is lexicographic
        else:
            if k >= 2 and ctx.get("link"):
                S, W, Wit = _solve_dimension_link(cand, k, ctx, stats, T, on_chunk=early)
            else:
                S, W, Wit = _solve_dimension(cand, k, ctx, stats, T, on_chunk=early)
            if known is not None:
                S = torch.cat([known[0].to(S.device), S])
                W = np.concatenate([known[1], W])
            t0 = time.perf_counter()
            o = _lex_order(S, max(N, 1))
            S = S[o]
            o_np = o.cpu().numpy()
            arrays[k] = (S.cpu().numpy(), W[o_np] if weights else np.full(len(o_np), np.nan))
            if witnesses:
                wit_arrays[k] = Wit[o_np]
            T["assembly"] = T.get("assembly", 0.0) + time.perf_counter() - t0
        stats["dim_sizes"].append(int(S.shape[0]))
        stats["n_accepted"] += int(S.shape[0])
        n_total += int(S.shape[0])
        prev = S
        if k == 1 and _PRUNE_TO_ALPHA_EDGES and (max_dim is None or max_dim >= 2):
            t0 = time.perf_counter()
            _restrict_to_alpha_edges(ctx, arrays[1][0], budget)
            stats["max_degree_alpha"] = int(ctx["deg"].max()) if N else 0
            T["restrict"] = time.perf_counter() - t0
        k += 1
    stats["gram_cache_bytes"] = grams.cache_bytes
    stats["gram_cache_hits"] = grams.hits
    if not weights:                  # membership only: no weight is reported (some were never computed)
        arrays = {d: (a[0], np.full(len(a[0]), np.nan)) for d, a in arrays.items()}

    t0 = time.perf_counter()
    K = SimplicialComplex.from_sorted_arrays({d: a[0] for d, a in arrays.items()},
                                             truncation_dim=max_dim) if build_complex else None
    T["complex"] = time.perf_counter() - t0
    T["total"] = time.perf_counter() - t_start
    stats["timings"] = {key: round(v, 6) for key, v in T.items()}
    if not return_detail:
        return K
    return AlphaResult(complex=K, device=str(dev), dtype=str(dt).replace("torch.", ""),
                       stats=stats, arrays=arrays, witness_arrays=wit_arrays)


# ------------------------------------------------------------------ the delta update

def _mixed_radix_keys(a: np.ndarray, lo: int, base: int) -> np.ndarray:
    """key(row) = sum_j (row_j - lo) base^(w-1-j), int64: an injective, order-preserving code of rows
    with entries in [lo, lo + base) (lexicographic order of rows = numeric order of keys). The caller
    checks base^w <= 2^62 (no overflow)."""
    w = a.shape[1]
    if w == 0:
        return np.zeros(len(a), dtype=np.int64)
    key = a[:, 0] - lo
    for j in range(1, w):
        key = key * base + (a[:, j] - lo)
    return key


class _RowKeys:
    """Exact membership of int rows in a fixed set of rows of the same width: the set's mixed-radix
    keys (`_mixed_radix_keys`), sorted once, against which each query is a binary search. A query row
    with an entry outside the set's range [lo, hi] is not a member (its key is never formed). None of
    this is hashing: keys are injective. `ok` is False when base^w would overflow int64 (the caller
    then falls back to the lexicographic merge)."""

    def __init__(self, b: np.ndarray):
        b = np.asarray(b, dtype=np.int64)
        self.w = b.shape[1]
        self.n = len(b)
        if not self.n:
            self.ok = True
            return
        self.lo, self.hi = (int(b.min()), int(b.max())) if self.w else (0, 0)
        self.base = self.hi - self.lo + 1
        self.ok = self.base ** max(self.w, 1) <= (1 << 62)
        if self.ok:
            self.keys = np.sort(_mixed_radix_keys(b, self.lo, self.base))

    def contains(self, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.int64)
        out = np.zeros(len(a), dtype=bool)
        if not self.n or not len(a):
            return out
        inr = ((a >= self.lo) & (a <= self.hi)).all(1) if self.w else np.ones(len(a), dtype=bool)
        q = _mixed_radix_keys(a[inr], self.lo, self.base)
        pos = np.searchsorted(self.keys, q)
        np.minimum(pos, len(self.keys) - 1, out=pos)
        out[inr] = self.keys[pos] == q
        return out


def _isin_rows_merge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`isin_rows` by a lexicographic merge (any int64 entries; the reference)"""
    c = np.concatenate([b, a])
    tag = np.r_[np.zeros(len(b), np.int8), np.ones(len(a), np.int8)]
    o = np.lexsort((tag,) + tuple(c[:, j] for j in range(c.shape[1] - 1, -1, -1)))
    cs, ts = c[o], tag[o]
    new = np.r_[True, (cs[1:] != cs[:-1]).any(1)]
    gid = np.cumsum(new) - 1
    has_b = np.zeros(int(gid[-1]) + 1, dtype=bool)
    has_b[gid[ts == 0]] = True
    out = np.empty(len(c), dtype=bool)
    out[o] = has_b[gid]
    return out[len(b):]


def isin_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """mask over the rows of `a` (n, w) int: is the row also a row of `b` (n', w)? Exact,
    duplicates allowed on either side: b's rows as sorted mixed-radix int64 keys (`_RowKeys`;
    injective, no hashing) and a binary search per row of a, or, when the keys would overflow
    int64, a lexicographic merge (`_isin_rows_merge`). Both give the same mask
    (tests/test_carried_alpha.py::test_isin_rows_keys_equal_the_merge)."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if a.ndim != 2:
        raise ValueError("rows must be 2-D")
    if not len(a) or not len(b):
        return np.zeros(len(a), dtype=bool)
    if b.shape[1] != a.shape[1]:
        raise ValueError(f"rows of width {a.shape[1]} against rows of width {b.shape[1]}")
    rk = _RowKeys(b)
    if rk.ok:
        return rk.contains(a)
    return _isin_rows_merge(a, b)


def _well_formed(a: np.ndarray) -> bool:
    """Rows strictly increasing, rows strictly lexicographic (Lean `wellFormed`): then
    `lex_sorted_rows(a)` is `a` itself."""
    if a.shape[1] > 1 and len(a) and not bool((a[:, 1:] > a[:, :-1]).all()):
        return False
    if len(a) < 2:
        return True
    d = a[1:] != a[:-1]
    first = np.argmax(d, axis=1)                       # first differing column of consecutive rows
    r = np.arange(len(a) - 1)
    return bool(d.any(1).all() and (a[1:][r, first] > a[:-1][r, first]).all())


def lex_sorted_rows(a: np.ndarray) -> np.ndarray:
    """the distinct rows of `a`, each sorted increasingly, in lexicographic order"""
    a = np.sort(np.asarray(a, dtype=np.int64), axis=1)
    if not len(a):
        return a
    return np.unique(a, axis=0)


def lazy_cofaces(faces: np.ndarray, edges: np.ndarray, N: int, rows_per_chunk: int = 4_000_000,
                 limit: Optional[int] = None) -> np.ndarray:
    """The k-simplices ALL of whose (k-1)-faces lie in `faces` ((M, k) rows, k >= 2), as
    sorted rows in lexicographic order: the lazy candidate set (Lazy_{k-1})_k of Carlsson &
    Carlsson, Def. 2. An independent implementation of `_candidates_batched` (used by
    `alpha_complex_delta` and checked against the builder in tests/test_carried_alpha.py).

    Each sigma = tau + (v,) is generated once, from tau = sigma minus its largest vertex: v
    runs over the common neighbours (in the 1-skeleton `edges`) of tau's vertices larger
    than tau's last vertex, then the other k facets are looked up in `faces`. Faces are
    taken in chunks holding at most ~`rows_per_chunk` raw candidates; `limit` raises
    AlphaBudgetExceeded as soon as more than `limit` candidates have passed the facet test
    (the count only grows, so this is the same refusal as counting them all)."""
    F = np.asarray(faces, dtype=np.int64)
    k = F.shape[1] if F.ndim == 2 else 0
    if k < 2:
        raise ValueError("lazy_cofaces builds dimension >= 2 from faces of dimension >= 1")
    if not len(F):
        return np.zeros((0, k + 1), dtype=np.int64)
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    members = _RowKeys(F)                  # F's keys sorted ONCE (not once per chunk and facet)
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
        for drop in range(k):                  # every facet but tau = C without its last vertex
            ok &= members.contains(np.delete(C, drop, axis=1)) if members.ok else \
                isin_rows(np.delete(C, drop, axis=1), F)
        C = C[ok]
        count += len(C)
        if limit is not None and count > limit:
            raise AlphaBudgetExceeded(f"dimension {k}: more than {limit} candidates")
        parts.append(C)
    if not parts:
        return np.zeros((0, k + 1), dtype=np.int64)
    C = np.concatenate(parts)
    # each candidate is generated once (distinct rows), so any sort gives the lexicographic order
    if not len(C):
        return C
    if N ** (k + 1) <= (1 << 62) and C.min() >= 0 and C.max() < N:
        return C[np.argsort(_mixed_radix_keys(C, 0, N), kind="stable")]
    return C[np.lexsort(tuple(C[:, j] for j in range(C.shape[1] - 1, -1, -1)))]


def alpha_complex_delta(points: np.ndarray, radius: float, previous: Dict[int, np.ndarray],
                        max_dim: int, *, neighbours: str = "alpha",
                        device: "str | torch.device | None" = None,
                        qp_device: "str | torch.device | None" = None,
                        dtype: Optional[torch.dtype] = None,
                        max_simplices: Optional[int] = None,
                        mem_budget: Optional[int] = None, batch: Optional[int] = None,
                        w_max: Optional[int] = None, max_iter: int = 64,
                        recheck_rel: Optional[float] = None, weights: bool = True) -> dict:
    """Alpha(points, radius) truncated to dimension `max_dim`, obtained as a DELTA from
    another complex `previous` on the same vertex labels ({k: (n_k, k + 1) int rows}; any
    complex at all, typically the alpha complex of the previous state of a map): which of
    its simplices are deleted, which new ones are inserted. Membership only; the dual QP of
    this module decides every test, so the result is the alpha complex exactly.

    THE TESTS, dimension by dimension (an alpha complex is a simplicial complex, so a
    k-simplex can be in it only if all its (k-1)-faces are):
      deletions   every k-simplex of `previous` is either deleted WITHOUT a QP, because a
                  facet is not in the new complex (k >= 2) or its two vertices are farther
                  than 2r apart (k = 1: no point is within r of both), or it is re-tested
                  by the QP (`kept_tests`) and deleted if the QP rejects it;
      insertions  the k-simplices NOT in `previous` whose facets are all in the new complex:
                  for k = 1 the pairs at distance <= 2r (the new 1-skeleton candidate graph:
                  new edges), for k >= 2 the lazy cofaces of the new (k-1)-skeleton
                  (`lazy_cofaces`): simplices containing a new face, and "empty faces"
                  whose faces were all there before while the simplex was not. Each is
                  tested by the QP (`insert_tests`).
    Edges first, then each higher dimension from the surviving faces only.

    LEMMA (the delta tests exactly the lazy set). kept_tests + insert_tests is the set of
    k-simplices all of whose facets are in the new complex — the candidate set of the
    from-scratch builder at dimension k (`_candidates_batched`) — split by membership in
    `previous`. So the QP work equals the from-scratch build's; what the delta adds is the
    exact event lists (deleted / inserted / deleted-by-face / deleted-by-QP). (Until 10 Dec 2026 the
    delta enumerated its candidates with `lazy_cofaces`, a second, independent implementation; it now uses
    the builder's faster `_candidates_batched`, and the tests compare the two enumerations directly.)

    LEMMA (2r neighbours suffice; `neighbours="2r"`). sigma is in Alpha(P, r) iff the QP
    min |y - x|^2 over {y : |y - v| = |y - x| for v in sigma, |y - z| >= |y - x| for z in P}
    has optimum <= r^2 (x = sigma's smallest vertex). Drop every constraint of a point z
    with |z - x| > 2r. (a) Dropping constraints can only lower the optimum, so a rejection
    of the reduced QP is a rejection of the full one. (b) If the reduced QP accepts with
    optimum point y*, |y* - x| <= r, then every dropped z has |y* - z| >= |z - x| - |y* - x|
    > 2r - r = r >= |y* - x|: y* satisfies the dropped constraints too, so the full QP has
    a feasible point with |y* - x| <= r and accepts. Hence the QP over the points within
    2r of x decides membership exactly. Since x is one of sigma's vertices, the points
    within 2r of ANY vertex (or of all of them, the stronger restriction is x's) suffice.
    This is the Cech graph `_cech_graph` builds (with its rounding margin outward), and
    `neighbours="2r"` uses exactly it in every dimension.

    `neighbours="alpha"` (default) additionally restricts, from dimension 2 on, to the
    alpha neighbours of x / the link of sigma's facet (`_restrict_to_alpha_edges`,
    `_solve_dimension_link`, whose docstrings prove those restrictions exact): the same
    QPs as the from-scratch builder, so the same verdicts bit for bit. "2r" decides the
    same membership with larger QPs; the tests run both against the builder.

    `weights=False` (membership only, what `carried_alpha.delta_step` asks for): every weight NaN, and
    with `neighbours="alpha"` and no `max_simplices` the dimensions >= 3 take their verdicts from the
    top-down pass (`_top_down_known`, Lean `topDown_sound`) — the same complex and the same record
    (the candidates, hence the four counts, are enumerated exactly as before; only which QPs run
    changes).

    THE NEW COMPLEX DOES NOT DEPEND ON `previous` (only the record does: Lean `deltaStep_eq`, the
    build is `build C maxDim`, and `chainPar_eq`): the candidates of each dimension come from the new
    complex's lower dimensions, never from `previous`.

    Returns dict(arrays = {k: (rows (n_k, k + 1) lexicographic, weights = squared alpha
    values)}, deleted / inserted / kept = {k: rows}, deleted_without_qp / deleted_by_qp =
    {k: counts}, kept_tests / insert_tests = {k: counts}, stats, seconds).
    `deleted_without_qp[k]` counts the k-simplices of `previous` that are not even candidates:
    for k >= 2 a facet was deleted; for k = 1 (edges) the two endpoints are farther than 2r
    apart (vertices are never deleted). `deleted_by_face` is the same dictionary under its old
    name (kept for compatibility; for edges it is NOT a face deletion). No simplex cap by
    default (`max_simplices=None`; the synthetic pipeline never passes one since 9 Dec 2026);
    an integer opts in and raises AlphaBudgetExceeded when the candidates of a dimension plus
    the simplices accepted below it exceed it (the builder's rule). `LAST_PROGRESS` records
    the dimension and counts reached (for a clear report when a build runs out of memory)."""
    t_start = time.perf_counter()
    b = _delta_build(points, radius, max_dim, neighbours=neighbours, device=device, qp_device=qp_device,
                     dtype=dtype, max_simplices=max_simplices, mem_budget=mem_budget, batch=batch,
                     w_max=w_max, max_iter=max_iter, recheck_rel=recheck_rel, weights=weights)
    out = _delta_record(previous, b["arrays"], b["cand"], max_dim)
    b["T"]["total"] = time.perf_counter() - t_start
    b["stats"]["timings"] = {key: round(v, 6) for key, v in b["T"].items()}
    out.update(arrays=b["arrays"], stats=b["stats"], seconds=b["T"]["total"])
    return out


def _delta_build(points: np.ndarray, radius: float, max_dim: int, *, neighbours: str = "alpha",
                 device=None, qp_device=None, dtype=None, max_simplices: Optional[int] = None,
                 mem_budget: Optional[int] = None, batch: Optional[int] = None, w_max: Optional[int] = None,
                 max_iter: int = 64, recheck_rel: Optional[float] = None, weights: bool = True) -> dict:
    """The build half of `alpha_complex_delta`: the new complex and, per dimension, its candidate set
    (k = 1: the Cech pairs of alive vertices; k >= 2: `lazy_cofaces` of the new (k-1)-skeleton). It
    reads nothing of `previous` (Lean `deltaStep_eq`: the step is `deltaStepOf C d (build C d) prev`), so
    the builds of a chain's states may run concurrently (`chainPar_eq`;
    `carried_alpha.delta_chain`) and be recorded in order afterwards (`_delta_record`).
    Returns dict(arrays, cand, stats, T)."""
    if neighbours not in ("alpha", "2r"):
        raise ValueError(f"neighbours must be 'alpha' or '2r'; got {neighbours!r}")
    if max_dim is None or max_dim < 0:
        raise ValueError("max_dim must be a dimension >= 0")
    P_in = np.asarray(points, dtype=np.float64)
    S0 = _batched_setup(P_in, radius, power=None, device=device, qp_device=qp_device,
                        dtype=dtype, w_max=w_max, max_iter=max_iter, recheck_rel=recheck_rel,
                        batch=batch, witnesses=False, mem_budget=mem_budget)
    N, cdev, ctx, stats, T = S0["N"], S0["cdev"], S0["ctx"], S0["stats"], S0["T"]
    stats["method"] = f"delta/{neighbours}"
    arrays = {0: S0["arrays"][0]}
    cur = {0: arrays[0][0]}
    cands = {0: None}
    n_total = len(cur[0])
    alive = np.zeros(N, dtype=bool)
    alive[cur[0][:, 0]] = True
    top_down = (not weights) and _TOP_DOWN and neighbours == "alpha" and max_simplices is None
    known_td: dict = {}
    for k in range(1, max_dim + 1):
        t0 = time.perf_counter()
        _progress("delta", k, n_total, None, N)
        if not len(cur[k - 1]):
            cand = np.zeros((0, k + 1), dtype=np.int64)
        elif k == 1:
            ip, ix = ctx["indptr"], ctx["indices"]
            row = np.repeat(np.arange(N, dtype=np.int64), np.diff(ip))
            keep = (ix > row) & alive[row] & alive[ix]
            cand = np.stack([row[keep], ix[keep].astype(np.int64)], 1)
            cand = cand[np.lexsort((cand[:, 1], cand[:, 0]))]
        else:
            # the lazy cofaces of the new (k-1)-skeleton, generated in lexicographic order (each from its
            # facet without the largest vertex, joined with its sibling facets: `_candidates_batched`;
            # Lean `mem_upCands`, `up_rep`: no sort, no dense adjacency) — the same set and order as
            # `lazy_cofaces`, the independent enumeration the tests compare it with, 5-15x faster
            parts, count = [], 0
            for c in _candidates_batched(torch.as_tensor(cur[k - 1], device=cdev), k, N, None, None, None):
                count += int(c.shape[0])
                if max_simplices is not None and count > max_simplices - n_total:
                    raise AlphaBudgetExceeded(_budget_message(k, max_simplices))
                parts.append(c.cpu().numpy())
            cand = np.concatenate(parts) if parts else np.zeros((0, k + 1), dtype=np.int64)
        T["candidates"] = T.get("candidates", 0.0) + time.perf_counter() - t0
        if max_simplices is not None and len(cand) and len(cand) + n_total > max_simplices:
            raise AlphaBudgetExceeded(_budget_message(k, max_simplices))
        _progress("delta", k, n_total, len(cand), N)
        stats["n_candidates"] += len(cand)
        if k == 3 and top_down and ctx.get("link") and len(cur[2]):
            known_td.update(_top_down_known(ctx, cur[2], len(cur[1]), max_dim, stats, T))
        if len(cand) and k in known_td:
            S, W = _decide_known(torch.as_tensor(cand, device=cdev), k, known_td[k], ctx, stats, T)
            S = S.cpu().numpy().astype(np.int64)          # in candidate order: lexicographic
        elif len(cand):
            ct = torch.as_tensor(cand, device=cdev)
            if k >= 2 and ctx.get("link"):
                S, W, _ = _solve_dimension_link(ct, k, ctx, stats, T)
            else:
                S, W, _ = _solve_dimension(ct, k, ctx, stats, T)
            S = S.cpu().numpy().astype(np.int64)
            o = np.lexsort(tuple(S[:, j] for j in range(k, -1, -1)))
            S, W = S[o], np.asarray(W)[o]
        else:
            S, W = np.zeros((0, k + 1), dtype=np.int64), np.zeros(0)
        arrays[k] = (S, W if weights else np.full(len(S), np.nan))
        cur[k] = S
        cands[k] = cand
        stats["dim_sizes"].append(int(len(S)))
        stats["n_accepted"] += int(len(S))
        n_total += len(S)
        if k == 1 and neighbours == "alpha" and _PRUNE_TO_ALPHA_EDGES and max_dim >= 2:
            t0 = time.perf_counter()
            _restrict_to_alpha_edges(ctx, S, S0["budget"])
            T["restrict"] = time.perf_counter() - t0
    return dict(arrays=arrays, cand=cands, stats=stats, T=T)


def _delta_record(previous: Dict[int, np.ndarray], arrays: dict, cand: dict, max_dim: int) -> dict:
    """The record half of `alpha_complex_delta` (Lean `record`, `record_spec`): per dimension, the rows
    of `previous` deleted / kept, the new rows inserted, and the four counts against the candidates."""
    prev = {}
    for k in range(max_dim + 1):
        a = np.asarray(previous.get(k, np.zeros((0, k + 1))), dtype=np.int64).reshape(-1, k + 1)
        # a chain passes the previous output, already well formed (`build_sorted`): checked in O(n)
        # (Lean `wellFormed`, `wellFormed_sound`), re-sorted only when it is not
        prev[k] = a if _well_formed(a) else lex_sorted_rows(a)
    out = dict(deleted={}, inserted={}, kept={}, deleted_without_qp={}, deleted_by_qp={},
               kept_tests={}, insert_tests={})
    out["deleted_by_face"] = out["deleted_without_qp"]          # the old name (same object)
    for k in range(max_dim + 1):
        pk, S, ck = prev[k], arrays[k][0], cand[k]
        in_new = isin_rows(pk, S)
        in_cand = isin_rows(pk, ck) if ck is not None else in_new
        out["deleted"][k] = pk[~in_new]
        out["kept"][k] = pk[in_new]
        out["inserted"][k] = S[~isin_rows(S, pk)]
        out["deleted_without_qp"][k] = int((~in_cand).sum())
        out["deleted_by_qp"][k] = int((in_cand & ~in_new).sum())
        if ck is None:                                          # vertices never take a QP
            out["kept_tests"][k] = out["insert_tests"][k] = 0
        else:
            in_prev = isin_rows(ck, pk)
            out["kept_tests"][k] = int(in_prev.sum())
            out["insert_tests"][k] = int((~in_prev).sum())
    return out


__all__ += ["alpha_complex_delta", "lazy_cofaces", "isin_rows", "lex_sorted_rows", "ReferenceScaleError",
            "SCALE_EXP_LIMIT"]
