"""dualalpha: the alpha complex by dual active set quadratic programming.

An independent reimplementation and extension of E. Carlsson and J. Carlsson, "Computing the alpha complex
using dual active set quadratic programming", arXiv:2310.00536. All credit for the method is theirs.

    from dualalpha import alpha_complex
    A = alpha_complex(points, radius, max_dim=3)       # {k: (n_k, k+1) int64 rows, lexicographic}

Modules
    alpha      the builder (`alpha_complex_dual`), the delta (`alpha_complex_delta`), `exact_decide`, GPU paths
    carried    the alpha complex carried through a sequence of point clouds (`delta_step`, `delta_chain`)
    verified   the Lean executable (the verified reference) and its Python binding
    simplicial the `SimplicialComplex` type (closure, boundary matrices) the builder can return
"""
from . import alpha, carried, simplicial
from .alpha import alpha_complex_delta, alpha_complex_dual, exact_decide
from .carried import delta_chain, delta_step, empty_complex
from .verified.engine import alpha_chain, alpha_complex

__version__ = "0.1.0"
__all__ = ["alpha", "alpha_chain", "alpha_complex", "alpha_complex_delta", "alpha_complex_dual", "carried",
           "delta_chain", "delta_step", "empty_complex", "exact_decide", "simplicial"]
