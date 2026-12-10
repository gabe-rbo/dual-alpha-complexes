"""The Lean engine (Lean 4 code, proved correct, compiled to C) and its Python bindings.

* `engine`  -- `alpha_complex`, `alpha_chain`; DUALALPHA_ENGINE=python (default) | lean (the verified reference).
* `binding` -- the single-state interface (`verified_alpha`, `verified_delta`) and the exact dyadic conversion.

Build: `cd lean && lake build verified_alpha` (see the README).
"""
from . import engine
from .binding import VerifiedUndecided, available, binary_path, dyadic_config, verified_alpha, verified_delta

__all__ = ["VerifiedUndecided", "available", "binary_path", "dyadic_config", "engine", "verified_alpha",
           "verified_delta"]
