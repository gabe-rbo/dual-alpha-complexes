"""Timing of the three paths on point clouds generated in code (no external data).

    python benchmarks/bench.py [--quick] [--out results.jsonl]

For every cloud: the alpha complex A_0 = Alpha(P, r) up to `max_dim` and a chain A_0 -> A_1 -> ... -> A_K of
K smooth non-isometric maps of the cloud with slowly changing radii, by

    python-cpu   dualalpha, torch on the CPU                       (always)
    python-gpu   dualalpha on CUDA (or MPS)                         (only if a device is available)
    lean         the verified Lean executable (`lake build verified_alpha`)   (only if built)

and checks that the simplices AND the delta records (deleted / kept / inserted rows) are identical across the
paths that ran. Edge (k = 1) *test counts* may differ at exact ties of |p - q| = 2r (a documented convention of
the two implementations); they are not compared here.

Nothing here compares with the original MAPLE implementation of Carlsson & Carlsson: that comparison has not
been done.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time

import numpy as np
import torch

from dualalpha import carried as CA
from dualalpha.verified import engine as EN
from dualalpha.verified.binding import available


# ------------------------------------------------------------------------------------------ the clouds
def sphere(n, d, rng):
    """n random points on the unit (d-1)-sphere in R^d."""
    v = rng.normal(size=(n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def torus(n, rng, R=2.0, r=0.7):
    """n random points on a torus of revolution in R^3."""
    u, v = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
    return np.c_[(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)]


def projective_plane(n, rng):
    """RP^2 by the Veronese embedding (x, y, z) -> (x^2, y^2, z^2, sqrt2 xy, sqrt2 xz, sqrt2 yz) in R^6."""
    s = sphere(n, 3, rng)
    x, y, z = s.T
    return np.c_[x * x, y * y, z * z, math.sqrt(2) * x * y, math.sqrt(2) * x * z, math.sqrt(2) * y * z]


def sphere_in_high_dim(n, rng, d=3, ambient=24):
    """A 2-sphere in R^24 (random isometric embedding)."""
    E = np.linalg.qr(rng.normal(size=(ambient, d)))[0]
    return sphere(n, d, rng) @ E.T


def mean_nn(P):
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    np.fill_diagonal(D, np.inf)
    return float(np.median(D.min(1)))


def cases(quick):
    rng = np.random.default_rng(0)
    n = 150 if quick else 400
    out = [("S^2 in R^3", sphere(n, 3, rng), 3), ("torus in R^3", torus(n, rng), 3),
           ("RP^2 (Veronese) in R^6", projective_plane(n, rng), 3),
           ("S^3 in R^4", sphere(n, 4, rng), 3), ("S^2 in R^24", sphere_in_high_dim(n, rng), 3)]
    return [(name, P, 1.8 * mean_nn(P), d) for name, P, d in out]


def chain_states(P, r, K, rng):
    m = P.shape[1]
    states = []
    for l in range(1, K + 1):
        W = rng.normal(size=(m, m)) / math.sqrt(m)
        Y = (P + 0.15 * l * np.tanh(P @ W)) @ np.linalg.qr(rng.normal(size=(m, m)))[0]
        states.append((Y, r * (1 + 0.1 * l)))
    return states


# ------------------------------------------------------------------------------------------ the paths
def run(path, P, r, d, states):
    """(seconds for A_0 + chain, A_0, steps)."""
    t0 = time.perf_counter()
    if path == "lean":
        A0 = EN.alpha_complex(P, r, d, engine_="lean")
        steps = EN.alpha_chain(A0, states, d, engine_="lean")
    else:
        dev = "cpu" if path == "python-cpu" else None
        A0 = EN.alpha_complex(P, r, d, engine_="python", device=dev)
        steps = CA.delta_chain(A0, states, d, device=dev)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - t0, A0, steps


def same(a, b, d):
    A0a, sa = a
    A0b, sb = b
    if not all(np.array_equal(A0a[k], A0b[k]) for k in range(d + 1)):
        return False
    for x, y in zip(sa, sb):
        for k in range(d + 1):
            if not np.array_equal(np.asarray(x["A"][k]), np.asarray(y["A"][k])):
                return False
            for f in ("deleted", "kept", "inserted"):
                if not np.array_equal(np.asarray(x["d"][f][k]).reshape(-1, k + 1),
                                      np.asarray(y["d"][f][k]).reshape(-1, k + 1)):
                    return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small clouds (smoke test)")
    ap.add_argument("--chain", type=int, default=3, help="states after A_0")
    ap.add_argument("--out", default=None, help="append one JSON line per (cloud, path)")
    a = ap.parse_args()
    paths = ["python-cpu"]
    if torch.cuda.is_available() or (torch.backends.mps.is_available() and torch.backends.mps.is_built()):
        paths.append("python-gpu")
    if available():
        paths.append("lean")
    hw = dict(machine=platform.machine(), system=platform.platform(), cpus=torch.get_num_threads(),
              torch=torch.__version__, cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    print("hardware:", hw, "| paths:", paths)
    print(f"{'cloud':26s} {'N':>5s} {'#simplices':>11s} " + " ".join(f"{p:>11s}" for p in paths) + "   identical")
    for name, P, r, d in cases(a.quick):
        states = chain_states(P, r, a.chain, np.random.default_rng(1))
        res = {p: run(p, P, r, d, states) for p in paths}
        ref = res[paths[0]]
        ok = all(same((ref[1], ref[2]), (res[p][1], res[p][2]), d) for p in paths[1:])
        n_s = sum(len(ref[1][k]) for k in range(d + 1))
        print(f"{name:26s} {len(P):5d} {n_s:11d} " + " ".join(f"{res[p][0]:10.2f}s" for p in paths) + f"   {ok}")
        if a.out:
            with open(a.out, "a") as f:
                for p in paths:
                    f.write(json.dumps(dict(cloud=name, N=len(P), r=r, max_dim=d, chain=a.chain, path=p,
                                            seconds=res[p][0], A0_simplices=n_s, identical=ok, **hw)) + "\n")
        assert ok, f"the paths disagree on {name}"


if __name__ == "__main__":
    main()
