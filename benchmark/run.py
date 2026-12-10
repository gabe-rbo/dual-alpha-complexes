"""Honest benchmark: the authors' ORIGINAL Maple code (Carlsson & Carlsson, arXiv:2310.00536) vs this repo.

    ~/.tt-bench/venv/bin/python benchmark/run.py [--quick] [--suite sweep|paper|all] [--maple-reps 3]

Paths per case:  maple | python-cpu | python-mps | lean   (each in its own subprocess, one at a time,
with a timeout; peak RSS from /usr/bin/time -l).  All paths receive the SAME float64 cloud (written with
%.17g) and the SAME radius and max simplex dimension.  Simplex sets are compared exactly.
Timing: warm-up excluded, best of R repetitions, only the construction of the complex is timed
(Maple: the call getalpha(A, r, dim); ours: alpha_complex(...); the Lean path additionally includes the
subprocess + file I/O of the binding, which cannot be separated from the call).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WORK = HERE / "work"
RES = HERE / "results"
MAPLE = os.environ.get("MAPLE", "/Applications/Maple 2026/maple")
ORIG = os.environ.get("DA_DIR", str(Path.home() / "Repositórios/TabularTopology/related-work/DualAlpha"))
PATHS = ["maple", "python-cpu", "python-mps", "lean"]


# ----------------------------------------------------------------------------------------- clouds
def sphere(n, d, rng):
    v = rng.normal(size=(n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def torus(n, rng, R=2.0, r=0.7):
    u, v = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
    return np.c_[(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)]


def blobs(n, d, rng, k=3):
    c = rng.normal(scale=4.0, size=(k, d))
    return c[rng.integers(0, k, n)] + rng.normal(size=(n, d))


FAMILIES = {   # name -> (generator(n, rng), ambient dim)
    "circle S1 (R^2)": (lambda n, g: sphere(n, 2, g), 2),
    "sphere S2 (R^3)": (lambda n, g: sphere(n, 3, g), 3),
    "torus (R^3)": (lambda n, g: torus(n, g), 3),
    "S3 (R^4)": (lambda n, g: sphere(n, 4, g), 4),
    "blobs d=2": (lambda n, g: blobs(n, 2, g), 2),
    "blobs d=3": (lambda n, g: blobs(n, 3, g), 3),
    "blobs d=5": (lambda n, g: blobs(n, 5, g), 5),
    "blobs d=8": (lambda n, g: blobs(n, 8, g), 8),
    "blobs d=16": (lambda n, g: blobs(n, 16, g), 16),
}
MAXN = {"blobs d=8": 400, "blobs d=16": 200}   # larger N explode in simplex count on an 8 GB machine
NN_QUANTILE = 0.9    # r = NN_FACTOR * (NN_QUANTILE-quantile of nearest-neighbour distances)
NN_FACTOR = 1.0
MAXDIM_CAP = 3


def nn_dists(P):
    G = P @ P.T
    sq = np.diag(G)
    D2 = np.maximum(sq[:, None] + sq[None] - 2 * G, 0)
    np.fill_diagonal(D2, np.inf)
    return np.sqrt(D2.min(1))


def make_case(fam, n, seed):
    gen, m = FAMILIES[fam]
    P = gen(n, np.random.default_rng(seed))
    r = NN_FACTOR * float(np.quantile(nn_dists(P), NN_QUANTILE))
    P = P / r            # rescale so that r = 1 (their code requires 0.1 <= r <= 10); same cloud for all paths
    return P, 1.0, min(MAXDIM_CAP, m)


def paper_cases(ns, seed):
    """Their Sec. 4.2 setting scaled down: uniform in [-1,1]^10, r = 1.0 (as in the paper), up to 3-simplices."""
    out = []
    for n in ns:
        P = np.random.default_rng(seed + n).uniform(-1, 1, (n, 10))
        out.append(("paper 4.2: cube [-1,1]^10, r=1", n, P, 1.0, 3))
    return out


def margin(P, r):
    """smallest relative gap between a pairwise distance and 2r (tie detector for the edge test)."""
    G = P @ P.T
    sq = np.diag(G)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * G, 0))
    iu = np.triu_indices(len(P), 1)
    return float(np.min(np.abs(D[iu] - 2 * r)) / (2 * r))


# ----------------------------------------------------------------------------------------- workers
def worker(path, inp, r, dim, reps, budget, out):
    """Run one of OUR paths in this process; write {time, arrays} to `out` (.npz)."""
    sys.path.insert(0, str(REPO / "src"))
    P = np.loadtxt(inp, ndmin=2)
    from dualalpha.verified import engine as EN
    kw = dict(engine_="lean") if path == "lean" else dict(engine_="python", device="cpu" if path == "python-cpu" else "mps")
    EN.alpha_complex(P[:min(len(P), 60)], r, dim, **kw)         # warm-up (untimed)
    best, t_all, A = float("inf"), 0.0, None
    for _ in range(reps):
        t0 = time.perf_counter()
        A = EN.alpha_complex(P, r, dim, **kw)
        if path == "python-mps":
            import torch
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        best = min(best, dt)
        t_all += dt
        if t_all > budget:
            break
    np.savez(out, seconds=best, **{f"d{k}": np.asarray(A[k]) for k in range(dim + 1)})


def run_sub(cmd, timeout, env=None):
    """Run cmd under /usr/bin/time -l; returns (status, wall, peak_rss_bytes, stdout+stderr)."""
    full = ["/usr/bin/time", "-l"] + cmd
    t0 = time.time()
    p = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True, env=env)
    try:
        o, _ = p.communicate(timeout=timeout)
        st = "ok"
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        o, _ = p.communicate()
        st = "timeout"
    m = re.search(r"(\d+)\s+maximum resident set size", o or "")
    return st, time.time() - t0, int(m.group(1)) if m else None, o or ""


def load_maple(out):
    t = open(out).read().split("\n")
    sec = float(t[0].split()[1])
    A, k, i = {}, None, 1
    while i < len(t):
        if t[i].startswith("DIM"):
            _, k, n = t[i].split()
            k, n = int(k), int(n)
            rows = [list(map(int, t[i + 1 + j].split())) for j in range(n)]
            A[k] = np.array(rows, np.int64).reshape(n, k + 1) - 1          # Maple is 1-based
            i += n + 1
        else:
            i += 1
    return sec, {k: lexsort(np.sort(v, axis=1)) for k, v in A.items()}


def lexsort(a):
    if len(a) == 0:
        return a
    return a[np.lexsort(a.T[::-1])]


def compare(A, B, dim):
    """None if identical, else a description of the mismatch."""
    msg = []
    for k in range(dim + 1):
        a = {tuple(x) for x in lexsort(np.sort(np.asarray(A[k]).reshape(-1, k + 1), axis=1))}
        b = {tuple(x) for x in lexsort(np.sort(np.asarray(B[k]).reshape(-1, k + 1), axis=1))}
        if a != b:
            msg.append(f"dim {k}: |A\\B|={len(a - b)} |B\\A|={len(b - a)} e.g. {sorted(a ^ b)[:3]}")
    return "; ".join(msg) or None


# ----------------------------------------------------------------------------------------- main
def hardware():
    def sh(c):
        try:
            return subprocess.check_output(c, shell=True, text=True).strip()
        except Exception:
            return None
    import torch
    return dict(machine=platform.machine(), chip=sh("sysctl -n machdep.cpu.brand_string"),
                cores=os.cpu_count(), ram_gb=round(int(sh("sysctl -n hw.memsize")) / 2**30, 1),
                os=platform.platform(), python=platform.python_version(), torch=torch.__version__,
                torch_threads=torch.get_num_threads(), mps=bool(torch.backends.mps.is_available()),
                maple=sh(f'"{MAPLE}" -q -c \'printf("%s\\n", StringTools:-Trim(kernelopts(version)))\' -c \'quit\' 2>&1 | head -1'),
                commit=sh(f"git -C '{REPO}' rev-parse --short HEAD"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["sweep", "paper", "all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ns", default="50,100,200,400,800")
    ap.add_argument("--families", default=None, help="comma-separated subset (substring match)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--maple-reps", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--paths", default=",".join(PATHS))
    ap.add_argument("--out", default=str(RES / "results.jsonl"))
    ap.add_argument("--worker", default=None)
    ap.add_argument("--inp"); ap.add_argument("--r", type=float); ap.add_argument("--dim", type=int)
    ap.add_argument("--wreps", type=int, default=3); ap.add_argument("--budget", type=float, default=120)
    ap.add_argument("--wout")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker, a.inp, a.r, a.dim, a.wreps, a.budget, a.wout)

    WORK.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    paths = a.paths.split(",")
    ns = [int(x) for x in ("50,100" if a.quick else a.ns).split(",")]
    cases = []
    if a.suite in ("paper", "all"):
        cases += [(f, n, P, r, d) for f, n, P, r, d in paper_cases([100, 200, 400] if not a.quick else [100], 7)]
    if a.suite in ("sweep", "all"):
        for fam in FAMILIES:
            if a.families and not any(s in fam for s in a.families.split(",")):
                continue
            for n in [x for x in ns if x <= MAXN.get(fam, 10**9)]:
                P, r, d = make_case(fam, n, 1000 + n)
                cases.append((fam, n, P, r, d))
    hw = hardware()
    print("hardware:", hw, flush=True)
    dead = {}          # (family, path) -> True once a path timed out at smaller N (skip larger N)
    for ci, (fam, n, P, r, dim) in enumerate(cases):
        cid = re.sub(r"\W+", "_", f"{fam}_{n}")
        inp = WORK / f"{cid}.txt"
        np.savetxt(inp, P, fmt="%.17g")
        rec0 = dict(case=fam, N=n, m=P.shape[1], r=r, max_dim=dim, margin_2r=margin(P, r),
                    nn_rule=f"r = {NN_FACTOR} x q{NN_QUANTILE} NN distance (cloud rescaled so r = 1)"
                    if not fam.startswith("paper") else "r = 1.0 as in the paper")
        results, arrays = {}, {}
        for p in paths:
            if dead.get((fam, p)):
                results[p] = dict(status="skipped (timed out at smaller N)")
                continue
            if p == "maple":
                out = WORK / f"{cid}.maple.out"
                if out.exists(): out.unlink()
                env = dict(os.environ, DA_DIR=ORIG, DA_IN=str(inp), DA_OUT=str(out), DA_N=str(n),
                           DA_M=str(P.shape[1]), DA_R=repr(r), DA_DIM=str(dim),
                           DA_REPS=str(a.maple_reps))
                st, wall, rss, o = run_sub([MAPLE, "-q", str(HERE / "maple/driver.mpl")], a.timeout, env)
                if st == "ok" and out.exists():
                    sec, A = load_maple(out)
                    results[p] = dict(status="ok", seconds=sec, peak_rss_mb=rss and rss / 2**20, wall=wall)
                    arrays[p] = A
                else:
                    results[p] = dict(status="timeout" if st == "timeout" else "error", wall=wall, log=o[-400:])
            else:
                out = WORK / f"{cid}.{p}.npz"
                if out.exists(): out.unlink()
                cmd = [sys.executable, str(HERE / "run.py"), "--worker", p, "--inp", str(inp), "--r", repr(r),
                       "--dim", str(dim), "--wreps", str(a.reps), "--wout", str(out)]
                st, wall, rss, o = run_sub(cmd, a.timeout)
                if st == "ok" and out.exists():
                    z = np.load(out)
                    results[p] = dict(status="ok", seconds=float(z["seconds"]), peak_rss_mb=rss and rss / 2**20, wall=wall)
                    arrays[p] = {k: z[f"d{k}"] for k in range(dim + 1)}
                else:
                    results[p] = dict(status="timeout" if st == "timeout" else "error", wall=wall, log=o[-400:])
            if results[p]["status"] in ("timeout", "error"):
                dead[(fam, p)] = True
        ref = arrays.get("maple") or next(iter(arrays.values()), None)
        refname = "maple" if "maple" in arrays else (next(iter(arrays)) if arrays else None)
        sizes = [int(len(ref[k])) for k in range(dim + 1)] if ref else None
        match = {}
        for p, A in arrays.items():
            if p != refname:
                match[p] = compare(ref, A, dim) or "identical"
        rec = dict(rec0, sizes=sizes, reference=refname, results=results, match_vs_reference=match, hardware=hw,
                   timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        line = " ".join(f"{p}={results[p].get('seconds', results[p]['status'])}" for p in results)
        print(f"[{ci + 1}/{len(cases)}] {fam} N={n} sizes={sizes} {line} match={match}", flush=True)


if __name__ == "__main__":
    main()
