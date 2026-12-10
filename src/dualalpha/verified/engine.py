"""The production alpha-complex engine: the Lean executable (`lean/Synthetic`, built by
`lake build verified_alpha`), or the Python float reference (`dualalpha.alpha`).

    DUALALPHA_ENGINE=python  (default) the PRODUCTION path: the Python code (GPU: CUDA / MPS, or CPU), faster than the
                      Lean engine on the large dual complexes on a GPU; it needs no Lean binaries
    DUALALPHA_ENGINE=lean    the VERIFIED REFERENCE: the Lean engine (CPU), exact (every float64 is a dyadic rational,
                      every verdict an exact certificate check), proved (`Synthetic.build_exact`,
                      `Synthetic.deltaStep_spec`); it shows that the method and its implementation are correct,
                      and the tests compare the two paths (same complexes and rows, bit for bit)

`alpha_complex(points, r, max_dim)`          -> {k: (n_k, k+1) int64 rows, lexicographic}
`alpha_chain(A0, [(Y_1, r_1), ...], max_dim)` -> one step per state, the same dict as
                                                 `carried_alpha.delta_step`: A, d (the delta record), seconds_delta

Every call goes to ONE long-lived `verified_alpha --serve` process per Python process (`run_exe`; forked
workers start their own; a dead server is restarted once, then the call raises). The chain runs in ONE request: A_{l-1} stays in the engine's memory (no re-reading, no re-sorting: the
engine's levels are strictly lexicographic by construction, `Synthetic.build_sorted`), and every state's
record (deleted / kept / inserted rows, the four counts) is `Carried.record` of the specification
(`Synthetic.deltaStep_spec`). The previous complex coming from Python (A_0) is checked once in O(n)
(`wellFormed`, `Synthetic.wellFormed_sound`): sorted rows in lexicographic order, else the engine refuses it.

THE RECORD'S COUNTS AT TIES (convention; audit, 10 Dec 2026). The complexes and the deleted / kept / inserted
rows are the same in both engines (exact in Lean; the float reference agrees on every input tested, ties
included). The four COUNTS (deleted_without_qp, deleted_by_qp, kept_tests, insert_tests) are counts of the
CANDIDATE set, and the candidate set of edges is a convention of each implementation:
  * Lean (the DEFINITION; `Carried.record`, proved `Synthetic.deltaStep_spec`): the pairs at distance
    <= 2r EXACTLY (`Cfg.near`: r2d |c_u - c_v|^2 <= 4 r2n on the exact dyadics);
  * Python reference: the float Cech graph WITH AN OUTWARD ROUNDING MARGIN (`alpha._cech_graph`), so a pair
    just beyond 2r is a candidate there (and then rejected by its QP).
So the edge counts (k = 1) differ exactly when some pair's distance is within the float margin of 2r (e.g.
4 cocircular points at r = 5^-: Lean insert_tests[1] = 4, Python 6, same complex). Higher counts (k >= 2) are
the lazy cofaces of equal complexes: equal. The tests compare complexes and rows always, k >= 2 counts always,
edge counts with the reference only off-tie, and Lean's edge counts with the exact specification always
(`spec_edge_counts`). The golden outputs (`tests/golden/*.out`) are the Lean engine's, i.e. exact-spec counts.
"""
from __future__ import annotations

import atexit
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .binding import MAGIC, VerifiedUndecided, _lex_unique, _rows, binary_path, dyadic_config

ENGINES = ("lean", "python")
CHAIN_TAG = 4848


def engine(name: Optional[str] = None) -> str:
    """`name`, else DUALALPHA_ENGINE, else 'python' (the production path; 'lean' is the verified reference)."""
    e = (name or os.environ.get("DUALALPHA_ENGINE", "").strip() or "python").lower()
    if e not in ENGINES:
        raise ValueError(f"DUALALPHA_ENGINE must be one of {ENGINES}, not {e!r}")
    return e


def require() -> Path:
    exe = binary_path()
    if exe is None:
        raise FileNotFoundError("the Lean engine is not built: cd lean && lake build verified_alpha "
                                "(lean/Synthetic/README.md), or DUALALPHA_BIN=<path>; "
                                "DUALALPHA_ENGINE=python runs the Python reference instead")
    return exe


class _Server:
    """One long-lived `verified_alpha --serve` process (per Python process and executable): one request
    `INPUT OUTPUT` per line on its stdin, one status line back (0 ok, 3 refused/undecided — the output
    file says which —, 1 an I/O or parse error, 2 a bad request line). Saves the process start per call
    (~5-8 ms; findings lean_c_geometry §11). Its stderr goes to a private file; the part a request wrote
    is returned with its status."""

    def __init__(self, exe: Path):
        self.exe = exe
        self.err = tempfile.TemporaryFile(mode="w+b")
        self.proc = subprocess.Popen([str(exe), "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.err, text=True, bufsize=1)
        self.pid = os.getpid()

    def alive(self) -> bool:
        return self.pid == os.getpid() and self.proc.poll() is None

    def request(self, fin: Path, fout: Path) -> Tuple[int, str]:
        self.err.seek(0, os.SEEK_END)
        mark = self.err.tell()
        self.proc.stdin.write(f"{fin} {fout}\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line.strip():
            raise BrokenPipeError(f"verified_alpha --serve died (exit {self.proc.poll()})")
        self.err.seek(mark)
        return int(line.strip()), self.err.read().decode(errors="replace").strip()

    def close(self) -> None:
        if self.pid != os.getpid():                 # a forked child: the parent owns the process
            return
        try:
            if self.proc.poll() is None:
                self.proc.stdin.close()
                self.proc.wait(timeout=10)
        except Exception:                           # noqa: BLE001 - best effort at exit
            self.proc.kill()
        finally:
            self.err.close()


_SERVERS: Dict[str, _Server] = {}
_SERVE_OK: Dict[str, bool] = {}
_LOCK = threading.Lock()


def _serve_available(exe: Path) -> bool:
    """Does this executable have the persistent mode? (an empty session exits 0; a binary from before
    `a3fc337` prints its usage and exits 2). Probed once per executable and process."""
    key = str(exe)
    if key not in _SERVE_OK:
        try:
            cp = subprocess.run([key, "--serve"], input="", capture_output=True, text=True, timeout=60)
            _SERVE_OK[key] = cp.returncode == 0
        except (OSError, subprocess.SubprocessError):
            _SERVE_OK[key] = False
    return _SERVE_OK[key]


def _server(exe: Path) -> _Server:
    key = str(exe)
    srv = _SERVERS.get(key)
    if srv is None or not srv.alive():
        if srv is not None and srv.pid == os.getpid():
            srv.close()
        srv = _SERVERS[key] = _Server(exe)
    return srv


def _close_servers() -> None:
    for srv in list(_SERVERS.values()):
        srv.close()
    _SERVERS.clear()


def _after_fork_in_child() -> None:
    """A forked worker starts its own server: drop the parent's (closing only the child's copies of its pipes,
    so the parent's server still sees end of input when the parent closes it) and take a fresh lock."""
    global _LOCK
    _LOCK = threading.Lock()
    for srv in list(_SERVERS.values()):
        for f in (srv.proc.stdin, srv.proc.stdout, srv.err):
            try:
                f.close()
            except Exception:                       # noqa: BLE001
                pass
    _SERVERS.clear()


atexit.register(_close_servers)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def run_exe(exe: Path, fin: Path, fout: Path) -> Tuple[int, str]:
    """Run one request `fin -> fout` of the engine: through the persistent `--serve` process (restarted
    once if it died; a second failure raises RuntimeError), or, only for an executable without that mode
    (or a path with whitespace, which the line protocol cannot carry), the one-shot form. Returns
    (status, stderr text). DUALALPHA_ENGINE_SERVE=0 forces the one-shot form (debugging). `fout` is deleted first."""
    # on status 1 (an I/O or parse error) the executable leaves OUTPUT unwritten: never let a stale file from an
    # earlier request at the same path be read as this request's answer
    Path(fout).unlink(missing_ok=True)
    one_shot = (os.environ.get("DUALALPHA_ENGINE_SERVE", "1") == "0" or any(c.isspace() for c in f"{fin}{fout}")
                or not _serve_available(exe))
    if one_shot:
        cp = subprocess.run([str(exe), str(fin), str(fout)], capture_output=True, text=True)
        return cp.returncode, cp.stderr.strip()
    with _LOCK:
        last = None
        for _ in range(2):
            srv = _server(exe)
            try:
                return srv.request(fin, fout)
            except (BrokenPipeError, OSError, ValueError) as e:
                last = e
                code = srv.proc.poll()
                if code is None:
                    srv.proc.kill()
                    srv.proc.wait()
                _SERVERS.pop(str(exe), None)
                srv.close()
        raise RuntimeError(f"verified_alpha --serve failed twice (restarted once): {last}")


def _write_rows(f, A: Dict[int, np.ndarray], max_dim: int, N: Optional[int] = None) -> None:
    for k in range(max_dim + 1):
        a = _lex_unique(_rows(A.get(k), k))
        # the executable reads ids with Int.toNat (a negative id would silently become 0 and pass `wellFormed`)
        if len(a) and (a.min() < 0 or (N is not None and a.max() >= N)):
            raise ValueError(f"the previous complex has a vertex id outside [0, {N}) in dimension {k}")
        f.write(f"{len(a)}\n")
        if len(a):
            np.savetxt(f, a, fmt="%d")


def _state_lines(points, radius) -> Tuple[int, int, str]:
    ints, r2n, r2d, _ = dyadic_config(points, radius)
    N, m = ints.shape
    return N, m, f"{m} {r2n} {r2d}\n" + " ".join(str(v) for v in ints.ravel().tolist()) + "\n"


def _parse_steps(buf: np.ndarray, pos: int, n_states: int, max_dim: int) -> List[dict]:
    steps = []

    def take_rows(k):
        nonlocal pos
        n = int(buf[pos]); pos += 1
        a = buf[pos:pos + n * (k + 1)].reshape(n, k + 1).copy(); pos += n * (k + 1)
        return a

    for _ in range(n_states):
        d = dict(arrays={}, deleted={}, kept={}, inserted={}, deleted_without_qp={}, deleted_by_qp={},
                 kept_tests={}, insert_tests={}, n_candidates={})
        for k in range(max_dim + 1):
            d["n_candidates"][k] = int(buf[pos]); pos += 1
            d["arrays"][k] = take_rows(k)
            d["deleted"][k] = take_rows(k)
            d["kept"][k] = take_rows(k)
            d["inserted"][k] = take_rows(k)
            for key in ("deleted_without_qp", "deleted_by_qp", "kept_tests", "insert_tests"):
                d[key][k] = int(buf[pos]); pos += 1
        # vertices never take a QP: the convention of `alpha_complex_delta` (the Lean record counts the
        # specification's N vertex candidates; kept here as vertex_candidates_in_prev)
        d["vertex_candidates_in_prev"] = d["kept_tests"][0]
        d["kept_tests"][0] = d["insert_tests"][0] = 0
        d["deleted_by_face"] = d["deleted_without_qp"]
        steps.append(d)
    return steps


def alpha_chain_lean(A0: Dict[int, np.ndarray], states: Sequence[Tuple[np.ndarray, float]],
                     max_dim: int) -> List[dict]:
    """The carried chain A_0 -> A_1 -> ... in one Lean process. Every state has the same N rows."""
    exe = require()
    if not len(states):
        return []
    N = int(np.asarray(states[0][0]).shape[0])
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="tt_engine_") as td:
        fin, fout = Path(td) / "in.txt", Path(td) / "out.bin"
        with open(fin, "w") as f:
            f.write(f"{CHAIN_TAG} {len(states)} {int(max_dim)} {N}\n")
            _write_rows(f, A0, max_dim, N)
            for Y, r in states:
                Y = np.asarray(Y, dtype=np.float64)
                if Y.shape[0] != N:
                    raise ValueError("every state of a chain has the same rows")
                f.write(_state_lines(Y, r)[2])
        t1 = time.perf_counter()
        code, err = run_exe(exe, fin, fout)
        t2 = time.perf_counter()
        buf = np.fromfile(fout, dtype="<i8") if fout.exists() else np.zeros(0, np.int64)
    if len(buf) < 4 or int(buf[0]) != MAGIC:
        raise RuntimeError(f"the Lean engine failed (exit {code}): {err}")
    status = int(buf[1])
    if status == 1:
        raise VerifiedUndecided(f"state {int(buf[3])}: {err}")
    if status != 0:
        raise ValueError(f"the Lean engine refused the input at state {int(buf[3])}: {err}")
    if int(buf[3]) != len(states):
        raise RuntimeError(f"the Lean engine returned {int(buf[3])} states for {len(states)}")
    steps = _parse_steps(buf, 4, int(buf[3]), max_dim)
    per = (t2 - t1) / max(1, len(steps))
    return [dict(A={k: d["arrays"][k] for k in range(max_dim + 1)}, d=d, seconds_delta=per,
                 seconds_engine_total=t2 - t0) for d in steps]


def alpha_chain(A0: Dict[int, np.ndarray], states: Sequence[Tuple[np.ndarray, float]], max_dim: int,
                engine_: Optional[str] = None, device=None, neighbours: str = "alpha") -> List[dict]:
    """The carried chain with the chosen engine (DUALALPHA_ENGINE). Same output either way."""
    if engine(engine_) == "lean":
        return alpha_chain_lean(A0, states, max_dim)
    from .. import carried as CA
    # sequential, or DUALALPHA_WORKERS builds at once in worker processes (`chainPar_eq`, `CA.delta_chain`)
    return CA.delta_chain(A0, states, max_dim, device=device, neighbours=neighbours)


def alpha_complex(points: np.ndarray, radius: float, max_dim: int, engine_: Optional[str] = None,
                  device=None) -> Dict[int, np.ndarray]:
    """Alpha(points, radius) up to max_dim: {k: (n_k, k+1) int64, lexicographic}."""
    if engine(engine_) == "lean":
        empty = {k: np.zeros((0, k + 1), np.int64) for k in range(max_dim + 1)}
        return alpha_chain_lean(empty, [(points, radius)], max_dim)[0]["A"]
    from .. import alpha as AL
    from .. import carried as CA
    # membership only (weights=False: the top-down pass, `Synthetic.topDown_sound`), and no
    # SimplicialComplex: only the rows are returned, and their closure under faces and lexicographic order
    # hold by construction (lazy candidates; Lean `build_exact`, `build_sorted`), so the object's
    # re-checks (`from_sorted_arrays`) would be redundant work
    return CA._arrays_of(AL.alpha_complex_dual(np.asarray(points, np.float64), float(radius), max_dim=max_dim,
                                               device=device, return_detail=True, witnesses=False,
                                               max_simplices=None, weights=False,
                                               build_complex=False).arrays, max_dim)


def spec_edge_counts(prev_edges: np.ndarray, new_edges: np.ndarray, points: np.ndarray, radius: float) -> dict:
    """The edge (k = 1) counts of `Carried.record` for one step, from the exact specification: the candidate
    edges are the pairs u < v with |p_u - p_v| <= 2 r EXACTLY (float64 inputs as dyadics, `dyadic_config`; the
    predicate `Cfg.near` of the engine). Returns dict(kept_tests, insert_tests, deleted_without_qp,
    deleted_by_qp). O(N^2) exact integer arithmetic: for tests."""
    ints, r2n, r2d, _ = dyadic_config(np.asarray(points, np.float64), radius)
    N, m = ints.shape
    rows = [list(map(int, ints[i])) for i in range(N)]
    cand = set()
    for u in range(N):
        cu = rows[u]
        for v in range(u + 1, N):
            cv = rows[v]
            if r2d * sum((a - b) * (a - b) for a, b in zip(cu, cv)) <= 4 * r2n:
                cand.add((u, v))
    prev = {tuple(sorted(map(int, e))) for e in np.asarray(prev_edges).reshape(-1, 2)}
    new = {tuple(sorted(map(int, e))) for e in np.asarray(new_edges).reshape(-1, 2)}
    return dict(kept_tests=len(cand & prev), insert_tests=len(cand - prev), deleted_without_qp=len(prev - cand),
                deleted_by_qp=len((prev & cand) - new))


def near_tie(points: np.ndarray, radius: float, rel: float = 1e-6) -> bool:
    """Some pair's squared distance is within `rel` (relative) of (2r)^2: there the edge counts of the float
    reference may differ from the exact specification's (see THE RECORD'S COUNTS AT TIES)."""
    P = np.asarray(points, np.float64)
    if len(P) < 2:
        return False
    d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)[np.triu_indices(len(P), 1)]
    four_r2 = 4.0 * float(radius) ** 2
    return bool((np.abs(d2 - four_r2) <= rel * four_r2).any())
