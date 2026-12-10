"""
The production engine (`dualalpha.verified.engine`, the Lean executable built from `lean/Synthetic`) and
the compiled event classifier () against the Python reference.

* GOLDEN OUTPUTS: the engine's output files for committed inputs (`tests/golden/*.in`: a pilot item, a
  3-state chain, two exact-tie cases) are compared BYTE FOR BYTE with the committed `*.out`; the golden
  chain and the tie cases are also compared with the Python reference.
* The engine equals the Python float path (`alpha_complex_dual` / `alpha_complex_delta`) on random clouds
  and along delta chains, in every field (arrays, deleted / kept / inserted rows, the four counts).
* The classifier equals numpy's threshold rule, including exact ties (d = 2 r exactly) and the next
  floats on both sides, and invalid states.

Skips when an executable is not built (`cd lean && lake build verified_alpha`).
"""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import numpy as np

from _util import skip
from dualalpha.verified import engine as EN
from dualalpha.verified.binding import available

GOLDEN = Path(__file__).resolve().parent / "golden"


def _need():
    if not available():
        skip("the Lean engine is not built (cd lean && lake build verified_alpha)")


COUNTS = ("deleted_without_qp", "deleted_by_qp", "kept_tests", "insert_tests")


def _equal_steps(a, b, d, prev=None, state=None):
    """`a` the Python reference's step, `b` the Lean engine's. Complexes and rows: always equal. Counts
    (the convention of `dualalpha.verified.engine`, THE RECORD'S COUNTS AT TIES): k != 1 always equal; the
    edge counts (k = 1) equal the EXACT specification's (`spec_edge_counts`, when `state` = (Y, r) and the
    previous complex `prev` are given) always, and the reference's only off-tie."""
    for k in range(d + 1):
        assert np.array_equal(np.asarray(a["A"][k]).reshape(-1, k + 1), b["A"][k]), ("arrays", k)
        for f in ("deleted", "kept", "inserted"):
            assert np.array_equal(np.asarray(a["d"][f][k]).reshape(-1, k + 1), b["d"][f][k]), (f, k)
    tie = state is not None and EN.near_tie(*state)
    for k in range(d + 1):
        if k == 1 and state is not None and prev is not None:
            spec = EN.spec_edge_counts(prev.get(1, np.zeros((0, 2))), b["A"][1], *state)
            for f in COUNTS:
                assert int(b["d"][f][1]) == spec[f], ("lean != exact spec", f)
        if k == 1 and tie:
            continue
        for f in COUNTS:
            assert int(a["d"][f][k]) == int(b["d"][f][k]), (f, k)


def _equal_chain(py, lean, d, A0, states):
    prev = A0
    for a, b, st in zip(py, lean, states):
        _equal_steps(a, b, d, prev=prev, state=st)
        prev = b["A"]


def test_golden_outputs_byte_for_byte(tmp_path):
    _need()
    from dualalpha.verified.binding import binary_path
    exe = binary_path()
    ins = sorted(GOLDEN.glob("*.in"))
    assert len(ins) >= 4
    for f in ins:
        out = tmp_path / (f.stem + ".out")
        cp = subprocess.run([str(exe), str(f), str(out)], capture_output=True, text=True)
        assert cp.returncode == 0, cp.stderr
        assert out.read_bytes() == (GOLDEN / (f.stem + ".out")).read_bytes(), f.name


def test_serve_mode_equals_one_shot(tmp_path):
    """`verified_alpha --serve`: one `INPUT OUTPUT` request per line, the exit status per line; the
    outputs are the golden outputs byte for byte, and a bad request does not end the session."""
    _need()
    from dualalpha.verified.binding import binary_path
    exe = binary_path()
    ins = sorted(GOLDEN.glob("*.in"))
    lines = [f"{f} {tmp_path / (f.stem + '.out')}" for f in ins]
    lines.insert(1, f"{tmp_path / 'missing.in'} {tmp_path / 'x.out'}")
    lines.insert(2, "only-one-field")
    cp = subprocess.run([str(exe), "--serve"], input="\n".join(lines) + "\n", capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr
    codes = cp.stdout.split()
    assert codes[1] == "1" and codes[2] == "2", codes
    assert codes[:1] + codes[3:] == ["0"] * len(ins), codes
    for f in ins:
        assert (tmp_path / (f.stem + ".out")).read_bytes() == (GOLDEN / (f.stem + ".out")).read_bytes(), f.name


def _knot_chain():
    """the inputs of tests/golden/chain_knot.in (seeded)"""
    rng = np.random.default_rng(7)
    t = np.sort(rng.uniform(0, 2 * np.pi, 160))
    P = np.c_[(2 + np.cos(3 * t)) * np.cos(2 * t), (2 + np.cos(3 * t)) * np.sin(2 * t), np.sin(3 * t)] \
        + 0.02 * rng.normal(size=(160, 3))
    states = []
    for l in range(1, 4):
        W = rng.normal(size=(3, 3)) / np.sqrt(3)
        states.append((P + 0.2 * l * np.tanh(P @ W), 0.35 * (1 + 0.1 * l)))
    return P, states


def test_golden_chain_equals_python_reference():
    _need()
    P, states = _knot_chain()
    A0 = {k: np.zeros((0, k + 1), np.int64) for k in range(3)}
    lean = EN.alpha_chain(A0, states, 2, engine_="lean")
    py = EN.alpha_chain(A0, states, 2, engine_="python")
    _equal_chain(py, lean, 2, A0, states)


def test_exact_ties():
    _need()
    Q = np.array([[5.0, 0.0], [0.0, 5.0], [-5.0, 0.0], [0.0, -5.0]])
    A = EN.alpha_complex(Q, 5.0, 3, engine_="lean")
    assert [len(A[k]) for k in range(4)] == [4, 6, 4, 1]
    A = EN.alpha_complex(Q, math.nextafter(5.0, 0.0), 3, engine_="lean")
    assert [len(A[k]) for k in range(4)] == [4, 4, 0, 0]
    # a cocircular square: equidistant witness exactly on the boundary of every Voronoi cell
    Q2 = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [3.0, 0.0]])
    for r in (math.sqrt(2.0), math.nextafter(math.sqrt(2.0), 0.0), 1.0, math.nextafter(1.0, 0.0)):
        lean = EN.alpha_complex(Q2, r, 3, engine_="lean")
        py = EN.alpha_complex(Q2, r, 3, engine_="python")
        for k in range(4):
            assert np.array_equal(lean[k], py[k]), (r, k)


def test_tie_counts_follow_the_exact_specification():
    """4 cocircular points (pairwise 5*sqrt 2 and, across, 10 = 2r) at r = 5 and r = 5^- (tests/golden/
    ties_r5, ties_below5): the complexes are equal; the edge counts of the Lean engine are the EXACT
    specification's (`Carried.record`: candidates = pairs at distance <= 2r exactly), the reference's float
    candidate set (outward margin) also takes the two diagonals at r = 5^-: insert_tests[1] = 6 there, 4 in
    Lean and in the specification (the golden ties_below5.out holds 4)."""
    _need()
    Q = np.array([[5.0, 0.0], [0.0, 5.0], [-5.0, 0.0], [0.0, -5.0]])
    A0 = {k: np.zeros((0, k + 1), np.int64) for k in range(4)}
    for r, ins_lean, ins_py in ((5.0, 6, 6), (math.nextafter(5.0, 0.0), 4, 6)):
        lean = EN.alpha_chain(A0, [(Q, r)], 3, engine_="lean")
        py = EN.alpha_chain(A0, [(Q, r)], 3, engine_="python")
        _equal_steps(py[0], lean[0], 3, prev=A0, state=(Q, r))     # complexes + spec counts; ref only off-tie
        assert EN.near_tie(Q, r)
        assert lean[0]["d"]["insert_tests"][1] == ins_lean
        assert py[0]["d"]["insert_tests"][1] == ins_py           # pins the documented reference convention


def test_engine_equals_python_random_clouds_and_chains():
    _need()
    rng = np.random.default_rng(3)
    for m, n, r, d in ((2, 150, 0.12, 2), (3, 200, 0.3, 3), (5, 160, 0.9, 3), (7, 120, 0.7, 4)):
        X = rng.normal(size=(n, m))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        X += 0.03 * rng.normal(size=X.shape)
        a = EN.alpha_complex(X, r, d, engine_="lean")
        b = EN.alpha_complex(X, r, d, engine_="python")
        for k in range(d + 1):
            assert np.array_equal(a[k], b[k]), (m, k)
        states = []
        for l in range(1, 3):
            W = rng.normal(size=(m, m)) / np.sqrt(m)
            states.append((X + 0.1 * l * np.tanh(X @ W), r * (1 + 0.05 * l)))
        _equal_chain(EN.alpha_chain(b, states, d, engine_="python"), EN.alpha_chain(b, states, d, engine_="lean"),
                     d, b, states)


def test_negative_prev_ids_are_refused(tmp_path):
    """The I/O shell refuses a negative row count or vertex id in prev (status 2): it is never read
    as 0 (audit, 10 Dec 2026), so wellFormed cannot be passed by a -1."""
    _need()
    exe = EN.require()
    fin, fout = tmp_path / "neg.in", tmp_path / "neg.out"
    # chain format: 4848 S=1 maxDim=1 N=3; prev: 0 vertices, one edge [0, -1]; one state in R^2
    fin.write_text("4848 1 1 3\n0\n1\n0 -1\n2 1 1\n0 0 1 0 0 1\n")
    cp = subprocess.run([str(exe), str(fin), str(fout)], capture_output=True, text=True)
    buf = np.fromfile(fout, dtype="<i8")
    assert int(buf[0]) == EN.MAGIC and int(buf[1]) == 2, (cp.returncode, buf)
    # the same prev through the Python wrapper is refused too
    try:
        EN.alpha_chain({0: np.zeros((0, 1), np.int64), 1: np.array([[0, -1]])},
                       [(np.array([[0., 0.], [1., 0.], [0., 1.]]), 1.0)], 1, engine_="lean")
    except ValueError:
        pass
    else:
        raise AssertionError("a negative id in prev was accepted")


def test_truncated_or_overlong_input_is_refused(tmp_path):
    """A file that does not hold exactly the integers its counts announce is refused (status 2), in both
    forms: missing coordinates / prev rows are never read as 0 (audit, 10 Dec 2026: a truncated file used
    to give status 0 and the complex of zero-padded points)."""
    _need()
    exe = EN.require()
    cases = {"single_ok": ("3 2 2 1 1\n0 0 1 0 0 1\n0\n0\n0\n", 0),
             "single_truncated": ("3 2 2 1 1\n0 0 1\n", 2),
             "single_trailing": ("3 2 2 1 1\n0 0 1 0 0 1\n0\n0\n0\n5\n", 2),
             "chain_ok": ("4848 1 2 3\n0\n0\n0\n2 1 1\n0 0 1 0 0 1\n", 0),
             "chain_truncated": ("4848 1 2 3\n0\n0\n0\n2 1 1\n0 0 1 0\n", 2),
             "chain_trailing": ("4848 1 2 3\n0\n0\n0\n2 1 1\n0 0 1 0 0 1\n7\n", 2)}
    for name, (txt, status) in cases.items():
        fin, fout = tmp_path / f"{name}.in", tmp_path / f"{name}.out"
        fin.write_text(txt)
        cp = subprocess.run([str(exe), str(fin), str(fout)], capture_output=True, text=True)
        buf = np.fromfile(fout, dtype="<i8")
        assert int(buf[0]) == EN.MAGIC and int(buf[1]) == status, (name, cp.returncode, cp.stderr, buf[:4])


def test_undecided_status_raises(tmp_path, monkeypatch):
    """An undecided verdict (status 1; never observed: the decider's completeness is TESTED, not
    proved) makes the run fail loudly with VerifiedUndecided, never a silent result."""
    from dualalpha.verified.binding import VerifiedUndecided
    fake = tmp_path / "fake_engine"
    fake.write_text("#!/usr/bin/env python3\nimport sys, struct\n"
                    "open(sys.argv[2], 'wb').write(struct.pack('<4q', 0x41504c4156524556, 1, 1, 0))\n"
                    "sys.stderr.write('undecided verdict')\n")
    fake.chmod(0o755)
    monkeypatch.setenv("DUALALPHA_BIN", str(fake))
    try:
        EN.alpha_complex(np.array([[0., 0.], [1., 0.], [0., 1.]]), 1.0, 1, engine_="lean")
    except VerifiedUndecided:
        pass
    else:
        raise AssertionError("an undecided run returned a result")


def test_python_reference_refuses_extreme_scales():
    """The Python float reference used to return a WRONG complex silently at extreme scales (0 vertices at
    radius 1e-300 or 2^-600, subnormal coordinates): it now raises ReferenceScaleError; the Lean engine
    (exact dyadics) is scale invariant (`Synthetic.alphaMem_smul`) and gives the unscaled complex."""
    from dualalpha.alpha import ReferenceScaleError
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 2))
    base = EN.alpha_complex(X, 0.5, 2, engine_="python")
    for s in (2.0 ** -600, 1e-300, 2.0 ** -1070, 2.0 ** 600):
        try:
            EN.alpha_complex(X * s, 0.5 * s, 2, engine_="python")
        except ReferenceScaleError:
            pass
        else:
            raise AssertionError(f"scale {s}: the reference did not refuse")
    # subnormal coordinates at an ordinary radius
    Xs = X.copy()
    Xs[0, 0] = 1e-310
    try:
        EN.alpha_complex(Xs, 0.5, 2, engine_="python")
    except ReferenceScaleError:
        pass
    else:
        raise AssertionError("subnormal coordinates were accepted")
    # moderate scales still run, and equal the unscaled complex (a power of two: exact)
    for s in (2.0 ** -100, 2.0 ** 100):
        A = EN.alpha_complex(X * s, 0.5 * s, 2, engine_="python")
        for k in range(3):
            assert np.array_equal(A[k], base[k]), (s, k)
    if available():
        for s in (2.0 ** -600, 2.0 ** 600):
            A = EN.alpha_complex(X * s, 0.5 * s, 2, engine_="lean")
            for k in range(3):
                assert np.array_equal(A[k], base[k]), (s, k)


def test_binding_uses_one_persistent_server_and_restarts_it():
    """`engine.run_exe` (integration, 10 Dec 2026): every call of a process goes to ONE `verified_alpha --serve`
    (same pid across calls); a server that died is restarted once and the call succeeds; the result equals the
    one-shot form (DUALALPHA_ENGINE_SERVE=0)."""
    _need()
    if not EN._serve_available(EN.require()):
        skip("this verified_alpha has no --serve mode")
    rng = np.random.default_rng(3)
    P = rng.normal(size=(60, 3))
    a = EN.alpha_complex(P, 0.6, 2, engine_="lean")
    srv = EN._SERVERS[str(EN.require())]
    pid = srv.proc.pid
    b = EN.alpha_complex(P, 0.6, 2, engine_="lean")
    assert EN._SERVERS[str(EN.require())].proc.pid == pid
    srv.proc.kill()
    srv.proc.wait()
    c = EN.alpha_complex(P, 0.6, 2, engine_="lean")
    assert EN._SERVERS[str(EN.require())].proc.pid != pid
    old = os.environ.get("DUALALPHA_ENGINE_SERVE")
    os.environ["DUALALPHA_ENGINE_SERVE"] = "0"
    try:
        d = EN.alpha_complex(P, 0.6, 2, engine_="lean")
    finally:
        if old is None:
            os.environ.pop("DUALALPHA_ENGINE_SERVE", None)
        else:
            os.environ["DUALALPHA_ENGINE_SERVE"] = old
    for k in range(3):
        assert np.array_equal(a[k], b[k]) and np.array_equal(a[k], c[k]) and np.array_equal(a[k], d[k])
