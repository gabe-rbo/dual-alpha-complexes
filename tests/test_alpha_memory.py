"""
GPU memory safety of the batched alpha builder (`alpha.py`, note "GPU memory"), checked on
the CPU with the CUDA failures mocked:

  * every form a CUDA allocation failure takes is recognised (torch.OutOfMemoryError, the
    allocator's NVML assert in a MIG container, cuBLAS / cuSOLVER workspace failures), and
    nothing else is (the simplex budget, a CPU allocation failure, other errors);
  * a build that fails for memory is rebuilt with half the chunk budget, down to the
    floor, then the error is raised; the result is the complex of a build that did not fail;
  * a non-memory error is never retried;
  * an OOM inside the eigensolver does not shrink the learned cuSOLVER slice; it splits THAT call's
    slice in halves (down to the minimum slice, never leaving a one-matrix slice) and the
    eigen-decomposition is the unsplit one's, bit for bit;
  * the live budget is cut to the headroom under the process's cap.
"""
import types

import numpy as np
import torch

from _util import raises
from dualalpha import alpha as AG

NVML = ("NVML_SUCCESS == r INTERNAL ASSERT FAILED at \"/pytorch/c10/cuda/CUDACachingAllocator.cpp\":1131, "
        "please report a bug to PyTorch.")


def test_oom_forms_are_recognised():
    oom_t = getattr(torch, "OutOfMemoryError", None)
    if oom_t is not None:
        assert AG.is_cuda_oom(oom_t("CUDA out of memory. Tried to allocate 2.00 GiB"))
    for msg in (NVML, "CUDA error: out of memory", "CUSOLVER_STATUS_ALLOC_FAILED when calling",
                "cuBLAS error: CUBLAS_STATUS_ALLOC_FAILED"):
        assert AG.is_cuda_oom(RuntimeError(msg)), msg
    for exc in (AG.AlphaBudgetExceeded("dimension 3: candidates exceed budget"),
                RuntimeError("DefaultCPUAllocator: can't allocate memory"),
                RuntimeError("CUSOLVER_STATUS_INVALID_VALUE"), ValueError("out of memory"),
                MemoryError()):
        assert not AG.is_cuda_oom(exc), exc


def _cloud():
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 2 * np.pi, 60)
    return np.c_[np.cos(t), np.sin(t), 0.01 * rng.standard_normal(60)]


def _patched(fail_times, error):
    """The real batched builder, failing the first `fail_times` calls with `error`;
    records the budget of every call."""
    real = AG._alpha_complex_dual_batched
    calls = []

    def fake(*a, **kw):
        calls.append(kw["mem_budget"])
        if len(calls) <= fail_times:
            junk = torch.zeros(1000)          # a tensor the failed build held  # noqa: F841
            raise error
        return real(*a, **kw)
    return fake, calls


def test_oom_retry_halves_the_budget_and_gives_the_same_complex():
    P = _cloud()
    ref = AG.alpha_complex_dual(P, 0.4, max_dim=2, return_detail=True, witnesses=False,
                                build_complex=False, mem_budget=1 << 28)
    fake, calls = _patched(2, RuntimeError(NVML))
    real, AG._alpha_complex_dual_batched = AG._alpha_complex_dual_batched, fake
    n0 = len(AG.OOM_EVENTS)
    try:
        res = AG.alpha_complex_dual(P, 0.4, max_dim=2, return_detail=True, witnesses=False,
                                    build_complex=False, mem_budget=1 << 28)
    finally:
        AG._alpha_complex_dual_batched = real
    assert calls == [1 << 28, 1 << 27, 1 << 26]
    assert len(AG.OOM_EVENTS) == n0 + 2
    for d in ref.arrays:
        assert np.array_equal(ref.arrays[d][0], res.arrays[d][0])
        assert np.allclose(ref.arrays[d][1], res.arrays[d][1], rtol=0, atol=0)


def test_oom_retry_stops_at_the_floor():
    fake, calls = _patched(100, RuntimeError("CUDA error: out of memory"))
    real, AG._alpha_complex_dual_batched = AG._alpha_complex_dual_batched, fake
    try:
        raises(RuntimeError, AG.alpha_complex_dual, _cloud(), 0.4, max_dim=2,
               mem_budget=AG._OOM_MIN_BUDGET * 8)
    finally:
        AG._alpha_complex_dual_batched = real
    assert calls == [AG._OOM_MIN_BUDGET * 8, AG._OOM_MIN_BUDGET * 4, AG._OOM_MIN_BUDGET * 2,
                     AG._OOM_MIN_BUDGET]


def test_other_errors_are_not_retried():
    for err in (AG.AlphaBudgetExceeded("over"), RuntimeError("CUSOLVER_STATUS_INVALID_VALUE")):
        fake, calls = _patched(100, err)
        real, AG._alpha_complex_dual_batched = AG._alpha_complex_dual_batched, fake
        try:
            raises(type(err), AG.alpha_complex_dual, _cloud(), 0.4, max_dim=2, mem_budget=1 << 28)
        finally:
            AG._alpha_complex_dual_batched = real
        assert calls == [1 << 28]


def test_eigh_oom_does_not_shrink_the_learned_slice():
    real = torch.linalg.eigh
    before = AG._EIGH_MAX_BATCH

    def boom(M):
        raise RuntimeError(NVML)
    torch.linalg.eigh = boom
    try:
        raises(RuntimeError, AG._eigh_chunked, torch.eye(3).repeat(10, 1, 1))
    finally:
        torch.linalg.eigh = real
    assert AG._EIGH_MAX_BATCH == before


def test_eigh_oom_splits_this_call_and_gives_the_same_result():
    real = torch.linalg.eigh
    before = AG._EIGH_MAX_BATCH
    rng = np.random.default_rng(4)
    for b, cap in ((3000, 700), (1025, 300), (2049, 1000), (600, 256)):
        X = torch.as_tensor(rng.normal(size=(b, 5, 5)))
        M = X @ X.transpose(1, 2)
        want_w, want_Q = real(M)
        sizes = []

        def limited(A, cap=cap):
            sizes.append(A.shape[0])
            if A.shape[0] > cap:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.89 GiB")
            return real(A)
        torch.linalg.eigh = limited
        try:
            w, Q = AG._eigh_chunked(M)
        finally:
            torch.linalg.eigh = real
        assert torch.equal(w, want_w) and torch.equal(Q, want_Q)
        ok = [s_ for s_ in sizes if s_ <= cap]
        assert sum(ok) == b and min(ok) >= 2, (b, sizes)
        assert AG._EIGH_MAX_BATCH == before
    # below the minimum slice the error goes to the build's budget ladder
    torch.linalg.eigh = lambda A: (_ for _ in ()).throw(RuntimeError("CUDA out of memory."))
    try:
        raises(RuntimeError, AG._eigh_chunked, torch.eye(3).repeat(AG._EIGH_MIN_BATCH, 1, 1))
    finally:
        torch.linalg.eigh = real


def test_live_budget_is_cut_to_the_headroom():
    dev = types.SimpleNamespace(type="cuda", index=0)
    real = torch.cuda.memory_allocated
    assert AG._live_budget(4 * 2**30, dev) == 4 * 2**30         # off by default
    import os
    os.environ["DUALALPHA_LIVE_BUDGET"] = "1"
    AG._PROCESS_CAP[0] = 10 * 2**30
    try:
        torch.cuda.memory_allocated = lambda idx=None: 4 * 2**30
        # headroom 6 GiB: 0.8 x 6 / 4 = 1.2 GiB, below the 4 GiB budget
        assert AG._live_budget(4 * 2**30, dev) == int(0.8 * 6 * 2**30) // 4
        assert AG._live_budget(1 * 2**29, dev) == 1 * 2**29            # budget already below
        torch.cuda.memory_allocated = lambda idx=None: 10 * 2**30     # no headroom: the floor
        assert AG._live_budget(4 * 2**30, dev) == AG._OOM_MIN_BUDGET // 4
    finally:
        torch.cuda.memory_allocated = real
        del AG._PROCESS_CAP[0]
        del os.environ["DUALALPHA_LIVE_BUDGET"]
    assert AG._live_budget(4 * 2**30, torch.device("cpu")) == 4 * 2**30


def test_mem_budget_default_follows_the_device_and_can_be_pinned(monkeypatch):
    """DUALALPHA_MEM_BUDGET_GIB pins the chunk budget (to repeat another device's chunking); the share divides it."""
    dev = torch.device("cuda")
    monkeypatch.setenv("DUALALPHA_MEM_BUDGET_GIB", "8.75")
    monkeypatch.setenv("DUALALPHA_GPU_SHARE", "1")
    assert AG._default_mem_budget(dev) == int(8.75 * 2 ** 30)
    monkeypatch.setenv("DUALALPHA_GPU_SHARE", "4")
    assert AG._default_mem_budget(dev) == int(8.75 * 2 ** 30) // 4
    monkeypatch.delenv("DUALALPHA_MEM_BUDGET_GIB")
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda d: type("P", (), {"total_memory": 140 * 2 ** 30})())
    assert AG._default_mem_budget(dev) == 16 * 2 ** 30 // 4        # min(16 GiB, 140 / 8 GiB), divided among 4
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda d: type("P", (), {"total_memory": 70 * 2 ** 30})())
    assert AG._default_mem_budget(dev) == int(70 * 2 ** 30 // 8) // 4
