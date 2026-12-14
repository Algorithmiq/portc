"""Test the batched site kernels on every contraction backend."""

import tracemalloc

import numpy as np
import pytest

from portc._contract import schedule
from portc._kernels import SiteKernels, contract, equations, peak_elements
from portc._tensor_train import pad
from portc.utils import Tensordot


def cores(rng, dtype, *, left=(3, 2), right=(4, 3), up=2, mid=3, down=2):
    """Two padded layers: (l, r, u, x) and (l, r, x, d)."""

    def draw(*shape):
        out = rng.normal(size=shape)
        if np.issubdtype(dtype, np.complexfloating):
            out = out + 1j * rng.normal(size=shape)
        return out.astype(dtype)

    return (
        draw(left[0], right[0], up, mid),
        draw(left[1], right[1], mid, down),
    )


def batched(fn, n, batch, axis):
    parts = [fn(lo, min(lo + batch, n)) for lo in range(0, n, batch)]
    return np.concatenate(parts, axis=axis)


@pytest.fixture(params=["tensordot", "tblis"])
def backend(request):
    if request.param == "tensordot":
        return Tensordot()
    # Every step on TBLIS, however small.
    tblis = request.getfixturevalue("tblis_backend")
    tblis.direct_min = 0
    return tblis


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("batch", [1, 3, 7])
def test_batched_kernels_match_unbatched(backend, dtype, batch):
    rng = np.random.default_rng(0)
    k = SiteKernels(2, backend)
    site = cores(rng, dtype)
    chi, eta = 7, 5
    env = rng.normal(size=(chi, 3, 2)).astype(dtype)
    omega = rng.normal(size=(chi, 2, 2)).astype(dtype)
    proj = rng.normal(size=(eta, 4, 3)).astype(dtype)
    out_core = rng.normal(size=(chi, eta, 2, 2)).astype(dtype)

    full_env = k.env(env, omega, site)
    full_sketch = k.sketch(env, site, proj)
    full_proj = k.project(out_core, site, proj)
    full_first = k.first(site, proj)

    np.testing.assert_allclose(
        full_env, np.einsum(k.eqs.ltr, env, omega, *site), rtol=1e-12
    )
    np.testing.assert_allclose(
        batched(lambda lo, hi: k.env(env[lo:hi], omega[lo:hi], site), chi, batch, 0),
        full_env,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        batched(lambda lo, hi: k.sketch(env[lo:hi], site, proj), chi, batch, 3),
        full_sketch,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        batched(lambda lo, hi: k.project(out_core[lo:hi], site, proj), chi, batch, 0),
        full_proj,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        batched(lambda lo, hi: k.first(site, proj[lo:hi]), eta, batch, 2),
        full_first,
        rtol=1e-12,
    )


def test_backends_agree_on_every_kernel(tblis_backend):
    tblis_backend.direct_min = 0
    rng = np.random.default_rng(1)
    site = cores(rng, np.complex128, left=(5, 4), right=(6, 3))
    env = rng.normal(size=(9, 5, 4)) + 0j
    omega = rng.normal(size=(9, 2, 2)) + 0j
    proj = rng.normal(size=(8, 6, 3)) + 0j
    eta = rng.normal(size=(9, 8, 2, 2)) + 0j
    gemm, direct = SiteKernels(2, Tensordot()), SiteKernels(2, tblis_backend)

    for name, args in {
        "env": (env, omega, site),
        "sketch": (env, site, proj),
        "project": (eta, site, proj),
        "first": (site, proj),
    }.items():
        np.testing.assert_allclose(
            getattr(direct, name)(*args), getattr(gemm, name)(*args), rtol=1e-12
        )


def test_prepare_casts_only_for_uniform_backends(tblis_backend):
    real = np.ones((2, 3, 2, 2))
    work = np.dtype(np.complex128)

    assert SiteKernels(1, Tensordot(), work).prepare([real])[0] is real
    (cast,) = SiteKernels(1, tblis_backend, work).prepare([real])
    assert cast.dtype == work
    np.testing.assert_array_equal(cast, real)
    assert SiteKernels(1, tblis_backend, work).prepare([cast])[0] is cast


def test_prepare_lays_out_transposed_cores_once():
    # An adjoint MPO given as views: every batch would copy the core uncounted.
    rng = np.random.default_rng(0)
    mpo = [rng.normal(size=s) for s in ((100, 4, 4), (100, 100, 4, 4), (100, 4, 4))]
    site = [pad([core.swapaxes(-2, -1) for core in mpo])[1]]
    kernels = SiteKernels(1)
    eq = kernels.eqs.rtl_m
    env, proj = rng.normal(size=(16, 100)), rng.normal(size=(50, 100))
    operands = (env, *kernels.prepare(site), proj)
    plan = schedule(eq, tuple(op.shape for op in operands), None)
    contract(plan, operands, Tensordot())

    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        out = contract(plan, operands, Tensordot())
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()

    assert operands[1].flags.c_contiguous
    np.testing.assert_allclose(out, np.einsum(eq, env, *site, proj))
    assert peak <= plan.peak * 8 + 8192


def test_equations_depth_one():
    eqs = equations(1)

    assert eqs.ltr == "ad,afg,defg->ae"
    assert eqs.first == "defg,be->dbfg"


def test_equations_reject_stacks_too_deep_to_label():
    assert equations(19).first
    with pytest.raises(ValueError, match="at most 19 layers"):
        equations(20)


def test_peak_elements_counts_copies_on_gemms_only():
    # (2x3)(3x4) then (2x4)(4x5); then an operand no reshape can make a matrix of.
    assert peak_elements("ab,bc,cd->ad", ((2, 3), (3, 4), (4, 5)), None) == 18
    assert peak_elements("abc,bd->acd", ((2, 3, 4), (3, 5)), None) == 40 + 24
    assert peak_elements("abc,bd->acd", ((2, 3, 4), (3, 5)), 0) == 40
