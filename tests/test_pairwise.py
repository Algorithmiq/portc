"""Test the pairwise contraction backends and how one is picked."""

import ctypes.util
import logging
import os
import sys
from types import ModuleType

import array_api_compat.numpy as xp
import numpy as np
import pytest

from portc._contract import schedule
from portc.utils import Tensordot, _pairwise, _tblis, gemm, resolve_backend

ZEN4 = """processor\t: 0
vendor_id\t: AuthenticAMD
cpu family\t: 25
model\t\t: 116
flags\t\t: fpu sse2 avx2 avx512f avx512bw

processor\t: 1
"""


@pytest.fixture
def fresh_tblis():
    """Forget the loaded TBLIS library and the backends, before and after the test."""
    _tblis.load.cache_clear()
    _pairwise._resolve.cache_clear()
    yield
    _tblis.load.cache_clear()
    _pairwise._resolve.cache_clear()


@pytest.mark.parametrize(
    ("eq", "shapes"),
    [
        ("ab,bc->ac", ((3, 4), (4, 5))),
        ("abc,bd->acd", ((2, 3, 4), (3, 5))),
        ("ijk,jl->lki", ((2, 3, 4), (3, 5))),
        # ``s`` is kept in both operands and the output: a stack of GEMMs.
        ("sab,sbc->sac", ((4, 2, 3), (4, 3, 5))),
        ("asb,cbs->cas", ((2, 4, 3), (5, 3, 4))),
        ("xab,ybx->ya", ((3, 2, 4), (5, 4, 3))),
    ],
)
def test_gemm_step_matches_einsum(eq, shapes):
    rng = np.random.default_rng(0)
    a, b = (rng.standard_normal(s) + 1j * rng.standard_normal(s) for s in shapes)
    step = schedule(eq, shapes, None).steps[0]
    assert step.gemm is not None

    # The schedule pops the later operand first.
    out = gemm(b, a, step.gemm)

    np.testing.assert_allclose(out, np.einsum(eq, a, b), rtol=1e-12)


def test_tblis_mult_matches_einsum_on_strided_operands(tblis_backend):
    rng = np.random.default_rng(1)
    a = rng.standard_normal((6, 5, 4)).transpose(2, 0, 1)[:, ::2]
    b = rng.standard_normal((4, 5, 7))

    out = tblis_backend.mult(a, b, "kij", "kjl", "lki")

    np.testing.assert_allclose(out, np.einsum("kij,kjl->lki", a, b), rtol=1e-12)
    assert out.flags.c_contiguous


def test_tblis_mult_rejects_mixed_dtypes(tblis_backend):
    with pytest.raises(TypeError, match="one dtype"):
        tblis_backend.mult(
            np.ones((2, 2)), np.ones((2, 2), np.complex128), "ab", "bc", "ac"
        )


def test_tblis_mult_of_an_empty_operand_is_zero(tblis_backend):
    out = tblis_backend.mult(np.ones((2, 0)), np.ones((0, 3)), "ab", "bc", "ac")

    np.testing.assert_array_equal(out, np.zeros((2, 3)))


def test_tblis_threads_are_shared_among_ranks_of_each_sweep(tblis_backend, monkeypatch):
    monkeypatch.delenv("TBLIS_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    library = tblis_backend.tblis
    before = library.get_num_threads()
    try:
        with tblis_backend.configure(2):
            assert library.get_num_threads() == max(1, library.default_threads // 2)
        with tblis_backend.configure(1):  # a later sweep on one device gets all
            assert library.get_num_threads() == library.default_threads
        monkeypatch.setenv("OMP_NUM_THREADS", "3")
        library.set_num_threads(before)
        with tblis_backend.configure(2):
            assert library.get_num_threads() == before
    finally:
        library.set_num_threads(before)


class FakeBlas:
    def __init__(self, num_threads):
        self.num_threads = num_threads

    def set_num_threads(self, n):
        self.num_threads = n


def test_blas_threads_are_lowered_to_tblis_for_the_sweep(tblis_backend, monkeypatch):
    monkeypatch.delenv("TBLIS_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    libs = [FakeBlas(10**4), FakeBlas(1)]
    controller = type("Controller", (), {"lib_controllers": libs})()
    monkeypatch.setattr(_pairwise, "_blas_controller", lambda: controller)
    library = tblis_backend.tblis
    before = library.get_num_threads()
    try:
        with tblis_backend.configure(2):
            assert libs[0].num_threads == library.get_num_threads()
            assert libs[1].num_threads == 1  # never raised
        assert [lib.num_threads for lib in libs] == [10**4, 1]

        monkeypatch.setenv("TBLIS_NUM_THREADS", "4")
        with tblis_backend.configure(2):
            assert libs[0].num_threads == 10**4  # the user chose the threads
    finally:
        library.set_num_threads(before)


def test_blas_threads_are_restored_when_the_sweep_fails(monkeypatch):
    lib = FakeBlas(64)
    controller = type("Controller", (), {"lib_controllers": [lib]})()
    monkeypatch.setattr(_pairwise, "_blas_controller", lambda: controller)

    def sweep():
        with _pairwise._blas_threads_at_most(8):
            assert lib.num_threads == 8
            raise RuntimeError

    with pytest.raises(RuntimeError):
        sweep()
    assert lib.num_threads == 64


def test_numpy_blas_is_lowered_for_real():
    threadpoolctl = pytest.importorskip("threadpoolctl")
    controller = _pairwise._blas_controller()
    if controller is None or not controller.lib_controllers:
        pytest.skip("threadpoolctl finds no BLAS library")
    before = [lib["num_threads"] for lib in threadpoolctl.threadpool_info()]

    with _pairwise._blas_threads_at_most(1):
        assert all(
            lib["num_threads"] == 1
            for lib in threadpoolctl.threadpool_info()
            if lib["user_api"] == "blas"
        )

    assert [lib["num_threads"] for lib in threadpoolctl.threadpool_info()] == before


@pytest.mark.parametrize(
    ("cpuinfo", "arch"),
    [
        (ZEN4, None),
        (ZEN4.replace("cpu family\t: 25", "cpu family\t: 26"), "skx"),
        (
            ZEN4.replace("cpu family\t: 25", "cpu family\t: 26").replace("avx512f", ""),
            None,
        ),
        (ZEN4.replace("AuthenticAMD", "GenuineIntel").replace(": 25", ": 6"), None),
        (ZEN4.replace("cpu family\t: 25", "cpu family\t: x"), None),
    ],
    ids=["zen4", "zen5", "amd-without-avx512", "intel", "garbled"],
)
def test_blis_arch_is_forced_on_amd_cpus_blis_does_not_know(tmp_path, cpuinfo, arch):
    path = tmp_path / "cpuinfo"
    path.write_text(cpuinfo)

    assert _tblis._blis_arch(str(path)) == arch


def test_blis_arch_without_cpuinfo(tmp_path):
    assert _tblis._blis_arch(str(tmp_path / "missing")) is None


def test_environ_is_scoped_and_never_overrides(monkeypatch):
    monkeypatch.delenv("PORTC_TEST_VAR", raising=False)
    with _tblis._environ("PORTC_TEST_VAR", "x"):
        assert os.environ["PORTC_TEST_VAR"] == "x"
    assert "PORTC_TEST_VAR" not in os.environ

    monkeypatch.setenv("PORTC_TEST_VAR", "mine")
    with _tblis._environ("PORTC_TEST_VAR", "x"):
        assert os.environ["PORTC_TEST_VAR"] == "mine"
    assert os.environ["PORTC_TEST_VAR"] == "mine"


@pytest.mark.usefixtures("fresh_backends")
def test_tensordot_is_logged_when_requested(caplog):
    caplog.set_level(logging.INFO, logger="portc")

    assert isinstance(resolve_backend("tensordot", xp), Tensordot)
    assert "Contraction backend: tensordot (requested)" in caplog.text


@pytest.mark.usefixtures("tblis_backend", "fresh_backends")
def test_auto_takes_tblis_on_the_cpu(caplog):
    caplog.set_level(logging.INFO, logger="portc")

    backend = resolve_backend("auto", xp)

    assert backend.name == "tblis"
    assert "Contraction backend: tblis (" in caplog.text
    assert resolve_backend("auto", xp) is backend


@pytest.mark.usefixtures("fresh_tblis")
def test_auto_falls_back_and_says_why(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("PORTC_TBLIS_LIB", str(tmp_path / "libtblis.so"))
    caplog.set_level(logging.INFO, logger="portc")

    backend = resolve_backend("auto", xp)

    assert isinstance(backend, Tensordot)
    assert "tensordot (tblis unavailable: No libtblis loads" in caplog.text


@pytest.mark.usefixtures("fresh_tblis")
def test_named_backend_that_does_not_load_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("PORTC_TBLIS_LIB", str(tmp_path / "libtblis.so"))

    with pytest.raises(ImportError, match="tblis backend is unavailable"):
        resolve_backend("tblis", xp)


class _LibNotFoundError(Exception):
    pass


def _fake_pathfinder(monkeypatch, loaded: list[str]) -> None:
    def load(name):
        loaded.append(name)
        raise _LibNotFoundError(name)

    pathfinder = ModuleType("cuda.pathfinder")
    pathfinder.__dict__.update(
        DynamicLibNotFoundError=_LibNotFoundError, load_nvidia_dynamic_lib=load
    )
    monkeypatch.setitem(sys.modules, "cuda.pathfinder", pathfinder)


def test_cutensor_mg_is_preloaded_before_cupy_binds_cutensor(monkeypatch):
    loaded: list[str] = []
    _fake_pathfinder(monkeypatch, loaded)

    _pairwise._preload_cutensor_mg()  # a library it cannot find is left to CuPy

    assert loaded == ["cutensorMg"]


def test_cutensor_mg_preload_needs_no_pathfinder(monkeypatch):
    monkeypatch.setitem(sys.modules, "cuda.pathfinder", None)

    _pairwise._preload_cutensor_mg()


@pytest.mark.usefixtures("fresh_tblis")
def test_no_library_found(monkeypatch):
    monkeypatch.delenv("PORTC_TBLIS_LIB", raising=False)
    monkeypatch.setattr(_tblis, "_candidates", list)

    with pytest.raises(OSError, match="No libtblis found"):
        _tblis.load()


@pytest.mark.usefixtures("fresh_tblis")
def test_a_library_that_is_not_tblis_gives_way_to_the_next(monkeypatch, tblis_backend):
    # libm loads but lacks TBLIS's symbols, as an older system TBLIS may.
    libm = ctypes.util.find_library("m")
    working = tblis_backend.tblis.path
    monkeypatch.setattr(_tblis, "_candidates", lambda: [libm, working])
    _tblis.load.cache_clear()

    assert _tblis.load().path == working


@pytest.mark.usefixtures("fresh_backends")
def test_wrong_device_or_name_raises():
    with pytest.raises(ValueError, match="does not run on the cpu"):
        resolve_backend("cutensor", xp)
    with pytest.raises(ValueError, match="does not run on the gpu"):
        _pairwise._resolve("tblis", "gpu")
    with pytest.raises(ValueError, match="Unknown backend"):
        resolve_backend("fastest", xp)


@pytest.mark.usefixtures("tblis_backend", "fresh_backends")
def test_thread_binding_draws_a_warning(monkeypatch, caplog):
    monkeypatch.setenv("OMP_PROC_BIND", "close")
    caplog.set_level(logging.WARNING, logger="portc")

    resolve_backend("tblis", xp)

    assert "OMP_PROC_BIND or OMP_PLACES is set" in caplog.text


@pytest.mark.usefixtures("tblis_backend", "fresh_backends")
@pytest.mark.parametrize("threads", [None, "4"])
def test_missing_threadpoolctl_draws_a_warning(monkeypatch, caplog, threads):
    monkeypatch.delenv("TBLIS_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    if threads:
        monkeypatch.setenv("OMP_NUM_THREADS", threads)
    monkeypatch.setattr(_pairwise, "_blas_controller", lambda: None)
    caplog.set_level(logging.WARNING, logger="portc")

    resolve_backend("tblis", xp)

    assert ("threadpoolctl is not installed" in caplog.text) == (threads is None)


def test_base_backend_has_no_direct_contraction():
    with pytest.raises(NotImplementedError):
        _pairwise.Backend().mult(np.ones(2), np.ones(2), "a", "a", "")
