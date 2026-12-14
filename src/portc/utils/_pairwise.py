"""The pairwise contractions of the sweep kernels: TBLIS, cuTENSOR or GEMMs.

A kernel runs as the steps of a `portc._contract.Schedule`. A direct step goes to
a backend that reads its operands through their strides and writes its output in
any order, so it never copies an operand: TBLIS on the CPU, cuTENSOR on the GPU. A
GEMM step permutes each operand into a matrix, a copy unless that is a view, and
multiplies them with ``matmul``; it runs on any array API namespace, so a plain
install keeps working when neither library is there.

`resolve_backend` picks the backend once per process and device kind, and logs
which one and why: a silent fallback would hide the copies' time and memory.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager, nullcontext
from functools import cache
from typing import TYPE_CHECKING, Literal, get_args

from array_api_compat import array_namespace

from ._backend import is_host

if TYPE_CHECKING:
    from collections.abc import Generator
    from contextlib import AbstractContextManager
    from types import ModuleType

    from threadpoolctl import ThreadpoolController

    from portc._contract import Gemm

    from ._backend import Array
    from ._tblis import Tblis

logger = logging.getLogger(__name__)

BackendName = Literal["auto", "tblis", "cutensor", "tensordot"]
BACKENDS: tuple[str, ...] = get_args(BackendName)

# Steps whose operands all have fewer elements run as GEMMs on the TBLIS backend:
# starting TBLIS's threads costs more than the copies there.
TBLIS_MIN_ELEMENTS = 2**20


class Backend:
    """How the kernels contract pairs of operands.

    Attributes:
        name: The backend's name, one of `BACKENDS` but ``"auto"``.
        direct_min: Steps whose larger operand has at least this many elements run
            on `mult`; the others, and all of them if ``None``, as GEMMs.
        uniform_dtype: Whether `mult` needs both operands in one dtype, so that the
            sweep casts the cores and the sketches to the working dtype.
    """

    name: str = "tensordot"
    direct_min: int | None = None
    uniform_dtype: bool = False

    def mult(self, a: Array, b: Array, la: str, lb: str, lc: str) -> Array:
        """Contract ``a[la]`` with ``b[lb]`` into a new array ``c[lc]``."""
        raise NotImplementedError

    def configure(self, ranks: int) -> AbstractContextManager[object]:
        """Prepare for a sweep whose ``ranks`` devices contract concurrently.

        Returns:
            A context manager to hold for the sweep.
        """
        del ranks
        return nullcontext()


class Tensordot(Backend):
    """Every step as a GEMM, on any array API namespace."""


class TblisBackend(Backend):
    """TBLIS on the host, through `portc.utils._tblis`.

    Args:
        tblis: The loaded library.
    """

    name = "tblis"
    direct_min = TBLIS_MIN_ELEMENTS
    uniform_dtype = True

    def __init__(self, tblis: Tblis) -> None:
        self.tblis = tblis

    def mult(self, a: Array, b: Array, la: str, lb: str, lc: str) -> Array:
        """Contract with ``tblis_tensor_mult``; the GIL is released meanwhile."""
        return self.tblis.mult(a, b, la, lb, lc)

    @contextmanager
    def configure(self, ranks: int) -> Generator[None]:
        """Share TBLIS's threads among the ranks, unless the environment sets them.

        TBLIS runs every call on its own team of threads. With several simulated
        devices the calls are concurrent, so each team gets a share of the cores
        TBLIS would use for one call; a sweep on one device gets them all. The
        setting is global, so every sweep sets it again.

        The BLAS libraries the small steps, the QR and the SVD run on get at most
        as many threads while the context is held. OpenBLAS starts one per logical
        CPU, twice the cores with SMT, and its idle threads spin on the cores
        TBLIS's team needs: sweeps took 3 times as long as with GEMMs alone.
        """
        if _threads_from_environment():
            yield
            return
        threads = max(1, self.tblis.default_threads // ranks)
        self.tblis.set_num_threads(threads)
        logger.debug("TBLIS: %d threads for each of %d ranks", threads, ranks)
        with _blas_threads_at_most(threads):
            yield


class CutensorBackend(Backend):
    """cuTENSOR on the GPU, through ``cupyx.cutensor``.

    CuPy caches the descriptors and plans of every shape, per device and thread,
    and takes the workspace from its pool on the current stream.

    Args:
        cutensor: The ``cupyx.cutensor`` module.
    """

    name = "cutensor"
    direct_min = 0
    uniform_dtype = True

    def __init__(self, cutensor: ModuleType) -> None:
        self._cutensor = cutensor

    def mult(self, a: Array, b: Array, la: str, lb: str, lc: str) -> Array:
        """Contract with ``cutensorContract`` on the current stream."""
        if a.dtype != b.dtype:
            msg = f"cuTENSOR contracts operands of one dtype, got {a.dtype}, {b.dtype}."
            raise TypeError(msg)
        xp = array_namespace(a, b)
        sizes = dict(zip(la, a.shape)) | dict(zip(lb, b.shape))
        c = xp.empty(tuple(sizes[x] for x in lc), dtype=a.dtype)
        self._cutensor.contraction(1, a, tuple(la), b, tuple(lb), 0, c, tuple(lc))
        return c


def gemm(a: Array, b: Array, step: Gemm) -> Array:
    """Run a GEMM step: ``permute(matmul(A, B))``.

    The operands are laid out as the schedule decided, so they are copied exactly
    where it counted a copy: a matrix is any reshape of a permuted operand, a view
    where NumPy and CuPy can make one, while a stack of matrices is flattened first,
    which copies it unless it is C-contiguous already.

    Args:
        a: The first operand.
        b: The second operand.
        step: The layout of the step.

    Returns:
        The product, a permuted view in the labels of the step.
    """
    xp = array_namespace(a, b)
    out = xp.matmul(
        _as_matrix(xp, a, step.perm_a, step.shape_a),
        _as_matrix(xp, b, step.perm_b, step.shape_b),
    )
    out = xp.reshape(out, step.shape)
    return out if step.perm is None else xp.permute_dims(out, step.perm)


def _as_matrix(
    xp: ModuleType, x: Array, perm: tuple[int, ...], shape: tuple[int, ...]
) -> Array:
    if perm != tuple(range(len(perm))):
        x = xp.permute_dims(x, perm)
    if len(shape) == 3:
        x = xp.reshape(x, (-1,))
    return xp.reshape(x, shape)


def _threads_from_environment() -> bool:
    return any(os.environ.get(v) for v in ("TBLIS_NUM_THREADS", "OMP_NUM_THREADS"))


@contextmanager
def _blas_threads_at_most(n: int) -> Generator[None]:
    """Lower every loaded BLAS library's thread count to ``n`` until the exit.

    Counts already at most ``n``, for example set by ``OPENBLAS_NUM_THREADS``, are
    left alone. Without ``threadpoolctl`` nothing changes; `_resolve` warns then.
    """
    controller = _blas_controller()
    lowered = [
        (lib, lib.num_threads)
        for lib in (controller.lib_controllers if controller is not None else ())
        if lib.num_threads > n
    ]
    for lib, _ in lowered:
        lib.set_num_threads(n)
    try:
        yield
    finally:
        for lib, before in lowered:
            lib.set_num_threads(before)


@cache
def _blas_controller() -> ThreadpoolController | None:
    # Cached: finding the libraries walks every loaded one, too slow for each sweep
    # of a small call. NumPy's BLAS is loaded with NumPy, before the first sweep.
    try:
        from threadpoolctl import ThreadpoolController  # noqa: PLC0415  (optional)
    except ImportError:
        return None
    return ThreadpoolController().select(user_api="blas")


def resolve_backend(name: str, xp: ModuleType) -> Backend:
    """Return the backend for ``name`` on the device of ``xp``.

    ``"auto"`` takes TBLIS on the CPU and cuTENSOR on the GPU when they load, and
    GEMMs otherwise. The choice and its reason are logged once per process.

    Args:
        name: One of `BACKENDS`.
        xp: The array namespace of the device.

    Returns:
        The backend.

    Raises:
        ValueError: If ``name`` is unknown or does not run on the device.
        ImportError: If the backend named cannot be loaded.
    """
    return _resolve(name, "cpu" if is_host(xp) else "gpu")


@cache
def _resolve(name: str, device: str) -> Backend:
    native = "tblis" if device == "cpu" else "cutensor"
    if name not in BACKENDS:
        msg = f"Unknown backend {name!r}; expected one of {', '.join(BACKENDS)}."
        raise ValueError(msg)
    if name == "tensordot":
        logger.info("Contraction backend: tensordot (requested)")
        return Tensordot()
    if name not in {"auto", native}:
        msg = f"The {name} backend does not run on the {device}; use {native!r}."
        raise ValueError(msg)
    try:
        backend = _load_tblis() if native == "tblis" else _load_cutensor()
    except (ImportError, OSError, RuntimeError) as err:
        if name != "auto":
            msg = f"The {name} backend is unavailable: {err}"
            raise ImportError(msg) from err
        logger.info(
            "Contraction backend: tensordot (%s unavailable: %s). Its transposed "
            "copies take memory and time at large bonds.",
            native,
            err,
        )
        return Tensordot()
    logger.info("Contraction backend: %s (%s)", native, _where(backend))
    if native == "tblis" and (
        os.environ.get("OMP_PROC_BIND") or os.environ.get("OMP_PLACES")
    ):
        logger.warning(
            "OMP_PROC_BIND or OMP_PLACES is set: TBLIS's thread teams can stall "
            "when bound to cores. Unset them for the TBLIS backend."
        )
    if (
        native == "tblis"
        and not _threads_from_environment()
        and _blas_controller() is None
    ):
        logger.warning(
            "threadpoolctl is not installed, so portc cannot limit NumPy's BLAS "
            "threads while TBLIS runs: OpenBLAS's threads, one per logical CPU, can "
            "make TBLIS several times slower. Install portc[tblis], or set "
            "OPENBLAS_NUM_THREADS to the number of cores."
        )
    return backend


def _load_tblis() -> Backend:
    from . import _tblis  # noqa: PLC0415  (lazy: loading runs a self-test)

    return TblisBackend(_tblis.load())


def _load_cutensor() -> Backend:
    _preload_cutensor_mg()
    from cupyx import cutensor  # noqa: PLC0415  (optional dependency)

    if not cutensor.check_availability("contraction"):
        msg = "cuTENSOR does not support this device's compute capability"
        raise RuntimeError(msg)
    return CutensorBackend(cutensor)


def _preload_cutensor_mg() -> None:
    # CuPy 14.2 has cuda-pathfinder load libcutensor from the cutensor-cuXX wheel,
    # but not libcutensorMg, which its cuTENSOR binding links against: importing
    # cupyx.cutensor then fails. Once loaded, the library is found by its soname.
    try:
        from cuda.pathfinder import (  # noqa: PLC0415  (comes with CuPy)
            DynamicLibNotFoundError,
            load_nvidia_dynamic_lib,
        )
    except ImportError:
        return
    try:
        load_nvidia_dynamic_lib("cutensorMg")
    except DynamicLibNotFoundError:
        logger.debug("libcutensorMg not found by cuda-pathfinder", exc_info=True)


def _where(backend: Backend) -> str:
    if isinstance(backend, TblisBackend):
        arch = backend.tblis.arch
        return backend.tblis.path + (f", BLIS_ARCH_TYPE={arch}" if arch else "")
    return "cupyx.cutensor"
