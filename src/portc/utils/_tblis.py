"""TBLIS through `ctypes`: tensor contractions that never transpose an operand.

TBLIS contracts tensors of any strides by packing blocks of them straight into the
GEMM micro-kernels of BLIS, so no operand is copied into matrix form. This module
binds ``tblis_tensor_mult`` from its C API. `ctypes` releases the GIL around every
foreign call, so the rank threads of a sweep contract in parallel.

The library is the first of: the path in ``$PORTC_TBLIS_LIB``, a system
``libtblis``, and the one the ``pytblis`` wheel bundles (the ``tblis`` extra of
portc). The structs mirror the C API of TBLIS's default build (``len_type`` and
``stride_type`` are ``ptrdiff_t``, a label is a ``char``). A build that differs
gives wrong results rather than a crash, so `load` checks the library against
`numpy.einsum` before it is used.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import importlib.util
import logging
import os
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Generator

logger = logging.getLogger(__name__)

# TBLIS's type_t: the C enum is SINGLE, SCOMPLEX, DOUBLE, DCOMPLEX.
_TYPES = {
    np.dtype(np.float32): 0,
    np.dtype(np.complex64): 1,
    np.dtype(np.float64): 2,
    np.dtype(np.complex128): 3,
}
# The first AMD CPU family the BLIS inside TBLIS does not know: Zen 5.
_FIRST_UNKNOWN_AMD = 0x1A
_LABELS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_Len = ctypes.c_ssize_t


class _Scalar(ctypes.Structure):
    # A union of float, double, scomplex and dcomplex, then its type_t.
    _fields_: ClassVar = [("data", ctypes.c_double * 2), ("type", ctypes.c_int)]


class _Tensor(ctypes.Structure):
    _fields_: ClassVar = [
        ("type", ctypes.c_int),
        ("conj", ctypes.c_int),
        ("scalar", _Scalar),
        ("data", ctypes.c_void_p),
        ("ndim", ctypes.c_int),
        ("len", ctypes.POINTER(_Len)),
        ("stride", ctypes.POINTER(_Len)),
    ]


class Tblis:
    """A loaded and checked ``libtblis``.

    Args:
        path: The library to load.
        arch: The BLIS configuration in force when it picked its kernels.
    """

    def __init__(self, path: str, arch: str | None = None) -> None:
        self.path, self.arch = path, arch
        lib = ctypes.CDLL(path)
        lib.tblis_tensor_mult.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_Tensor),
            ctypes.c_char_p,
            ctypes.POINTER(_Tensor),
            ctypes.c_char_p,
            ctypes.POINTER(_Tensor),
            ctypes.c_char_p,
        ]
        lib.tblis_tensor_mult.restype = None
        lib.tblis_set_num_threads.argtypes = [ctypes.c_uint]
        lib.tblis_set_num_threads.restype = None
        lib.tblis_get_num_threads.argtypes = []
        lib.tblis_get_num_threads.restype = ctypes.c_uint
        self._lib = lib
        # TBLIS's own default, from TBLIS_NUM_THREADS, OMP_NUM_THREADS or the cores.
        self.default_threads = int(lib.tblis_get_num_threads())

    def mult(
        self, a: np.ndarray, b: np.ndarray, la: str, lb: str, lc: str
    ) -> np.ndarray:
        """Return ``c[lc] = sum a[la] * b[lb]`` over the labels not in ``lc``.

        Args:
            a: The first operand, any strides.
            b: The second operand, of the dtype of ``a``.
            la: The labels of ``a``.
            lb: The labels of ``b``.
            lc: The labels of the result, each in ``a`` or ``b``.

        Returns:
            The result, C-contiguous in the order of ``lc``.

        Raises:
            TypeError: If the dtypes differ or TBLIS does not support them.
        """
        if a.dtype != b.dtype or a.dtype not in _TYPES:
            msg = (
                "TBLIS contracts float32, float64, complex64 or complex128 operands "
                f"of one dtype, got {a.dtype} and {b.dtype}."
            )
            raise TypeError(msg)
        sizes = dict(zip(la, a.shape)) | dict(zip(lb, b.shape))
        c = np.empty(tuple(sizes[x] for x in lc), dtype=a.dtype)
        if a.size == 0 or b.size == 0:
            c[...] = 0
            return c
        code = {label: _LABELS[k] for k, label in enumerate(dict.fromkeys(la + lb))}

        def labels(s: str) -> bytes:
            return "".join(code[x] for x in s).encode()

        ta, keep_a = _tensor(a, 1.0)
        tb, keep_b = _tensor(b, 1.0)
        tc, keep_c = _tensor(c, 0.0)
        self._lib.tblis_tensor_mult(
            None,
            None,
            ctypes.byref(ta),
            labels(la),
            ctypes.byref(tb),
            labels(lb),
            ctypes.byref(tc),
            labels(lc),
        )
        del keep_a, keep_b, keep_c
        return c

    def set_num_threads(self, n: int) -> None:
        """Set the threads of every later call, from any thread."""
        self._lib.tblis_set_num_threads(n)

    def get_num_threads(self) -> int:
        """Return the threads of a call."""
        return int(self._lib.tblis_get_num_threads())


def _tensor(x: np.ndarray, scale: float) -> tuple[_Tensor, tuple[object, ...]]:
    """A ``tblis_tensor`` viewing ``x``, and the arrays its pointers refer to."""
    kind = _TYPES[x.dtype]
    lens = (_Len * x.ndim)(*x.shape)
    strides = (_Len * x.ndim)(*(s // x.itemsize for s in x.strides))
    scalar = _Scalar((ctypes.c_double * 2)(0.0, 0.0), kind)
    if x.dtype.itemsize // (2 if x.dtype.kind == "c" else 1) == 4:
        ctypes.cast(ctypes.pointer(scalar.data), ctypes.POINTER(ctypes.c_float))[0] = (
            scale
        )
    else:
        scalar.data[0] = scale
    tensor = _Tensor(kind, 0, scalar, x.ctypes.data, x.ndim, lens, strides)
    return tensor, (lens, strides)


def _candidates() -> list[str]:
    """The libraries to try, in order."""
    explicit = os.environ.get("PORTC_TBLIS_LIB")
    if explicit:
        return [explicit]
    found = []
    system = ctypes.util.find_library("tblis")
    if system:
        found.append(system)
    spec = importlib.util.find_spec("pytblis")
    if spec is not None and spec.submodule_search_locations:
        root = Path(next(iter(spec.submodule_search_locations)))
        # Where auditwheel (Linux) and delocate (macOS) put a wheel's libraries.
        for folder in (root.parent / "pytblis.libs", root / ".dylibs"):
            found.extend(sorted(str(p) for p in folder.glob("libtblis*")))
    return found


def _blis_arch(cpuinfo: str = "/proc/cpuinfo") -> str | None:
    """The BLIS configuration TBLIS needs forced on this CPU, if any.

    The BLIS inside TBLIS knows AMD CPUs up to Zen 4 (family 0x19). It runs later
    ones (Zen 5 is family 0x1A) with its generic kernels, about six times slower,
    while its ``skx`` kernels run them at 92% of the ``zgemm`` peak. Forcing
    ``skx`` on a Zen 4 instead makes it about four times slower.
    """
    try:
        text = Path(cpuinfo).read_text()
    except OSError:
        return None
    fields = {}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if not key.strip():
            break  # the first processor is enough
        fields.setdefault(key.strip(), value.strip())
    try:
        family = int(fields.get("cpu family", "0"))
    except ValueError:
        return None
    amd = fields.get("vendor_id") == "AuthenticAMD"
    if (
        amd
        and family >= _FIRST_UNKNOWN_AMD
        and "avx512f" in fields.get("flags", "").split()
    ):
        return "skx"
    return None


@contextmanager
def _environ(name: str, value: str | None) -> Generator[None]:
    """Set an environment variable for the block, unless it is set already."""
    if value is None or name in os.environ:
        yield
        return
    os.environ[name] = value
    try:
        yield
    finally:
        del os.environ[name]


def _self_test(tblis: Tblis) -> None:
    """Check every dtype, a strided operand and a batched index against einsum."""
    rng = np.random.default_rng(0)
    for dtype in _TYPES:
        a = rng.standard_normal((5, 6, 7, 3)) + 1j * rng.standard_normal((5, 6, 7, 3))
        b = rng.standard_normal((7, 6, 4, 3)) + 1j * rng.standard_normal((7, 6, 4, 3))
        a = a.real.astype(dtype) if dtype.kind == "f" else a.astype(dtype)
        b = b.real.astype(dtype) if dtype.kind == "f" else b.astype(dtype)
        # A permuted view; ``s`` is kept in both operands and the output.
        a = a.transpose(2, 0, 1, 3)
        got = tblis.mult(a, b, "kijs", "kjls", "lsi")
        want = np.einsum("kijs,kjls->lsi", a, b)
        rtol = 1e-4 if dtype.itemsize // (2 if dtype.kind == "c" else 1) == 4 else 1e-12
        if not np.allclose(got, want, rtol=rtol, atol=rtol):
            msg = f"TBLIS self-test failed for {dtype}: does the C ABI match?"
            raise RuntimeError(msg)


@cache
def load() -> Tblis:
    """Load TBLIS once, check it, and return it.

    On AMD CPUs with AVX-512, ``BLIS_ARCH_TYPE=skx`` is set while TBLIS loads and
    picks its kernels, unless it is set already; it is restored afterwards, so
    that another BLIS in the process, such as AOCL, never sees it.

    Returns:
        The library.

    Raises:
        OSError: If no library is found, or none loads and passes the self-test.
    """
    candidates = _candidates()
    if not candidates:
        msg = "No libtblis found: install portc[tblis] or set PORTC_TBLIS_LIB."
        raise OSError(msg)
    errors = []
    arch = os.environ.get("BLIS_ARCH_TYPE") or _blis_arch()
    for path in candidates:
        with _environ("BLIS_ARCH_TYPE", arch):
            # A system TBLIS that lacks a symbol or has another ABI gives way to the
            # next candidate, such as the wheel's.
            try:
                tblis = Tblis(path, arch)
                # The first call picks the kernels, so it runs with the variable set.
                _self_test(tblis)
            except (OSError, AttributeError, RuntimeError) as err:
                errors.append(f"{path}: {err}")
                continue
        return tblis
    msg = "No libtblis loads: " + "; ".join(errors)
    raise OSError(msg)
