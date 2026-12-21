"""Site kernels of the SRC sweep and the memory they need.

Every kernel is one of the contractions of the sweep restricted to a batch: a slice
of the sketch index for the environments and the sketch, a slice of the rows of
the new projected environment otherwise. Batching never changes the result beyond
rounding, because the sketch index and those rows are free indices of their
contractions.

A kernel runs as the pairwise steps `portc._contract.schedule` plans for its
shapes, on the backend of the sweep (`portc.utils.resolve_backend`).
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, NamedTuple

from array_api_compat import array_namespace

from ._contract import schedule
from .utils import Tensordot, gemm

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

    from ._contract import Schedule, Shape
    from .utils import Array, Backend

# The labels of the equations, in order: enough for stacks of 19 layers.
_SYMBOLS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


class Equations(NamedTuple):
    """The einsum equations of one sweep, for a fixed stack depth."""

    ltr: str
    rtl_m: str
    rtl_s: str
    first: str


@cache
def equations(depth: int) -> Equations:
    """Generate the sweep equations for a stack of ``depth`` layers.

    Layer ``i`` at a site carries ``(a_i, b_i, x_i, x_{i+1})``: left and right
    bonds, then its upper and lower physical legs, so that consecutive layers share
    ``x``. The output legs are ``x_0`` (up) and ``x_depth`` (down).

    Raises:
        ValueError: If the stack is too deep to label.
    """
    if 3 * depth + 4 > len(_SYMBOLS):
        msg = f"Stacks of at most {(len(_SYMBOLS) - 4) // 3} layers are supported."
        raise ValueError(msg)
    symbols = iter(_SYMBOLS)
    sketch, eta_right, eta_left = next(symbols), next(symbols), next(symbols)
    left = "".join(next(symbols) for _ in range(depth))
    right = "".join(next(symbols) for _ in range(depth))
    phys = [next(symbols) for _ in range(depth + 1)]
    up, down = phys[0], phys[-1]
    layers = ",".join(
        f"{left[i]}{right[i]}{phys[i]}{phys[i + 1]}" for i in range(depth)
    )
    return Equations(
        ltr=f"{sketch}{left},{sketch}{up}{down},{layers}->{sketch}{right}",
        rtl_m=f"{sketch}{left},{layers},{eta_right}{right}->{eta_right}{up}{down}{sketch}",
        rtl_s=f"{eta_left}{eta_right}{up}{down},{layers},{eta_right}{right}->{eta_left}{left}",
        first=f"{layers},{eta_right}{right}->{left}{eta_right}{up}{down}",
    )


def contract(plan: Schedule, operands: Sequence[Array], backend: Backend) -> Array:
    """Run the steps of a schedule on ``operands`` with ``backend``.

    Intermediates are dropped as soon as a step consumes them, so the memory in use
    is the one `Schedule.peak` counts.
    """
    live = list(operands)
    for step in plan.steps:
        i, j = step.pop
        a, b = live.pop(i), live.pop(j)
        if step.gemm is None:
            live.append(backend.mult(a, b, step.a, step.b, step.out))
        else:
            live.append(gemm(a, b, step.gemm))
        del a, b
    return live[0]


class SiteKernels:
    """The four contractions of the sweep, each applied to one batch.

    Args:
        depth: The number of layers of the stack.
        backend: How pairs of operands are contracted; GEMMs by default.
        dtype: The working dtype, which the cores and sketches are cast to when the
            backend needs operands of one dtype.
    """

    def __init__(
        self,
        depth: int,
        backend: Backend | None = None,
        dtype: np.dtype | None = None,
    ) -> None:
        self.eqs = equations(depth)
        self.backend = backend or Tensordot()
        self.dtype = dtype

    def _run(self, eq: str, *operands: Array) -> Array:
        shapes = tuple(tuple(op.shape) for op in operands)
        return contract(
            schedule(eq, shapes, self.backend.direct_min), operands, self.backend
        )

    def prepare(self, arrays: Sequence[Array]) -> tuple[Array, ...]:
        """Lay out a site's cores or sketch as the schedules expect them.

        The schedules count copies for C-contiguous operands, so other layouts,
        such as an adjoint MPO given as transposed views, are copied once here
        rather than at every batch. Operands are also cast to the working dtype if
        the backend needs it.

        Args:
            arrays: Arrays of one site, read by every batch of its kernels.

        Returns:
            The arrays, C-contiguous and cast; an array that already is comes back
            as it is.
        """
        # A copy for the layout alone fits in the plan's room for the site's staged
        # cores: only cores used as given, which leave that room empty, need one.
        dtype = self.dtype if self.backend.uniform_dtype else None
        return tuple(
            array_namespace(x).ascontiguousarray(x, dtype=dtype) for x in arrays
        )

    def env(self, env: Array, omega: Array, cores: Sequence[Array]) -> Array:
        """Advance a batch of sketch columns of the environment by one site.

        Args:
            env: Columns ``lo:hi`` of ``C_j``, shape ``(b, *left_bonds)``.
            omega: The same columns of the site's Gaussian tensor, ``(b, up, down)``.
            cores: The padded cores of the site.

        Returns:
            Columns ``lo:hi`` of ``C_{j+1}``, shape ``(b, *right_bonds)``.
        """
        return self._run(self.eqs.ltr, env, omega, *cores)

    def sketch(self, env: Array, cores: Sequence[Array], proj: Array) -> Array:
        """Sketch a batch of columns of the site's running core.

        Args:
            env: Columns ``lo:hi`` of ``C_j``, shape ``(b, *left_bonds)``.
            cores: The padded cores of the site.
            proj: The projected environment ``S``, ``(eta, *right_bonds)``.

        Returns:
            Columns ``lo:hi`` of the sketch, shape ``(eta, up, down, b)``.
        """
        return self._run(self.eqs.rtl_m, env, *cores, proj)

    def project(self, eta: Array, cores: Sequence[Array], proj: Array) -> Array:
        """Project a batch of rows of the new projected environment.

        Args:
            eta: Rows ``lo:hi`` of the conjugated output core, ``(b, eta, up, down)``.
            cores: The padded cores of the site.
            proj: The projected environment ``S``, ``(eta, *right_bonds)``.

        Returns:
            Rows ``lo:hi`` of the new ``S``, shape ``(b, *left_bonds)``.
        """
        return self._run(self.eqs.rtl_s, eta, *cores, proj)

    def first(self, cores: Sequence[Array], proj: Array) -> Array:
        """Contract the first site with a batch of rows of ``S``.

        Args:
            cores: The padded cores of the first site.
            proj: Rows ``lo:hi`` of ``S``, ``(b, *right_bonds)``.

        Returns:
            The output core for those rows, ``(*left_bonds, b, up, down)``.
        """
        return self._run(self.eqs.first, *cores, proj)


def peak_elements(eq: str, shapes: tuple[Shape, ...], direct_min: int | None) -> int:
    """The peak elements a kernel allocates beyond its inputs, as it runs.

    Args:
        eq: The kernel's equation.
        shapes: The operand shapes.
        direct_min: The backend's `Backend.direct_min`.

    Returns:
        `Schedule.peak` of the kernel's schedule: the final output is included, the
        inputs are not.
    """
    return schedule(eq, shapes, direct_min).peak
