"""Argument and layout checks shared by the public entry points.

A malformed call should fail at once with a message naming the culprit, rather than
as an opaque shape error deep inside the sweep.
"""

from __future__ import annotations

import numbers
from math import ceil, isfinite
from typing import TYPE_CHECKING

import numpy as np

from .utils import BACKENDS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._tensor_train import Site

__all__ = [
    "sketch_size",
    "validate_backend",
    "validate_chi_out",
    "validate_cutoff",
    "validate_open_boundary",
]


def sketch_size(chi_out: int, oversample: float | None) -> int:
    """Resolve the sketch size from an optional multiplicative factor.

    Args:
        chi_out: The validated output bond dimension.
        oversample: A finite factor of at least one, or ``None`` for the paper's
            recommendation.

    Returns:
        The oversampled bond dimension.

    Raises:
        ValueError: If ``oversample`` is not a finite real number of at least one.
    """
    if oversample is None:
        return max((3 * chi_out + 1) // 2, chi_out + 10)
    if (
        isinstance(oversample, bool)
        or not isinstance(oversample, numbers.Real)
        or not isfinite(oversample)
        or oversample < 1.0
    ):
        msg = f"oversample must be a finite factor >= 1.0, got {oversample!r}."
        raise ValueError(msg)
    return ceil(oversample * chi_out)


def validate_chi_out(chi_out: object) -> int:
    """Reject a non-integer or non-positive output bond dimension.

    Any `numbers.Integral` is accepted, so NumPy integers pass; `bool` does not.

    Args:
        chi_out: The requested output bond dimension.

    Returns:
        ``chi_out`` as a plain `int`.

    Raises:
        TypeError: If `chi_out` is not an integer.
        ValueError: If `chi_out` is not positive.
    """
    if isinstance(chi_out, bool) or not isinstance(chi_out, numbers.Integral):
        msg = f"chi_out must be an integer, got {chi_out!r}."
        raise TypeError(msg)
    if chi_out < 1:
        msg = f"chi_out must be positive, got {chi_out!r}."
        raise ValueError(msg)
    return int(chi_out)


def validate_cutoff(cutoff: float) -> None:
    """Reject a cutoff outside ``[0.0, 1.0)``.

    A cutoff of 1 or more would discard every singular value, and a negative one
    would silently mean "no truncation".

    Args:
        cutoff: The relative singular-value cutoff.

    Raises:
        ValueError: If `cutoff` is not a real number in ``[0.0, 1.0)``.
    """
    if not isinstance(cutoff, numbers.Real) or not 0.0 <= cutoff < 1.0:
        msg = f"cutoff must be in [0.0, 1.0), got {cutoff!r}."
        raise ValueError(msg)


def validate_backend(backend: object, device: str) -> None:
    """Reject a contraction backend that is unknown or does not run on ``device``.

    Whether a known backend loads is only checked when the sweep starts.

    Args:
        backend: The backend name.
        device: ``"cpu"`` or ``"gpu"``.

    Raises:
        TypeError: If `backend` is not a string.
        ValueError: If `backend` is unknown, or TBLIS is asked for on the GPU or
            cuTENSOR on the CPU.
    """
    if not isinstance(backend, str):
        msg = f"backend must be a string, got {backend!r}."
        raise TypeError(msg)
    if backend not in BACKENDS:
        msg = f"Unknown backend {backend!r}; expected one of {', '.join(BACKENDS)}."
        raise ValueError(msg)
    native = {"cpu": "tblis", "gpu": "cutensor"}.get(device)
    if backend in {"tblis", "cutensor"} and backend != native:
        msg = f"The {backend} backend does not run on device={device!r}."
        raise ValueError(msg)


def validate_open_boundary(
    train: Sequence[Site], boundary_ndim: int, index: int
) -> None:
    """Check that a train has the layout of an open-boundary MPS or MPO.

    An open-boundary train has rank ``boundary_ndim`` at its two ends and one more
    (the second bond) at every interior site. A periodic train has the interior rank
    everywhere; read from its first site it is misclassified as a train of the
    next-lower rank, which this check unmasks.

    A two-site train has no interior site, so a periodic one cannot be told apart
    from an open one of the same rank and is not caught.

    Args:
        train: The site arrays of the train.
        boundary_ndim: The rank of the boundary sites, as inferred from the first
            site.
        index: The position of the train in the stack, for the error message.

    Raises:
        ValueError: If the ranks do not follow the open-boundary pattern.
    """
    expected = [boundary_ndim, *[boundary_ndim + 1] * (len(train) - 2), boundary_ndim]
    ranks = [np.ndim(site) for site in train]
    if len(train) > 1 and ranks != expected:
        msg = (
            f"Train {index} has site ranks {ranks}, expected {expected}: only "
            "open boundary conditions are supported."
        )
        raise ValueError(msg)
