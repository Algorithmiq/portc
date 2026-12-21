"""Fixtures shared by the test modules."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from portc.utils import _pairwise

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def tblis_backend() -> _pairwise.TblisBackend:
    """A TBLIS backend of its own, or a skip where TBLIS does not load."""
    from portc.utils import _tblis  # noqa: PLC0415

    try:
        library = _tblis.load()
    except (OSError, RuntimeError) as err:
        pytest.skip(f"TBLIS unavailable: {err}")
    return _pairwise.TblisBackend(library)


@pytest.fixture
def fresh_backends() -> Iterator[None]:
    """Forget which backends were resolved, before and after the test."""
    _pairwise._resolve.cache_clear()
    yield
    _pairwise._resolve.cache_clear()
