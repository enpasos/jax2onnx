# jax2onnx/plugins/flax/_axes.py

"""Read the axis attributes of Flax normalization layers."""

from __future__ import annotations

from collections.abc import Iterable


def normalized_axes(axes: int | Iterable[int], rank: int) -> tuple[int, ...]:
    """Return ``axes`` as sorted non-negative positions, as Flax reads them."""
    selected = axes if isinstance(axes, Iterable) else (axes,)
    return tuple(sorted({int(axis) % rank for axis in selected}))


def is_last_axis(axes: int | Iterable[int], rank: int) -> bool:
    """Whether ``axes`` selects only the last of ``rank`` axes."""
    return normalized_axes(axes, rank) == (rank - 1,)
