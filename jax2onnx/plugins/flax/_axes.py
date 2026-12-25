# jax2onnx/plugins/flax/_axes.py

"""Read the axes and the parameters of Flax normalization layers."""

from __future__ import annotations

from collections.abc import Iterable

import jax
import jax.numpy as jnp


def normalized_axes(axes: int | Iterable[int], rank: int) -> tuple[int, ...]:
    """Return ``axes`` as sorted non-negative positions, as Flax reads them."""
    selected = axes if isinstance(axes, Iterable) else (axes,)
    return tuple(sorted({int(axis) % rank for axis in selected}))


def is_last_axis(axes: int | Iterable[int], rank: int) -> bool:
    """Whether ``axes`` selects only the last of ``rank`` axes."""
    return normalized_axes(axes, rank) == (rank - 1,)


def as_vector(parameter: jax.Array) -> jax.Array:
    """All entries on one axis. A vector stays the array that the model names."""
    return parameter if parameter.ndim == 1 else jnp.reshape(parameter, -1)
