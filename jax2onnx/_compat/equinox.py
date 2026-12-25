# jax2onnx/_compat/equinox.py

"""Access to Equinox internals for which Equinox has no public API."""

from __future__ import annotations

from equinox._unvmap import (
    unvmap_all_p as unvmap_all_p,
    unvmap_any_p as unvmap_any_p,
    unvmap_max_p as unvmap_max_p,
)
from equinox.internal._nontraceable import nonbatchable_p as nonbatchable_p
from equinox.nn._normalisation import sentinel as normalization_sentinel
from equinox.nn._pool import _adaptive_pool1d as adaptive_pool1d
from equinox.nn._sequential import sentinel as sequential_sentinel

__all__ = [
    "adaptive_pool1d",
    "nonbatchable_p",
    "normalization_sentinel",
    "sequential_sentinel",
    "unvmap_all_p",
    "unvmap_any_p",
    "unvmap_max_p",
]
