# jax2onnx/plugins/_runtime_flags.py

"""Flags of the exported callable that become inputs of the model.

``to_onnx(..., input_params={"deterministic": True})`` passes the value while
tracing and also turns ``deterministic`` into a graph input. Code that runs during
the trace sees only the plain value, so it asks here whether the user of the model
decides about it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Final

import jax
import numpy as np

# Pairs of a name and a value. The recordings that ``jax.jit`` keeps of a function are
# separate for each value of this setting.
_RUNTIME_FLAGS: Final = jax.make_user_context(default_value=())


@contextmanager
def runtime_flag_scope(parameters: Mapping[str, object]) -> Iterator[None]:
    """Let the flags among ``parameters`` be inputs of the model."""
    flags = tuple(
        (name, bool(value))
        for name, value in parameters.items()
        if isinstance(value, (bool, np.bool_))
    )
    with _RUNTIME_FLAGS(flags):
        yield


def runtime_flags() -> Mapping[str, bool]:
    """The flags that are inputs of the model, with their values in the trace."""
    return dict(_RUNTIME_FLAGS.value)
