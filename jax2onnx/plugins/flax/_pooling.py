# jax2onnx/plugins/flax/_pooling.py

"""Shared rules for replacing a Flax pooling call with an ONNX pool."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Callable, TypeAlias

import jax
import jax.numpy as jnp

from jax2onnx._compat.jax import ShapedArray

# "SAME", "VALID", or one (low, high) pair per spatial axis.
PoolPadding: TypeAlias = "str | tuple[tuple[int, int], ...]"


def normalized_padding(padding: str | Sequence[Sequence[int]]) -> PoolPadding:
    """Return ``padding`` as a hashable primitive parameter."""
    if isinstance(padding, str):
        return padding
    return tuple((int(low), int(high)) for low, high in padding)


def lowers_as_onnx_pool(
    x: Any,
    window_shape: Sequence[int],
    padding: str | Sequence[Sequence[int]],
    *,
    float64: bool = True,
) -> bool:
    """Whether an ONNX pool computes the same as Flax for this call.

    The ONNX operators take one batch axis, one channel axis and floating-point
    data; ONNX Runtime also requires each padding to be smaller than the window,
    and ``float64=False`` states that it has no float64 kernel for the operator.
    Every other call is traced from Flax's own ``reduce_window`` implementation.
    """
    if x.dtype == jnp.float64 and not float64:
        return False
    if x.ndim != len(window_shape) + 2 or not jnp.issubdtype(x.dtype, jnp.floating):
        return False
    if isinstance(padding, str):
        return padding.upper() in ("SAME", "VALID")
    return len(padding) == len(window_shape) and all(
        0 <= pad < window for pair, window in zip(padding, window_shape) for pad in pair
    )


def lowers_as_average_pool(
    x: Any,
    window_shape: Sequence[int],
    padding: str | Sequence[Sequence[int]],
    count_include_pad: bool,
) -> bool:
    """Whether ONNX ``AveragePool`` computes the same as Flax for this call.

    If the padding does not count, Flax divides by an array in the default type
    of JAX. With x64 enabled, the result of a float32 pool is then float64, for
    which ONNX Runtime has no kernel.
    """
    counts = x.dtype if count_include_pad else jnp.result_type(float)
    return counts != jnp.float64 and lowers_as_onnx_pool(
        x, window_shape, padding, float64=False
    )


def is_valid_padding(padding: PoolPadding) -> bool:
    """Whether ``padding`` adds nothing."""
    if isinstance(padding, str):
        return padding.upper() == "VALID"
    return not any(pad for pair in padding for pad in pair)


def padding_attributes(padding: PoolPadding) -> dict[str, Any]:
    """Return the ONNX pool attribute that states ``padding``."""
    if isinstance(padding, str):
        same = padding.upper() == "SAME"
        return {"auto_pad": "SAME_UPPER" if same else "VALID"}
    lows, highs = zip(*padding)
    return {"pads": (*lows, *highs)}


def pooled_aval(
    original: Callable[..., Any] | None, x: Any, **call: Any
) -> ShapedArray:
    """Ask Flax for the output type; this also covers symbolic dimensions."""
    if original is None:
        raise RuntimeError("The original Flax pooling function was not captured")
    out = jax.eval_shape(
        lambda value: original(value, **call), jax.ShapeDtypeStruct(x.shape, x.dtype)
    )
    return ShapedArray(out.shape, out.dtype)
