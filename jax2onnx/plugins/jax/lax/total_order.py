# jax2onnx/plugins/jax/lax/total_order.py

"""Comparisons in the total order of floating-point numbers.

JAX sorts and searches with them. They order ``-0.0`` before ``0.0`` and NaN
after infinity. JAX places a NaN whose sign bit is set before minus infinity;
ONNX does not define the sign of a NaN, so the export treats every NaN alike.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, Final

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _is_float(x: jax.Array) -> bool:
    return bool(jnp.issubdtype(x.dtype, jnp.floating))


def _is_nan(x: jax.Array) -> jax.Array:
    return lax.ne(x, x)


def _zero_order(compare: Callable[..., jax.Array], x: Any, y: Any) -> jax.Array:
    """Compare equal numbers; the reciprocals of the two zeros differ in sign."""
    return lax.eq(x, y) & compare(lax.reciprocal(x), lax.reciprocal(y))


def _less(x: jax.Array, y: jax.Array) -> jax.Array:
    if not _is_float(x):
        return lax.lt(x, y)
    return lax.lt(x, y) | (~_is_nan(x) & _is_nan(y)) | _zero_order(lax.lt, x, y)


def _less_or_equal(x: jax.Array, y: jax.Array) -> jax.Array:
    if not _is_float(x):
        return lax.le(x, y)
    return lax.lt(x, y) | _is_nan(y) | _zero_order(lax.le, x, y)


def _equal(x: jax.Array, y: jax.Array) -> jax.Array:
    if not _is_float(x):
        return lax.eq(x, y)
    return (_is_nan(x) & _is_nan(y)) | _zero_order(lax.eq, x, y)


_X: Final = np.array(
    [-np.inf, -1.0, -0.0, -0.0, 0.0, 0.0, 1.0, np.inf, np.nan, np.nan, 2.0],
    dtype=np.float32,
)
_Y: Final = np.array(
    [-1.0, -1.0, 0.0, -0.0, -0.0, 0.0, 0.5, np.nan, np.nan, np.inf, 2.0],
    dtype=np.float32,
)


def _metadata(name: str) -> dict[str, Any]:
    primitive = getattr(jax.lax, f"{name}_p")
    return {
        "jaxpr_primitive": name,
        "jax_doc": "https://docs.jax.dev/en/latest/_autosummary/jax.lax.sort.html",
        "onnx": [
            {
                "component": operator,
                "doc": f"https://onnx.ai/onnx/operators/onnx__{operator}.html",
            }
            for operator in ("Less", "Equal", "Or", "And", "Reciprocal")
        ],
        "since": "0.22.0",
        "context": "primitives.lax",
        "component": name,
        "testcases": [
            {
                "testcase": f"{name}_special_values",
                "callable": lambda x, y: primitive.bind(x, y),
                "input_values": [_X, _Y],
            },
            {
                "testcase": f"{name}_int32",
                "callable": lambda x, y: primitive.bind(x, y),
                "input_values": [
                    np.array([1, 2, 3], dtype=np.int32),
                    np.array([2, 2, 2], dtype=np.int32),
                ],
            },
        ],
    }


class _TotalOrderPlugin(PrimitiveLeafPlugin):
    comparison: ClassVar[Callable[..., jax.Array]]

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, self.comparison)


@register_native_primitive(**_metadata("lt_to"))
class LtToPlugin(_TotalOrderPlugin):
    comparison = staticmethod(_less)


@register_native_primitive(**_metadata("le_to"))
class LeToPlugin(_TotalOrderPlugin):
    comparison = staticmethod(_less_or_equal)


@register_native_primitive(**_metadata("eq_to"))
class EqToPlugin(_TotalOrderPlugin):
    comparison = staticmethod(_equal)
