# jax2onnx/plugins/jax/lax/cholesky_update.py

from __future__ import annotations

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _rotate_rows(r_matrix: jax.Array, w_vector: jax.Array) -> jax.Array:
    """Apply the Givens rotations of JAX, one for each row of the factor."""

    def rotate(
        w: jax.Array, position_and_row: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        k, row = position_and_row
        x, y = row[k], w[k]
        scale = jnp.maximum(jnp.abs(x), jnp.abs(y))
        x, y = x / scale, y / scale
        inverse_length = 1 / jnp.sqrt(x * x + y * y)
        nothing_to_do = w[k] == 0
        cos = jnp.where(nothing_to_do, 1, x * inverse_length)
        sin = jnp.where(nothing_to_do, 0, y * inverse_length)
        return cos * w - sin * row, cos * row + sin * w

    positions = jnp.arange(w_vector.shape[0])
    return lax.scan(rotate, w_vector, (positions, r_matrix))[1]


@register_native_primitive(
    jaxpr_primitive=jax.lax.linalg.cholesky_update_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.cholesky_update.html",
    onnx=[
        {"component": "Loop", "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html"},
        {
            "component": "Gather",
            "doc": "https://onnx.ai/onnx/operators/onnx__Gather.html",
        },
        {"component": "Sqrt", "doc": "https://onnx.ai/onnx/operators/onnx__Sqrt.html"},
        {"component": "Div", "doc": "https://onnx.ai/onnx/operators/onnx__Div.html"},
        {"component": "Mul", "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html"},
        {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
        {"component": "Sub", "doc": "https://onnx.ai/onnx/operators/onnx__Sub.html"},
    ],
    since="0.12.1",
    context="primitives.lax",
    component="cholesky_update",
    testcases=[
        {
            "testcase": "cholesky_update_upper_3x3",
            "callable": lambda r, w: jax.lax.linalg.cholesky_update(r, w),
            "input_values": [
                np.asarray(
                    [
                        [2.0, 0.5, 0.4],
                        [0.0, 1.8, -0.2],
                        [0.0, 0.0, 1.5],
                    ],
                    dtype=np.float32,
                ),
                np.asarray([0.2, -0.4, 0.3], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(["Loop:3"], no_unused_inputs=True),
        },
        {
            "testcase": "cholesky_update_identity",
            "callable": lambda r, w: jax.lax.linalg.cholesky_update(r, w),
            "input_values": [
                np.asarray(np.eye(4), dtype=np.float32),
                np.asarray([0.1, 0.2, -0.1, 0.3], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(["Loop:4"], no_unused_inputs=True),
        },
        {
            "testcase": "cholesky_update_zeros",
            "callable": lambda r, w: jax.lax.linalg.cholesky_update(r, w),
            "input_values": [
                np.asarray(
                    [[0.0, 0.5, 0.4], [0.0, 0.0, -0.2], [0.0, 0.0, -1.5]],
                    dtype=np.float32,
                ),
                np.asarray([0.0, 0.4, 0.0], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(["Loop:3"], no_unused_inputs=True),
        },
    ],
)
class CholeskyUpdatePlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.cholesky_update`` as one loop over the rows."""

    def lower(self, ctx: LoweringContextProtocol, eqn: jax.core.JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, _rotate_rows)
