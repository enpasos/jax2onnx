# jax2onnx/plugins/jax/lax/svd.py

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax import _matrix_formulas
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.linalg.svd_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.svd.html",
    onnx=[
        {"component": op, "doc": f"https://onnx.ai/onnx/operators/onnx__{op}.html"}
        for op in ("Loop", "MatMul", "ReduceSum", "Sqrt", "TopK", "Gather", "Where")
    ],
    since="0.12.1",
    context="primitives.lax",
    component="svd",
    testcases=[
        {
            "testcase": "svd_1x1_default",
            "callable": lambda x: jax.lax.linalg.svd(x),
            "input_values": [np.asarray([[-2.0]], dtype=np.float32)],
            "post_check_onnx_graph": EG(
                ["Concat:2x1 -> Slice:1x1 -> ReduceL2:1 -> TopK:1 -> Mul:1"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "svd_1x1_values_only",
            "callable": lambda x: jax.lax.linalg.svd(x, compute_uv=False),
            "input_values": [np.asarray([[0.5]], dtype=np.float32)],
            "post_check_onnx_graph": EG(
                ["Div:1x1 -> ReduceL2:1 -> TopK:1 -> Mul:1"], no_unused_inputs=True
            ),
        },
        {
            "testcase": "svd_2x2_values_only",
            "callable": lambda x: jax.lax.linalg.svd(x, compute_uv=False),
            "input_values": [
                np.asarray(
                    [
                        [3.0, 1.0],
                        [0.0, 2.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Loop -> ReduceL2:2 -> TopK:2 -> Mul:2"], no_unused_inputs=True
            ),
        },
        {
            "testcase": "svd_3x2_values_only",
            "callable": lambda x: jax.lax.linalg.svd(x, compute_uv=False),
            "input_values": [
                np.asarray(
                    [
                        [3.0, 1.0],
                        [0.0, 2.0],
                        [1.0, -1.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Loop -> ReduceL2:2 -> TopK:2 -> Mul:2"], no_unused_inputs=True
            ),
        },
        {
            "testcase": "svd_2x4_values_only",
            "callable": lambda x: jax.lax.linalg.svd(x, compute_uv=False),
            "input_values": [
                np.asarray(
                    [
                        [2.0, -1.0, 0.5, 3.0],
                        [1.0, 0.0, -2.0, 4.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Loop -> ReduceL2:2 -> TopK:2 -> Mul:2"], no_unused_inputs=True
            ),
        },
        {
            "testcase": "svd_product_4x3",
            # The factors are unique only up to the signs of their columns.
            "callable": lambda x: (lambda u, s, vt: (u * s) @ vt)(
                *jnp.linalg.svd(x, full_matrices=False)
            ),
            "input_values": [np.arange(12, dtype=np.float32).reshape(4, 3) % 5],
            "post_check_onnx_graph": EG(
                [
                    (
                        "Loop -> Slice:4x3 -> ReduceL2:3 -> TopK:3 -> Mul:3",
                        {"counts": {"Loop": 2}},
                    )
                ],
                no_unused_inputs=True,
            ),
        },
    ],
)
class SvdPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.svd`` with rotations of the columns."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        params = eqn.params
        subset = params["subset_by_index"]
        shape = eqn.invars[0].aval.shape
        if subset is not None and subset != (0, min(shape[-2:])):
            raise NotImplementedError("svd with subset_by_index is not supported yet")
        lower_decomposition(
            ctx,
            eqn,
            _matrix_formulas.svd,
            full_matrices=bool(params["full_matrices"]),
            compute_uv=bool(params["compute_uv"]),
        )
