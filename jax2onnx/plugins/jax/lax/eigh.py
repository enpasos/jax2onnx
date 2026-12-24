# jax2onnx/plugins/jax/lax/eigh.py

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
    jaxpr_primitive=jax.lax.linalg.eigh_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.eigh.html",
    onnx=[
        {"component": op, "doc": f"https://onnx.ai/onnx/operators/onnx__{op}.html"}
        for op in ("Loop", "MatMul", "ReduceSum", "Sqrt", "TopK", "Gather", "Where")
    ],
    since="0.12.1",
    context="primitives.lax",
    component="eigh",
    testcases=[
        {
            "testcase": "eigh_1x1",
            "callable": lambda x: jax.lax.linalg.eigh(
                x, lower=True, symmetrize_input=False
            ),
            "input_values": [np.asarray([[2.5]], dtype=np.float32)],
            "post_check_onnx_graph": EG(
                ["Where:1x1 -> Div:1x1"], no_unused_inputs=True
            ),
        },
        {
            "testcase": "eigh_2x2_lower_true",
            "callable": lambda x: jax.lax.linalg.eigh(x, lower=True)[1],
            "input_values": [
                np.asarray(
                    [
                        [2.0, 9.0],
                        [1.0, 3.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                [
                    "Loop -> ReduceSumSquare:2 -> Reshape:1x2 -> Sqrt:1x2 -> Div:2x2 -> "
                    "Gemm:2x2 -> Mul:2x2 -> ReduceSum:2 -> "
                    "Neg:2 -> TopK:2 -> Neg:2 -> Mul:2"
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "eigh_2x2_lower_false",
            "callable": lambda x: jax.lax.linalg.eigh(x, lower=False)[1],
            "input_values": [
                np.asarray(
                    [
                        [2.0, 1.0],
                        [9.0, 3.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                [
                    "Loop -> ReduceSumSquare:2 -> Reshape:1x2 -> Sqrt:1x2 -> Div:2x2 -> "
                    "Gemm:2x2 -> Mul:2x2 -> ReduceSum:2 -> "
                    "Neg:2 -> TopK:2 -> Neg:2 -> Mul:2"
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "eigh_2x2_subset_top1",
            "callable": lambda x: jax.lax.linalg.eigh(
                x, lower=True, subset_by_index=(1, 2)
            )[1],
            "input_values": [
                np.asarray(
                    [
                        [5.0, 0.0],
                        [1.0, 2.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(
                [
                    "Loop -> ReduceSumSquare:2 -> Reshape:1x2 -> Sqrt:1x2 -> Div:2x2 -> "
                    "Gemm:2x2 -> Mul:2x2 -> ReduceSum:2 -> "
                    "Neg:2 -> TopK:2 -> Slice:1 -> Neg:1 -> Mul:1"
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "eigh_product_5x5",
            # Eigenvectors are unique only up to their sign.
            "callable": lambda x: (lambda w, v: (v * w) @ v.T)(*jnp.linalg.eigh(x)),
            "input_values": [np.minimum(*np.indices((5, 5), dtype=np.float32))],
            "post_check_onnx_graph": EG(
                ["Loop -> ReduceSumSquare:5 -> Reshape:1x5 -> Sqrt:1x5 -> Div:5x5"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class EighPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.eigh`` with rotations of the columns."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(
            ctx,
            eqn,
            _matrix_formulas.eigh,
            lower=bool(eqn.params["lower"]),
            subset=eqn.params["subset_by_index"],
        )
