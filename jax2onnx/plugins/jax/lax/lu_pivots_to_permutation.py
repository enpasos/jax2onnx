# jax2onnx/plugins/jax/lax/lu_pivots_to_permutation.py

from __future__ import annotations

import jax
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
    jaxpr_primitive=jax.lax.linalg.lu_pivots_to_permutation_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.lu_pivots_to_permutation.html",
    onnx=[
        {
            "component": "Loop",
            "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html",
        },
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
        {
            "component": "Gather",
            "doc": "https://onnx.ai/onnx/operators/onnx__Gather.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="lu_pivots_to_permutation",
    testcases=[
        {
            "testcase": "lu_pivots_to_permutation_basic",
            "callable": lambda pivots: jax.lax.linalg.lu_pivots_to_permutation(
                pivots, permutation_size=4
            ),
            "input_values": [np.asarray([2, 2, 3, 3], dtype=np.int32)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Loop"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "lu_pivots_to_permutation_identity",
            "callable": lambda pivots: jax.lax.linalg.lu_pivots_to_permutation(
                pivots, permutation_size=3
            ),
            "input_values": [np.asarray([0, 1, 2], dtype=np.int32)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Loop"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "lu_pivots_to_permutation_batched",
            "callable": lambda pivots: jax.lax.linalg.lu_pivots_to_permutation(
                pivots, permutation_size=4
            ),
            "input_values": [np.asarray([[2, 2, 3, 3], [0, 2, 3, 3]], dtype=np.int32)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Transpose:4x2 -> Loop"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class LuPivotsToPermutationPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.lu_pivots_to_permutation``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(
            ctx,
            eqn,
            _matrix_formulas.permutation,
            permutation_size=eqn.params["permutation_size"],
        )
