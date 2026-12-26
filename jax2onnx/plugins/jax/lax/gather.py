# jax2onnx/plugins/jax/lax/gather.py

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax.gather_utils import lower_gather
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.gather_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.gather.html",
    onnx=[
        {
            "component": "Gather",
            "doc": "https://onnx.ai/onnx/operators/onnx__Gather.html",
        },
        {
            "component": "GatherElements",
            "doc": "https://onnx.ai/onnx/operators/onnx__GatherElements.html",
        },
        {
            "component": "GatherND",
            "doc": "https://onnx.ai/onnx/operators/onnx__GatherND.html",
        },
    ],
    since="0.2.0",
    context="primitives.lax",
    component="gather",
    testcases=[
        {
            "testcase": "gather_trig_where_pipeline_f64_indices_i64",
            "callable": lambda data, indices: _masked_gather_trig_local(data, indices),
            "input_values": [
                np.array(
                    [
                        [1.0, 2.0, 3.0],
                        [4.0, 5.0, 6.0],
                        [7.0, 8.0, 9.0],
                        [10.0, 11.0, 12.0],
                    ],
                    dtype=np.float64,
                ),
                np.array([0, 2], dtype=np.int64),
            ],
            "expected_output_shapes": [(2, 3)],
            "expected_output_dtypes": [np.float64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "Gather:2x3 -> Mul:2x3 -> Sin:2x3 -> Add:2x3 -> Greater:2x3 -> Where:2x3",
                        "inputs": {2: {"const": 0.0}},
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "gather_trig_where_pipeline_f64_indices_i32",
            "callable": lambda data, indices: _masked_gather_trig_local(data, indices),
            "input_values": [
                np.array(
                    [
                        [1.0, 2.0, 3.0],
                        [4.0, 5.0, 6.0],
                        [7.0, 8.0, 9.0],
                        [10.0, 11.0, 12.0],
                    ],
                    dtype=np.float64,
                ),
                np.array([1, 3], dtype=np.int32),
            ],
            "expected_output_shapes": [(2, 3)],
            "expected_output_dtypes": [np.float64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "Gather:2x3 -> Mul:2x3 -> Sin:2x3 -> Add:2x3 -> Greater:2x3 -> Where:2x3",
                        "inputs": {2: {"const": 0.0}},
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "gather_f64_data_i64_indices_output_is_f64",
            "callable": lambda data, idx: data[idx],
            "input_values": [
                np.array(
                    [
                        [1.0, 2.0, 3.0],
                        [4.0, 5.0, 6.0],
                        [7.0, 8.0, 9.0],
                        [10.0, 11.0, 12.0],
                    ],
                    dtype=np.float64,
                ),
                np.array([0, 2], dtype=np.int64),
            ],
            "expected_output_shapes": [(2, 3)],
            "expected_output_dtypes": [np.float64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["Gather:2x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "gather_f64_data_i32_indices_cast_and_output_is_f64",
            "callable": lambda data, idx: data[idx],
            "input_values": [
                np.array(
                    [
                        [1.0, 2.0, 3.0],
                        [4.0, 5.0, 6.0],
                        [7.0, 8.0, 9.0],
                        [10.0, 11.0, 12.0],
                    ],
                    dtype=np.float64,
                ),
                np.array([1, 3], dtype=np.int32),
            ],
            "expected_output_shapes": [(2, 3)],
            "expected_output_dtypes": [np.float64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["Gather:2x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "gather_static",
            "callable": lambda x: jax.lax.gather(
                x,
                jax.numpy.array([[1], [0]]),
                jax.lax.GatherDimensionNumbers(
                    offset_dims=(1,),
                    collapsed_slice_dims=(0,),
                    start_index_map=(0,),
                ),
                slice_sizes=(1, 3),
            ),
            "input_shapes": [(3, 3)],
            "expected_output_shapes": [(2, 3)],
            "post_check_onnx_graph": EG(
                ["Gather:2x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "gather_fill_or_drop_oob_i32",
            "callable": lambda x: jax.lax.gather(
                x,
                jax.numpy.array([[-1], [1], [3]], dtype=jnp.int32),
                jax.lax.GatherDimensionNumbers(
                    offset_dims=(),
                    collapsed_slice_dims=(0,),
                    start_index_map=(0,),
                ),
                slice_sizes=(1,),
                mode=jax.lax.GatherScatterMode.FILL_OR_DROP,
                fill_value=-9,
            ),
            "input_values": [np.array([10, 20, 30], dtype=np.int32)],
            "expected_output_shapes": [(3,)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Gather:3 -> Where:3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "gather_along_axis",
            "callable": lambda x, i: jnp.take_along_axis(x, i, axis=1),
            "input_values": [
                np.arange(12, dtype=np.float32).reshape(3, 4),
                np.array([[0, 3], [-1, 1], [4, -5]], dtype=np.int32),
            ],
            "post_check_onnx_graph": EG(
                ["Clip:3x2 -> GatherElements:3x2 -> Where:3x2"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "gather_dynamic_batch_simple_index",
            "callable": lambda x: x[:, 0, :],
            "input_shapes": [("B", 50, 256)],
            "expected_output_shapes": [("B", 256)],
            "post_check_onnx_graph": EG(
                [
                    "Slice -> Squeeze",
                    {"path": "Gather:Bx256", "inputs": {1: {"const": 0.0}}},
                ],
                mode="any",
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
    ],
)
class GatherPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.gather`` to ``Gather``, ``GatherElements`` or ``GatherND``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_gather(ctx, eqn)


def _masked_gather_trig_local(data: Any, indices: Any) -> Any:
    data = jnp.asarray(data, dtype=jnp.float64)
    gathered = data[indices]
    result = gathered * jnp.array(2.0, dtype=jnp.float64)
    result = jnp.sin(result) + jnp.cos(result)
    mask = result > jnp.array(0.5, dtype=jnp.float64)
    return jnp.where(mask, result, jnp.array(0.0, dtype=jnp.float64))
