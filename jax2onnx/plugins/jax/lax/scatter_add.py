# jax2onnx/plugins/jax/lax/scatter_add.py

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

# Ensure cond plugin metadata dependencies are registered.
from jax2onnx.plugins.jax.lax import cond as _cond_plugin  # noqa: F401

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax.scatter_utils import lower_scatter
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.scatter_add_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.scatter_add.html",
    onnx=[
        {
            "component": "ScatterElements(reduction='add')",
            "doc": "https://onnx.ai/onnx/operators/onnx__ScatterElements.html",
        },
        {
            "component": "ScatterND(reduction='add')",
            "doc": "https://onnx.ai/onnx/operators/onnx__ScatterND.html",
        },
    ],
    since="0.5.3",
    context="primitives.lax",
    component="scatter_add",
    testcases=[
        {
            "testcase": "scatter_add_vector",
            "callable": lambda x: x.at[jnp.array([0, 2], dtype=jnp.int32)].add(
                jnp.array([1.5, -2.0], dtype=x.dtype)
            ),
            "input_shapes": [(4,)],
            "post_check_onnx_graph": EG(
                ["ScatterND:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_add_scalar",
            "callable": lambda x: x.at[3].add(jnp.array(5.0, dtype=x.dtype)),
            "input_shapes": [(6,)],
            "post_check_onnx_graph": EG(
                [{"path": "ScatterND:6", "inputs": {2: {"const": 5.0}}}],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_add_simple_1d",
            "callable": lambda operand, indices, updates: jax.lax.scatter_add(
                operand,
                indices,
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(),
                    inserted_window_dims=(0,),
                    scatter_dims_to_operand_dims=(0,),
                ),
            ),
            "input_shapes": [(5,), (2, 1), (2,)],
            "input_dtypes": [jnp.float32, jnp.int32, jnp.float32],
            "post_check_onnx_graph": EG(
                ["ScatterND:5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_add_fill_or_drop_oob_1d",
            "callable": lambda operand, indices, updates: jax.lax.scatter_add(
                operand,
                indices,
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(),
                    inserted_window_dims=(0,),
                    scatter_dims_to_operand_dims=(0,),
                ),
                mode=jax.lax.GatherScatterMode.FILL_OR_DROP,
            ),
            "input_values": [
                np.zeros((3,), dtype=np.float32),
                np.array([[0], [3], [1]], dtype=np.int32),
                np.array([10.0, 20.0, 30.0], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(
                [
                    "Max:3x1 -> Min:3x1 -> Equal:3x1 -> Reshape:3 -> Where:3 -> ScatterND:3"
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_add_batch_updates_1d_operand",
            "callable": lambda operand, indices, updates: jax.lax.scatter_add(
                operand,
                indices,
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(),
                    inserted_window_dims=(0,),
                    scatter_dims_to_operand_dims=(0,),
                ),
            ),
            "input_shapes": [(5,), (2, 2, 1), (2, 2)],
            "input_dtypes": [jnp.float32, jnp.int32, jnp.float32],
            "post_check_onnx_graph": EG(
                ["ScatterND:5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_add_window_2d_operand_1d_indices",
            "callable": lambda operand, indices, updates: jax.lax.scatter_add(
                operand,
                indices,
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1,),
                    inserted_window_dims=(0,),
                    scatter_dims_to_operand_dims=(0,),
                ),
            ),
            "input_values": [
                np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
                np.array([[0]], dtype=np.int32),
                np.array([[10.0, 20.0, 30.0]], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(
                ["ScatterND:2x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_add_mismatched_window_dims_from_user_report",
            "callable": lambda operand, indices, updates: jax.lax.scatter_add(
                operand,
                indices,
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(0, 1, 2, 3),
                    inserted_window_dims=(),
                    scatter_dims_to_operand_dims=(1,),
                ),
            ),
            "input_values": [
                np.zeros((5, 208, 1, 1), dtype=np.float64),
                np.array([4], dtype=np.int32),
                np.ones((5, 200, 1, 1), dtype=np.float64),
            ],
            "run_only_f64_variant": True,
            "expected_output_shapes": [(5, 208, 1, 1)],
            "expected_output_dtypes": [jnp.float64],
            "post_check_onnx_graph": EG(
                ["Where -> ScatterElements:5x208x1x1"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_add_mismatched_window_dims_from_user_report2",
            "callable": lambda operand, indices, updates: jax.lax.scatter_add(
                operand,
                indices,
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(0, 1, 2, 3),
                    inserted_window_dims=(),
                    scatter_dims_to_operand_dims=(1,),
                ),
            ),
            "input_values": [
                np.zeros((3, 150, 1, 1), dtype=np.float64),
                np.array([7], dtype=np.int32),
                np.ones((3, 140, 1, 1), dtype=np.float64),
            ],
            "run_only_f64_variant": True,
            "expected_output_shapes": [(3, 150, 1, 1)],
            "expected_output_dtypes": [jnp.float64],
            "post_check_onnx_graph": EG(
                ["Where -> ScatterElements:3x150x1x1"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_add_mismatched_window_dims_from_user_report3",
            "callable": lambda operand, indices, updates: jax.lax.scatter_add(
                operand,
                indices,
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(0, 1, 2, 3),
                    inserted_window_dims=(),
                    scatter_dims_to_operand_dims=(1,),
                ),
            ),
            "input_values": [
                np.zeros((8, 50, 1, 1), dtype=np.float64),
                np.array([2], dtype=np.int32),
                np.ones((8, 45, 1, 1), dtype=np.float64),
            ],
            "run_only_f64_variant": True,
            "expected_output_shapes": [(8, 50, 1, 1)],
            "expected_output_dtypes": [jnp.float64],
            "post_check_onnx_graph": EG(
                ["Where -> ScatterElements:8x50x1x1"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_add_fluids_pattern_updates_5_4_1_1",
            "callable": lambda operand, indices, updates: jax.lax.scatter_add(
                operand,
                indices,
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(0, 1, 2, 3),
                    inserted_window_dims=(),
                    scatter_dims_to_operand_dims=(1,),
                ),
            ),
            "input_values": [
                np.zeros((5, 208, 1, 1), dtype=np.float64),
                np.array([0], dtype=np.int32),
                np.ones((5, 4, 1, 1), dtype=np.float64),
            ],
            "run_only_f64_variant": True,
            "expected_output_shapes": [(5, 208, 1, 1)],
            "expected_output_dtypes": [jnp.float64],
            "post_check_onnx_graph": EG(
                ["Where -> ScatterElements:5x208x1x1"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_add_in_cond_float64",
            "callable": lambda pred, operand, indices, updates: jax.lax.cond(
                pred,
                lambda op, idx, upd: jax.lax.scatter_add(
                    op,
                    idx,
                    upd,
                    jax.lax.ScatterDimensionNumbers(
                        update_window_dims=(0, 1, 2, 3),
                        inserted_window_dims=(),
                        scatter_dims_to_operand_dims=(1,),
                    ),
                ),
                lambda op, idx, upd: op,
                operand,
                indices,
                updates,
            ),
            "input_values": [
                np.array(True),
                np.zeros((8, 50, 1, 1), dtype=np.float64),
                np.array([2], dtype=np.int32),
                np.ones((8, 45, 1, 1), dtype=np.float64),
            ],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["If:8x50x1x1"],
            ),
        },
        {
            "testcase": "scatter_add_fp64_dtype_mismatch",
            "callable": lambda: jax.lax.scatter_add(
                jnp.zeros((4, 3), dtype=jnp.float64),
                jnp.array([[0, 0], [2, 1]], dtype=jnp.int32),
                jnp.ones((2,), dtype=jnp.float64),
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(),
                    inserted_window_dims=(0, 1),
                    scatter_dims_to_operand_dims=(0, 1),
                ),
            ),
            "run_only_f64_variant": True,
            "post_check_onnx_graph": lambda m: (
                __import__("onnx").checker.check_model(m) or True
            ),
        },
        {
            "testcase": "scatter_add_depth2_depth2_helper_regression",
            "callable": lambda: jax.lax.scatter_add(
                jnp.zeros((2, 3, 4, 5), dtype=jnp.float64),
                jnp.array([[0, 1], [1, 2]], dtype=jnp.int32),
                jnp.ones((2, 4, 5), dtype=jnp.float64),
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1, 2),
                    inserted_window_dims=(0, 1),
                    scatter_dims_to_operand_dims=(0, 1),
                ),
            ),
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["ConstantOfShape:2x3x4x5 -> ScatterND:2x3x4x5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_depth2_fp64_type_mismatch",
            "callable": lambda: jax.lax.scatter(
                jnp.zeros((2, 3, 4, 5), dtype=jnp.float64),
                jnp.array([[1]], dtype=jnp.int32),
                jnp.ones((1, 2, 3, 4, 5), dtype=jnp.float64),
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1, 2, 3, 4),
                    inserted_window_dims=(),
                    scatter_dims_to_operand_dims=(1,),
                ),
            ),
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["ConstantOfShape:2x3x4x5"],
                no_unused_inputs=True,
            ),
        },
        {
            # vmap adds operand/indices batching dims; rows keep a window dim.
            "testcase": "scatter_add_vmap_batching_dims_window",
            "callable": lambda x, idx, upd: jax.vmap(lambda x, i, u: x.at[i].add(u))(
                x, idx, upd
            ),
            "input_shapes": [("B", 6, 4), ("B", 3), ("B", 3, 4)],
            "input_dtypes": [jnp.float32, jnp.int32, jnp.float32],
            # Rows can repeat, and a batch of unknown size can have many of them.
            "post_check_onnx_graph": EG(
                [
                    "ScatterND:3x6x4",
                    "Reshape:Cx4 -> ScatterElements:Cx4 -> Reshape:Bx6x4",
                ],
                symbols={"B": None, "C": None},
                mode="any",
            ),
        },
        {
            # Nested vmaps produce two batching dims on the same scatter.
            "testcase": "scatter_add_nested_vmap_batching_dims",
            "callable": lambda x, idx, upd: jax.vmap(
                jax.vmap(lambda x, i, u: x.at[i].add(u))
            )(x, idx, upd),
            "input_shapes": [(2, 3, 6), (2, 3, 4), (2, 3, 4)],
            "input_dtypes": [jnp.float32, jnp.int32, jnp.float32],
            "post_check_onnx_graph": EG(["ScatterND:2x3x6"], no_unused_inputs=True),
        },
        {
            # Batching dims folded into the indices must keep the leading
            # window dim of updates apart from the batch and scatter dims.
            "testcase": "scatter_add_batching_dims_leading_window_dim",
            "callable": lambda operand, updates: jax.lax.scatter_add(
                operand,
                jnp.array([[[1], [2]], [[2], [1]]], dtype=jnp.int32),
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(0,),
                    inserted_window_dims=(1,),
                    scatter_dims_to_operand_dims=(1,),
                    operand_batching_dims=(0,),
                    scatter_indices_batching_dims=(0,),
                ),
            ),
            "input_values": [
                np.zeros((2, 4, 3), dtype=np.float32),
                np.arange(1, 13, dtype=np.float32).reshape(3, 2, 2),
            ],
            "post_check_onnx_graph": EG(
                ["Transpose:2x2x3 -> ScatterND:2x4x3"],
                no_unused_inputs=True,
            ),
        },
        {
            # Elementwise CLIP: index 9 clamps to the last element, and -7
            # (still negative after wrapping) to the first.
            "testcase": "scatter_add_clip_elementwise_out_of_bounds",
            "callable": lambda x, idx, upd: x.at[idx].add(upd, mode="clip"),
            "input_values": [
                np.zeros((5,), dtype=np.float32),
                np.array([-7, 9, 2], dtype=np.int32),
                np.array([1.0, 2.0, 4.0], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(
                ["Clip:3 -> Reshape:3x1 -> ScatterND:5"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class ScatterAddPlugin(PrimitiveLeafPlugin):
    """IR-first lowering for ``lax.scatter_add`` (element-wise variant)."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        lower_scatter(ctx, eqn, reduction="add")
