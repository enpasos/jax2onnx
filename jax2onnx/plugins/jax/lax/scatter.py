# jax2onnx/plugins/jax/lax/scatter.py

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._known_positions import updates_every_position_once
from jax2onnx.plugins.jax.lax._reducers import elementwise
from jax2onnx.plugins.jax.lax.scatter_utils import lower_scatter
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _invert_permutation(perm: jax.Array) -> jax.Array:
    positions = jnp.arange(perm.shape[0], dtype=perm.dtype)
    return jnp.zeros_like(perm).at[perm].set(positions, unique_indices=True)


def _function_of(eqn: Any) -> dict[str, Any]:
    jaxpr = eqn.params["update_jaxpr"]
    old, unused = jaxpr.invars
    if unused in jaxpr.outvars or any(unused in inner.invars for inner in jaxpr.eqns):
        raise NotImplementedError("A scatter operation with a function of two values")
    function = elementwise(jaxpr, eqn.params["update_consts"])
    return {
        "function": lambda x: function(x, x)[0],
        "numbers": eqn.params["dimension_numbers"],
        "mode": eqn.params["mode"],
    }


def _apply_to_windows(
    operand: jax.Array,
    indices: jax.Array,
    updates: jax.Array,
    *,
    function: Callable[[jax.Array], jax.Array],
    numbers: jax.lax.ScatterDimensionNumbers,
    mode: Any,
) -> jax.Array:
    removed = {*numbers.inserted_window_dims, *numbers.operand_batching_dims}
    window = iter(updates.shape[axis] for axis in numbers.update_window_dims)
    windows = jax.lax.gather(
        operand,
        indices,
        jax.lax.GatherDimensionNumbers(
            offset_dims=numbers.update_window_dims,
            collapsed_slice_dims=numbers.inserted_window_dims,
            start_index_map=numbers.scatter_dims_to_operand_dims,
            operand_batching_dims=numbers.operand_batching_dims,
            start_indices_batching_dims=numbers.scatter_indices_batching_dims,
        ),
        [1 if axis in removed else next(window) for axis in range(operand.ndim)],
        mode=mode,
    )
    return jax.lax.scatter(operand, indices, function(windows), numbers, mode=mode)


def _apply_repeatedly(
    operand: jax.Array,
    indices: jax.Array,
    updates: jax.Array,
    *,
    function: Callable[[jax.Array], jax.Array],
    numbers: jax.lax.ScatterDimensionNumbers,
    mode: Any,
) -> jax.Array:
    """Apply ``function`` to a position as often as ``indices`` name it."""
    counts = jax.lax.scatter_add(
        jnp.zeros(operand.shape, jnp.int32),
        indices,
        jnp.ones(updates.shape, jnp.int32),
        numbers,
        mode=mode,
    )

    def apply_once(state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        values, counts = state
        return jnp.where(counts > 0, function(values), values), counts - 1

    result: jax.Array
    result, _ = jax.lax.while_loop(
        lambda state: jnp.any(state[1] > 0), apply_once, (operand, counts)
    )
    return result


@register_native_primitive(
    jaxpr_primitive=jax.lax.scatter_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.scatter.html",
    onnx=[
        {
            "component": "Scatter",
            "doc": "https://onnx.ai/onnx/operators/onnx__Scatter.html",
        },
        {
            "component": "ScatterElements",
            "doc": "https://onnx.ai/onnx/operators/onnx__ScatterElements.html",
        },
        {
            "component": "ScatterND",
            "doc": "https://onnx.ai/onnx/operators/onnx__ScatterND.html",
        },
        {
            "component": "NonZero",
            "doc": "https://onnx.ai/onnx/operators/onnx__NonZero.html",
        },
    ],
    since="0.4.4",
    context="primitives.lax",
    component="scatter",
    testcases=[
        {
            "testcase": "scatter_set_axis0",
            "callable": lambda x: x.at[0].set(jnp.array(-100.0, dtype=x.dtype)),
            "input_shapes": [(1, 1)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "ScatterND",
                        "inputs": {2: {"const": -100.0}},
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_set_middle",
            "callable": lambda x: x.at[1].set(jnp.array(42.0, dtype=x.dtype)),
            "input_shapes": [(3,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "ScatterND",
                        "inputs": {2: {"const": 42.0}},
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_set_single",
            "callable": lambda x: x.at[0].set(jnp.array(-1.0, dtype=x.dtype)),
            "input_shapes": [(4,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "ScatterND",
                        "inputs": {2: {"const": -1.0}},
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_set_vector",
            "callable": lambda x: x.at[jnp.array([1, 3], dtype=jnp.int32)].set(
                jnp.array([10.0, 20.0], dtype=x.dtype)
            ),
            "input_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                ["ScatterND"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_elements_set_vector_promise_in_bounds",
            "callable": lambda operand, indices, updates: jax.lax.scatter(
                operand,
                indices,
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(),
                    inserted_window_dims=(0,),
                    scatter_dims_to_operand_dims=(0,),
                ),
                mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS,
            ),
            "input_values": [
                np.zeros((5,), dtype=np.float32),
                np.array([[1], [3]], dtype=np.int32),
                np.array([10.0, 20.0], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(
                ["Cast:2x1 -> ScatterND:5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_correct_axis_determination",
            "callable": lambda op, idx, upd_scalar_batch: jax.lax.scatter(
                op,
                idx,
                jnp.reshape(upd_scalar_batch, idx.shape[:-1]),
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(),
                    inserted_window_dims=(0,),
                    scatter_dims_to_operand_dims=(0,),
                ),
            ),
            "input_shapes": [(5,), (1, 1, 1, 1), (1,)],
            "input_dtypes": [jnp.float32, jnp.int32, jnp.float32],
            "post_check_onnx_graph": EG(
                ["ScatterND"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_updates_slice_needed_axis0",
            "callable": lambda op, idx, upd_scalar_batch: jax.lax.scatter(
                op,
                idx,
                jnp.reshape(upd_scalar_batch, idx.shape[:-1]),
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(),
                    inserted_window_dims=(0,),
                    scatter_dims_to_operand_dims=(0,),
                ),
            ),
            "input_shapes": [(5,), (1, 1, 1, 1), (1,)],
            "input_dtypes": [jnp.float32, jnp.int32, jnp.float32],
            "post_check_onnx_graph": EG(
                ["ScatterND"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_from_user_warning_shapes_valid_jax",
            "callable": lambda operand, indices, updates_sliced_scalar_batch: jax.lax.scatter(
                operand,
                indices,
                jnp.reshape(updates_sliced_scalar_batch, indices.shape[:-1]),
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(),
                    inserted_window_dims=(0,),
                    scatter_dims_to_operand_dims=(0,),
                ),
            ),
            "input_shapes": [(5,), (1, 1, 1, 1), (1,)],
            "input_dtypes": [jnp.float32, jnp.int32, jnp.float32],
            "post_check_onnx_graph": EG(
                ["ScatterND"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_user_error_scenario_precise",
            "callable": lambda operand, indices, updates: jax.lax.scatter(
                operand,
                indices,
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1, 2, 3),
                    inserted_window_dims=(0,),
                    scatter_dims_to_operand_dims=(0,),
                ),
                mode=jax.lax.GatherScatterMode.FILL_OR_DROP,
                unique_indices=False,
                indices_are_sorted=False,
            ),
            "input_shapes": [(5, 201, 1, 1), (2, 1), (2, 201, 1, 1)],
            "input_dtypes": [jnp.float32, jnp.int32, jnp.float32],
            "post_check_onnx_graph": EG(
                ["ScatterND"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scatter_window_update_f64",
            "callable": lambda operand, indices, updates: jax.lax.scatter(
                operand=operand,
                scatter_indices=indices,
                updates=updates,
                dimension_numbers=jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1, 2, 3, 4),
                    inserted_window_dims=(),
                    scatter_dims_to_operand_dims=(1, 2),
                ),
                indices_are_sorted=True,
                unique_indices=True,
                mode=jax.lax.GatherScatterMode.FILL_OR_DROP,
            ),
            "input_values": [
                np.zeros((5, 266, 266, 1), dtype=np.float64),
                np.array([[10, 10]], dtype=np.int32),
                np.ones((1, 5, 256, 256, 1), dtype=np.float64),
            ],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(["ScatterND"], no_unused_inputs=True),
        },
        {
            "testcase": "scatter_window_update_depth3_shapes_ok",
            "callable": lambda operand, indices, updates: jax.lax.scatter(
                operand=operand,
                scatter_indices=indices,
                updates=updates,
                dimension_numbers=jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1, 2, 3, 4),
                    inserted_window_dims=(),
                    scatter_dims_to_operand_dims=(1, 2),
                ),
                indices_are_sorted=True,
                unique_indices=True,
                mode=jax.lax.GatherScatterMode.FILL_OR_DROP,
            ),
            "input_values": [
                np.zeros((5, 266, 266, 1), dtype=np.float64),
                np.array([[10, 10]], dtype=np.int32),
                np.ones((1, 5, 256, 256, 1), dtype=np.float64),
            ],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(["ScatterND"], no_unused_inputs=True),
        },
        {
            "testcase": "scatter_static_slice_set_f64",
            "callable": lambda operand, indices, updates: operand.at[
                :, 5:261, 5:261, :
            ].set(updates),
            "input_values": [
                np.zeros((5, 266, 266, 1), dtype=np.float64),
                np.array([[5, 5]], dtype=np.int32),
                np.ones((5, 256, 256, 1), dtype=np.float64),
            ],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                [
                    "Slice:5x256x266x1 -> Slice:5x256x5x1 -> Concat:5x256x266x1 "
                    "-> Concat:5x266x266x1"
                ],
                must_absent=["ScatterND"],
            ),
        },
        {
            "testcase": "scatter_depth2_fp64_type_mismatch",
            "callable": lambda: jax.lax.scatter(
                jnp.zeros((2, 3, 4, 5), dtype=jnp.float64),
                jnp.array([[1]], dtype=jnp.int32),
                jnp.ones((1, 2, 3, 4, 5), dtype=jnp.float64),
                dimension_numbers=jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1, 2, 3, 4),
                    inserted_window_dims=(),
                    scatter_dims_to_operand_dims=(1,),
                ),
            ),
            "input_shapes": [],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["ConstantOfShape:2x3x4x5"], must_absent=["ScatterND"]
            ),
        },
        {
            "testcase": "scatter_clip_2d_window_at_edge",
            "callable": lambda: jax.lax.scatter(
                jnp.array(np.arange(5, dtype=np.float32).reshape(1, 5)),
                jnp.array([[4]], dtype=jnp.int32),
                jnp.array([[[9.0, 8.0]]], dtype=jnp.float32),
                dimension_numbers=jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1, 2),
                    inserted_window_dims=(),
                    scatter_dims_to_operand_dims=(1,),
                ),
                mode=jax.lax.GatherScatterMode.CLIP,
            ),
            "input_shapes": [],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Reshape:1x2 -> Concat:1x5"], no_unused_inputs=True
            ),
        },
        {
            "testcase": "scatter_simple_2d_window_out_of_bounds",
            "callable": lambda: jax.lax.scatter(
                jnp.zeros((5, 5), dtype=jnp.float32),
                jnp.array([[4]], dtype=jnp.int32),
                jnp.ones((1, 5, 2), dtype=jnp.float32),
                dimension_numbers=jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1, 2),
                    inserted_window_dims=(),
                    scatter_dims_to_operand_dims=(1,),
                ),
            ),
            "input_shapes": [],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["ConstantOfShape:5x5"], must_absent=["ScatterND"]
            ),
        },
        {
            "testcase": "scatter_depth2_mixed_dtypes_fp_mismatch_f64",
            "callable": lambda: jax.lax.scatter(
                jnp.zeros((2, 3, 4, 5), dtype=jnp.float64),
                jnp.array([[0, 1], [1, 2]], dtype=jnp.int32),
                jnp.ones((2, 4, 5), dtype=jnp.float64),
                dimension_numbers=jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1, 2),
                    inserted_window_dims=(0, 1),
                    scatter_dims_to_operand_dims=(0, 1),
                ),
            ),
            "input_shapes": [],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(["ScatterND"], no_unused_inputs=True),
        },
        {
            "testcase": "scatter_depth2_mixed_dtypes_fp_mismatch",
            "callable": lambda: jax.lax.scatter(
                jnp.zeros((2, 3, 4, 5), dtype=jnp.float64),
                jnp.array([[0, 1], [1, 2]], dtype=jnp.int32),
                jnp.ones((2, 4, 5), dtype=jnp.float32),
                dimension_numbers=jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1, 2),
                    inserted_window_dims=(0, 1),
                    scatter_dims_to_operand_dims=(0, 1),
                ),
            ),
            "input_shapes": [],
            "run_only_f32_variant": True,
            # not an option: "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(["ScatterND"], no_unused_inputs=True),
        },
        {
            # vmap adds operand/indices batching dims to the scatter.
            "testcase": "scatter_vmap_batching_dims",
            "callable": lambda perm: jax.vmap(_invert_permutation)(perm),
            "input_values": [
                np.array(
                    [[3, 0, 4, 1, 2], [1, 2, 0, 4, 3]],
                    dtype=np.int32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Pad:3x6 -> ScatterND:3x6 -> Slice:2x5"], no_unused_inputs=True
            ),
        },
        {
            # Each column of updates is one window: rows 1 and 2 must become
            # [1, 3, 5] and [2, 4, 6], not [1, 2, 3] and [4, 5, 6].
            "testcase": "scatter_leading_update_window_dim",
            "callable": lambda operand, updates: jax.lax.scatter(
                operand,
                jnp.array([[1], [2]], dtype=jnp.int32),
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(0,),
                    inserted_window_dims=(0,),
                    scatter_dims_to_operand_dims=(0,),
                ),
            ),
            "input_values": [
                np.zeros((4, 3), dtype=np.float32),
                np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(
                ["Transpose:2x3 -> ScatterND:4x3"],
                no_unused_inputs=True,
            ),
        },
        {
            # CLIP clamps out-of-range rows -2 and 7 to the first and last row.
            "testcase": "scatter_clip_rows_out_of_bounds",
            "callable": lambda operand, updates: jax.lax.scatter(
                operand,
                jnp.array([[-2], [7]], dtype=jnp.int32),
                updates,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1,),
                    inserted_window_dims=(0,),
                    scatter_dims_to_operand_dims=(0,),
                ),
                mode=jax.lax.GatherScatterMode.CLIP,
            ),
            "input_values": [
                np.zeros((4, 3), dtype=np.float32),
                np.arange(1, 7, dtype=np.float32).reshape(2, 3),
            ],
            "post_check_onnx_graph": EG(
                ["ScatterND:4x3"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class ScatterPlugin(PrimitiveLeafPlugin):
    """IR-first lowering for ``lax.scatter`` (element-wise variant)."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        # ``x.at[indices].apply(function)`` has a function instead of new values.
        if eqn.params["update_jaxpr"] is None:
            lower_scatter(ctx, eqn, reduction="none")
        elif updates_every_position_once(ctx, eqn):
            lower_decomposition(ctx, eqn, _apply_to_windows, **_function_of(eqn))
        else:
            lower_decomposition(ctx, eqn, _apply_repeatedly, **_function_of(eqn))
