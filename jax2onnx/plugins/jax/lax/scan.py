# jax2onnx/plugins/jax/lax/scan.py

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir
from jax import lax
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx._compat import jax as jax_compat
from jax2onnx._compat.jax import DropVar, JaxprEqn
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    construct_and_call,
    register_native_primitive,
)
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._control_flow_utils import (
    LoopCallParameters,
    builder_cast,
    builder_identity,
    builder_loop,
    clone_input_for_subgraph,
    create_loop_header_inputs,
    lower_jaxpr_eqns,
    make_subgraph_context,
    relax_value_to_rank_only,
)
from jax2onnx.plugins.jax.lax._index_utils import (
    _const_i64,
    _lower_i64_vector,
    _scalar_i64,
    _shape_of,
)
from jax2onnx.plugins.jax.lax._slice_bounds import is_at_most


def scan_fn(x: Any) -> Any:
    def body(carry: Any, _: Any) -> tuple[Any, Any]:
        carry = carry + 1
        return carry, carry

    _, ys = lax.scan(body, x, None, length=5)
    return ys


def _scan_jit_no_xs() -> jax.Array:
    def simulate() -> Any:
        def step_fn(carry: Any, _: Any) -> tuple[Any, Any]:
            return carry + 1, carry * 2

        _, ys = lax.scan(step_fn, 0, xs=None, length=10)
        return ys

    return jax.jit(simulate)()


def _nested_scan_len_mismatch_f32() -> Any:
    xs_outer = jnp.arange(100, dtype=jnp.float32)

    def inner(carry: Any, x: Any) -> tuple[Any, Any]:
        x = x.astype(carry.dtype)
        _, ys = lax.scan(lambda c, _: (c + x, c + x), carry, xs=None, length=5)
        return carry + x, ys[-1]

    _, ys = lax.scan(inner, jnp.asarray(0.0, dtype=jnp.float32), xs_outer)
    return ys


def _nested_scan_len_mismatch_f64() -> Any:
    xs_outer = jnp.arange(100, dtype=jnp.float64)

    def inner(carry: Any, x: Any) -> tuple[Any, Any]:
        x = x.astype(carry.dtype)
        _, ys = lax.scan(lambda c, _: (c + x, c + x), carry, xs=None, length=5)
        return carry + x, ys[-1]

    _, ys = lax.scan(inner, jnp.asarray(0.0, dtype=jnp.float64), xs_outer)
    return ys


def _two_scans_diff_len_f32() -> tuple[Any, Any]:
    xs_small = jnp.asarray(np.arange(5, dtype=np.float32))
    xs_big = jnp.asarray(np.arange(100, dtype=np.float32))
    fill_small = jnp.asarray(np.full(xs_small.shape, 0.1, dtype=np.float32))
    fill_big = jnp.asarray(np.full(xs_big.shape, 0.1, dtype=np.float32))

    _, y1 = lax.scan(
        lambda c, xs: (c + xs[0] + xs[1], c), 0.0, xs=(xs_small, fill_small)
    )
    _, y2 = lax.scan(lambda c, xs: (c + xs[0] + xs[1], c), 0.0, xs=(xs_big, fill_big))
    return y1, y2


def _two_scans_diff_len_f64() -> tuple[Any, Any]:
    xs_small = jnp.asarray(np.arange(5, dtype=np.float64))
    xs_big = jnp.asarray(np.arange(100, dtype=np.float64))
    fill_small = jnp.asarray(np.full(xs_small.shape, 0.1, dtype=np.float64))
    fill_big = jnp.asarray(np.full(xs_big.shape, 0.1, dtype=np.float64))

    _, y1 = lax.scan(
        lambda c, xs: (c + xs[0] + xs[1], c), 0.0, xs=(xs_small, fill_small)
    )
    _, y2 = lax.scan(lambda c, xs: (c + xs[0] + xs[1], c), 0.0, xs=(xs_big, fill_big))
    return y1, y2


def _two_scans_len_mismatch_broadcast_f32() -> tuple[Any, Any]:
    xs_small = jnp.asarray(np.arange(5, dtype=np.float32))
    xs_big = jnp.asarray(np.arange(100, dtype=np.float32))
    fill = jnp.asarray(np.full(xs_big.shape, 0.1, dtype=np.float32))

    _, y1 = lax.scan(
        lambda c, xs: (c + xs[0] + xs[1], c),
        0.0,
        xs=(xs_small, jnp.broadcast_to(0.1, xs_small.shape)),
    )
    _, y2 = lax.scan(lambda c, xs: (c + xs[0] + xs[1], c), 0.0, xs=(xs_big, fill))
    return y1, y2


def _two_scans_len_mismatch_broadcast_f64() -> tuple[Any, Any]:
    xs_small = jnp.asarray(np.arange(5, dtype=np.float64))
    xs_big = jnp.asarray(np.arange(100, dtype=np.float64))
    fill = jnp.asarray(np.full(xs_big.shape, 0.1, dtype=np.float64))

    _, y1 = lax.scan(
        lambda c, xs: (c + xs[0] + xs[1], c),
        0.0,
        xs=(xs_small, jnp.broadcast_to(0.1, xs_small.shape)),
    )
    _, y2 = lax.scan(lambda c, xs: (c + xs[0] + xs[1], c), 0.0, xs=(xs_big, fill))
    return y1, y2


def _two_scans_diff_len_with_broadcast_f32() -> tuple[Any, Any]:
    xs_small = jnp.asarray(np.arange(5, dtype=np.float32))
    xs_big = jnp.asarray(np.arange(100, dtype=np.float32))

    _, y1 = lax.scan(
        lambda c, xs: (c + xs[0] + xs[1], c),
        0.0,
        xs=(xs_small, jnp.broadcast_to(0.1, xs_small.shape)),
    )
    _, y2 = lax.scan(
        lambda c, xs: (c + xs[0] + xs[1], c),
        0.0,
        xs=(xs_big, jnp.full_like(xs_big, 0.1)),
    )
    return y1, y2


def _scan_captured_scalar_f64() -> Any:
    dt = jnp.asarray(0.1, dtype=jnp.float64)
    return jax.lax.scan(
        lambda carry, _: (carry + dt, carry + dt),
        jnp.asarray(0.0, dtype=jnp.float64),
        xs=None,
        length=3,
    )[1]


def _scan_rank0_sequence_vectorized_f64() -> Any:
    xs_vec = jnp.arange(4, dtype=jnp.float64)
    return jax.lax.scan(
        lambda carry, xs: (carry + xs[0] + xs[1], carry),
        0.0,
        xs=(xs_vec, jnp.full(xs_vec.shape, 0.1, dtype=jnp.float64)),
    )[1]


def _scan_captured_vector_with_xs_f64(xs: Any) -> Any:
    dt = jnp.asarray([0.1, -0.2], dtype=jnp.float64)
    return jax.lax.scan(
        lambda carry, x: (carry + dt * x, carry + dt * x),
        jnp.zeros((2,), dtype=jnp.float64),
        xs,
    )[1]


def _scan_reverse_with_xs(xs: Any, ys: Any) -> Any:
    # The carry depends on visiting order, so a forward Loop would differ.
    return jax.lax.scan(
        lambda carry, xy: (carry * 0.5 + xy[0], (carry + xy[1], xy[0] - carry)),
        jnp.zeros(xs.shape[1:], dtype=xs.dtype),
        (xs, ys),
        reverse=True,
    )


def _scan_grad_loss(w: Any, xs: Any) -> Any:
    _, ys = jax.lax.scan(
        lambda carry, x: (jnp.tanh(carry * w + x), carry * x),
        jnp.zeros(w.shape, dtype=w.dtype),
        xs,
    )
    return jnp.sum(ys)


def _scan_grad(w: Any, xs: Any) -> Any:
    # The VJP of a scan is a reverse scan over the stacked residuals.
    return jax.grad(_scan_grad_loss, argnums=(0, 1))(w, xs)


def _scan_grad_dce_filtered(a: Any, w: Any, xs: Any) -> Any:
    # The outer gradient does not use the inner gradient for ``xs``, so
    # dead-code elimination filters the operands of the transposed scan.
    @jax.jit
    def block(a_in: Any) -> Any:
        g_w, _g_xs = jax.grad(_scan_grad_loss, argnums=(0, 1))(w, xs)
        return a_in * g_w

    return jax.grad(lambda a_in: jnp.sum(block(a_in)))(a)


@register_native_primitive(
    jaxpr_primitive=jax.lax.scan_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html",
    onnx=[
        {
            "component": "Loop",
            "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html",
        }
    ],
    since="0.5.1",
    context="primitives.lax",
    component="scan",
    testcases=[
        {
            "testcase": "scan_identity_slice_helper",
            "callable": lambda x: jax.lax.scan(
                lambda c, xt: (c, jnp.squeeze(xt[None, ...][0:1, :, :, :], axis=0)),
                jnp.zeros(x.shape[1:], dtype=x.dtype),
                x,
            )[1],
            "input_shapes": [(2, 3, 4, 5)],
            "post_check_onnx_graph": EG(
                ["Loop"],
                search_functions=True,
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scan_cumsum",
            "callable": lambda xs: jax.lax.scan(
                lambda c, x: (c + x, c + x),
                jnp.zeros((), dtype=xs.dtype),
                xs,
            )[1],
            "input_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                ["Loop"],
                search_functions=True,
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scan_carry_only",
            "callable": lambda xs: jax.lax.scan(
                lambda c, x: (c + x, c),
                jnp.zeros((), dtype=xs.dtype),
                xs,
            )[0],
            "input_shapes": [(3,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "Loop",
                        "inputs": {
                            0: {"const": 3.0},
                            1: {"const_bool": True},
                        },
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scan_multiple_sequences",
            "callable": lambda xs, ys: jax.lax.scan(
                lambda c, xy: (c + xy[0] * xy[1], c + xy[0]),
                jnp.zeros((), dtype=xs.dtype),
                (xs, ys),
            )[1],
            "input_shapes": [(4,), (4,)],
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_multiple_carry",
            "callable": lambda xs: jax.lax.scan(
                lambda carry, x: (
                    (carry[0] + x, carry[1] * x),
                    carry[0] + carry[1],
                ),
                (
                    jnp.zeros((), dtype=xs.dtype),
                    jnp.ones((), dtype=xs.dtype),
                ),
                xs,
            )[1],
            "input_shapes": [(3,)],
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_matrix_carry_multidim_xs",
            "callable": lambda init_carry, xs_seq: jax.lax.scan(
                lambda c_mat, x_slice: (c_mat + x_slice, jnp.sum(c_mat + x_slice)),
                init_carry,
                xs_seq,
            )[1],
            "input_shapes": [(3, 2), (5, 3, 2)],
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_unroll_reuses_loop",
            "callable": lambda xs: jax.lax.scan(
                lambda c, x: (c * 0.5 + x, c + x),
                jnp.zeros((), dtype=xs.dtype),
                xs,
                unroll=4,
            )[1],
            "input_values": [np.asarray([1.0, 2.0, -1.0, 3.0], dtype=np.float32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_no_xs",
            "callable": lambda x: jax.lax.scan(
                lambda carry, _: (carry + 1, carry), x, xs=None, length=5
            )[1],
            "input_shapes": [()],
            "input_dtypes": [jnp.float32],
            "expected_output_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_fn",
            "callable": scan_fn,
            "input_values": [np.array(0.0, dtype=np.float32)],
            "expected_output_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_jit_no_xs",
            "callable": _scan_jit_no_xs,
            "input_shapes": [],
            "expected_output_shapes": [(10,)],
            "expected_output_dtypes": [jnp.int32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_jit_no_xs_f64",
            "callable": _scan_jit_no_xs,
            "input_shapes": [],
            "expected_output_shapes": [(10,)],
            "expected_output_dtypes": [jnp.int64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_captured_scalar",
            "callable": construct_and_call(
                lambda: lambda dt=jnp.asarray(0.1, dtype=jnp.float32): (
                    jax.lax.scan(
                        lambda carry, _: (carry + dt, carry + dt),
                        jnp.asarray(0.0, dtype=jnp.float32),
                        xs=None,
                        length=3,
                    )[1]
                )
            ),
            "input_shapes": [],
            "expected_output_shapes": [(3,)],
            "expected_output_dtypes": [jnp.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_captured_scalar_f64",
            "callable": _scan_captured_scalar_f64,
            "input_shapes": [],
            "expected_output_shapes": [(3,)],
            "expected_output_dtypes": [jnp.float64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_rank0_sequence_vectorized",
            "callable": construct_and_call(
                lambda: lambda xs_vec=jnp.arange(4, dtype=jnp.float32): jax.lax.scan(
                    lambda carry, xs: (carry + xs[0] + xs[1], carry),
                    0.0,
                    xs=(xs_vec, jnp.full(xs_vec.shape, 0.1, dtype=jnp.float32)),
                )[1]
            ),
            "input_shapes": [],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [jnp.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_rank0_sequence_vectorized_f64",
            "callable": _scan_rank0_sequence_vectorized_f64,
            "input_shapes": [],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [jnp.float64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_two_diff_lengths",
            "callable": _two_scans_diff_len_f32,
            "input_shapes": [],
            "expected_output_shapes": [
                (5,),
                (100,),
            ],
            "expected_output_dtypes": [jnp.float32, jnp.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                [
                    "Loop",
                    "Loop",
                ],
                no_unused_inputs=True,
            ),
            "check_onnx_load": True,
        },
        {
            "testcase": "scan_two_diff_lengths_f64",
            "callable": _two_scans_diff_len_f64,
            "input_shapes": [],
            "expected_output_shapes": [
                (5,),
                (100,),
            ],
            "expected_output_dtypes": [jnp.float64, jnp.float64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                [
                    "Loop",
                    "Loop",
                ],
                no_unused_inputs=True,
            ),
            "check_onnx_load": True,
        },
        {
            "testcase": "scan_two_diff_lengths_broadcast",
            "callable": _two_scans_len_mismatch_broadcast_f32,
            "input_shapes": [],
            "expected_output_shapes": [
                (5,),
                (100,),
            ],
            "expected_output_dtypes": [jnp.float32, jnp.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                [
                    "Loop",
                    "Loop",
                ],
                no_unused_inputs=True,
            ),
            "check_onnx_load": True,
        },
        {
            "testcase": "scan_two_diff_lengths_broadcast_f64",
            "callable": _two_scans_len_mismatch_broadcast_f64,
            "input_shapes": [],
            "expected_output_shapes": [
                (5,),
                (100,),
            ],
            "expected_output_dtypes": [jnp.float64, jnp.float64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                [
                    "Loop",
                    "Loop",
                ],
                no_unused_inputs=True,
            ),
            "check_onnx_load": True,
        },
        {
            "testcase": "scan_two_diff_lengths_with_broadcast",
            "callable": _two_scans_diff_len_with_broadcast_f32,
            "input_shapes": [],
            "expected_output_shapes": [
                (5,),
                (100,),
            ],
            "expected_output_dtypes": [jnp.float32, jnp.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                [
                    "Loop",
                    "Loop",
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scan_nested_len_mismatch",
            "callable": _nested_scan_len_mismatch_f32,
            "input_shapes": [],
            "expected_output_shapes": [(100,)],
            "expected_output_dtypes": [jnp.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Range -> Loop"],
                no_unused_inputs=True,
            ),
            "check_onnx_load": True,
        },
        {
            "testcase": "scan_nested_len_mismatch_f64",
            "callable": _nested_scan_len_mismatch_f64,
            "input_shapes": [],
            "expected_output_shapes": [(100,)],
            "expected_output_dtypes": [jnp.float64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["Range -> Loop"],
                no_unused_inputs=True,
            ),
            "check_onnx_load": True,
        },
        {
            "testcase": "scan_captured_scalar_with_xs",
            "callable": construct_and_call(
                lambda: lambda xs, dt=jnp.asarray(0.1, dtype=jnp.float32): (
                    jax.lax.scan(
                        lambda carry, x: (carry + dt * x, carry + dt * x),
                        jnp.asarray(0.0, dtype=jnp.float32),
                        xs,
                    )[1]
                )
            ),
            "input_shapes": [(8,)],
            "expected_output_shapes": [(8,)],
            "expected_output_dtypes": [jnp.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
            "check_onnx_load": True,
        },
        {
            "testcase": "scan_captured_vector_with_xs_f64",
            "callable": _scan_captured_vector_with_xs_f64,
            "input_shapes": [(5, 2)],
            "expected_output_shapes": [(5, 2)],
            "expected_output_dtypes": [jnp.float64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["Loop"], search_functions=True, no_unused_inputs=True
            ),
            "check_onnx_load": True,
        },
        {
            "testcase": "scan_reverse_with_xs",
            "callable": _scan_reverse_with_xs,
            "input_shapes": [(5, 3), (5, 3)],
            "expected_output_shapes": [
                (3,),
                (5, 3),
                (5, 3),
            ],
            "post_check_onnx_graph": EG(
                ["Loop -> Slice"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_reverse_dynamic_length",
            "callable": lambda xs: jax.lax.scan(
                lambda carry, x: (carry * 0.5 + x, carry + x),
                jnp.zeros(xs.shape[1:], dtype=xs.dtype),
                xs,
                reverse=True,
            ),
            "input_shapes": [("B", 2)],
            "run_only_dynamic": True,
            # The flipped ys keep the symbolic trip axis of xs.
            "expected_output_shapes": [(2,), ("B", 2)],
            "post_check_onnx_graph": EG(
                ["Loop -> Slice"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_reverse_no_xs",
            "callable": lambda x: jax.lax.scan(
                lambda carry, _: (carry * 0.5 + 1, carry),
                x,
                xs=None,
                length=4,
                reverse=True,
            ),
            "input_shapes": [(3,)],
            "expected_output_shapes": [(3,), (4, 3)],
            "post_check_onnx_graph": EG(
                ["Loop -> Slice"], search_functions=True, no_unused_inputs=True
            ),
        },
        {
            "testcase": "scan_reverse_length_zero",
            "callable": lambda carry, xs: jax.lax.scan(
                lambda carry, x: (carry + x, carry * x), carry, xs, reverse=True
            ),
            "input_shapes": [(2,), (0, 2)],
            "expected_output_shapes": [(2,), (0, 2)],
            "post_check_onnx_graph": lambda model: (
                "Loop" not in {node.op_type for node in model.graph.node}
            ),
        },
        {
            "testcase": "scan_other_elements",
            "callable": lambda x: jax.lax.scan(
                lambda carry, x: (carry + x, carry * x), x[0], x[1:]
            ),
            "input_shapes": [("T", "B")],
            "run_only_dynamic": True,
            "post_check_onnx_graph": EG(
                ["Slice -> Shape:2 -> Gather -> Loop:B", "Loop -> Reshape"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "scan_grad",
            "callable": _scan_grad,
            "input_shapes": [(4,), (3, 4)],
            "expected_output_shapes": [(4,), (3, 4)],
            "post_check_onnx_graph": EG(
                [("Loop -> Slice", {"counts": {"Loop": 2, "Slice": 1}})],
                search_functions=True,
            ),
        },
        {
            "testcase": "scan_grad_dce_filtered",
            "callable": _scan_grad_dce_filtered,
            "input_shapes": [(4,), (4,), (3, 4)],
            "expected_output_shapes": [(4,)],
            "post_check_onnx_graph": EG(["Loop"], search_functions=True),
        },
    ],
)
class ScanPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.scan`` to ``Loop``.

    The state of the ``Loop`` holds the captured values, the carry and the scanned
    arrays, in this order. Each step reads its elements of the arrays with ``Gather``.
    A reverse scan reads ``xs[-1 - k]`` in step ``k`` and flips the stacked results.
    """

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        body = eqn.params["jaxpr"].jaxpr
        num_consts, num_carry, num_scan = jax_compat.scan_arity(
            eqn.params, len(body.invars)
        )
        num_state = num_consts + num_carry
        length = eqn.params["length"]
        reverse = eqn.params["reverse"]
        if isinstance(length, int) and length == 0:
            lower_decomposition(
                ctx,
                eqn,
                lambda *operands: [
                    *operands[num_consts:num_state],
                    *(
                        jnp.zeros(var.aval.shape, var.aval.dtype)
                        for var in eqn.outvars[num_carry:]
                    ),
                ],
            )
            return
        carry_results, stacked_results = (
            eqn.outvars[:num_carry],
            eqn.outvars[num_carry:],
        )
        operands = [
            _with_dtype_of(ctx, ctx.require_value_for_var(var), var)
            for var in eqn.invars
        ]

        body_ctx = make_subgraph_context(ctx, prefix="scan_loop")
        call_parameters = LoopCallParameters(ctx, body_ctx)
        body_ctx.bind_captured_arrays(body.constvars, eqn.params["jaxpr"].consts)
        step, condition = create_loop_header_inputs(body_ctx)

        state = []
        for index, var in enumerate(body.invars[:num_state]):
            value = body_ctx.add_input_for_invar(var, index + 2)
            if index < num_consts:
                body_ctx.name_capture(value, operands[index], ctx)
            else:
                value.name = body_ctx.fresh_name("carry")
            _forget_sizes(value)
            state.append(value)
        arrays = [
            clone_input_for_subgraph(body_ctx, value, name_hint="xs")
            for value in operands[num_state:]
        ]
        if reverse and arrays:
            # A negative index needs no length, which can be symbolic.
            step = _emit(
                body_ctx, "Sub", [_scalar_i64(body_ctx, -1, "last"), step], (), "step"
            )
        for var, array in zip(body.invars[num_state:], arrays, strict=True):
            element = _emit(
                body_ctx, "Gather", [array, step], var.aval.shape, "x", axis=0
            )
            body_ctx.bind_value_for_var(var, element)

        lower_jaxpr_eqns(body_ctx, body, source="scan")

        results = [
            _with_dtype_of(body_ctx, body_ctx.require_value_for_var(var), var)
            for var in body.outvars
        ]
        for value in results[:num_carry]:
            _forget_sizes(value)
        for value, var in zip(
            results[num_carry:], body.outvars[num_carry:], strict=True
        ):
            # Without a step, ONNX Runtime takes the shape of the result from here.
            sizes = [size if isinstance(size, int) else None for size in var.aval.shape]
            value.shape = ir.Shape(sizes)
        unchanged = [
            builder_identity(body_ctx, value, name_hint=hint)
            for hint, values in (
                ("loop_cond_out", [condition]),
                ("loop_const_out", state[:num_consts]),
                ("loop_seq_out", arrays),
            )
            for value in values
        ]
        body_ctx.builder.outputs = call_parameters.body_outputs(
            [
                *unchanged[: 1 + num_consts],
                *results[:num_carry],
                *unchanged[1 + num_consts :],
                *results[num_carry:],
            ]
        )

        outputs = builder_loop(
            ctx,
            *call_parameters.loop_inputs(
                [
                    _trip_count(ctx, length, operands[num_state:]),
                    ctx.builder.add_initializer_from_array(
                        name=ctx.fresh_name("scan_cond_init"), array=np.asarray(True)
                    ),
                    *operands,
                ]
            ),
            body=_body_graph(ctx, body_ctx),
            output_names=call_parameters.output_names(
                [
                    *(ctx.fresh_name("loop_const_unused") for _ in range(num_consts)),
                    *(_result_name(ctx, var) for var in carry_results),
                    *(ctx.fresh_name("loop_seq_unused") for _ in range(num_scan)),
                    *(_result_name(ctx, var) for var in stacked_results),
                ]
            ),
        )
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        outputs = call_parameters.original_results(outputs)
        for value, operand in zip(
            [*outputs[:num_consts], *outputs[num_state : num_state + num_scan]],
            [*operands[:num_consts], *operands[num_state:]],
            strict=True,
        ):
            value.type, value.shape = operand.type, operand.shape
        for var, value in zip(
            carry_results, outputs[num_consts:num_state], strict=True
        ):
            _declare(ctx, value, var)
            if not isinstance(var, DropVar):
                ctx.bind_value_for_var(var, value)
        for var, value in zip(
            stacked_results, outputs[num_state + num_scan :], strict=True
        ):
            _declare(ctx, value, var)
            if not isinstance(var, DropVar):
                value = _finish_stacked_result(
                    ctx, value, var.aval.shape, length, reverse=reverse
                )
                ctx.bind_value_for_var(var, value)


def _emit(
    ctx: LoweringContextProtocol,
    op_type: str,
    inputs: list[ir.Value],
    shape: Sequence[Any],
    name: str,
    **attributes: Any,
) -> ir.Value:
    """Add a node whose result has the type of its first input."""
    result = getattr(ctx.builder, op_type)(
        *inputs, _outputs=[ctx.fresh_name(name)], **attributes
    )
    result.type = inputs[0].type
    _stamp_type_and_shape(result, tuple(shape))
    _ensure_value_metadata(ctx, result)
    return cast(ir.Value, result)


def _with_dtype_of(ctx: LoweringContextProtocol, value: ir.Value, var: Any) -> ir.Value:
    dtype = numpy_dtype_to_ir(np.dtype(var.aval.dtype))
    if value.dtype is None or value.dtype == dtype:
        return value
    return builder_cast(ctx, value, dtype, name_hint="scan_dtype_fix")


def _forget_sizes(value: ir.Value) -> None:
    """Declare only the number of axes for a value that changes between steps."""
    relax_value_to_rank_only(value)


def _trip_count(
    ctx: LoweringContextProtocol, length: Any, arrays: list[ir.Value]
) -> ir.Value:
    if isinstance(length, (int, np.integer)):
        return _scalar_i64(ctx, int(length), "scan_trip_count")
    # JAX accepts a symbolic length only as the size of a scanned array.
    sizes = _shape_of(ctx, arrays[0], "scan_sizes")
    first = _const_i64(ctx, 0, "scan_axis")
    return _emit(ctx, "Gather", [sizes, first], (), "scan_trip_count")


def _body_graph(ctx: LoweringContextProtocol, body_ctx: Any) -> ir.Graph:
    graph: ir.Graph = body_ctx.builder.graph.clone(allow_outer_scope_values=True)
    graph.name = ctx.fresh_name("scan_loop_body")
    graph.opset_imports.setdefault("", getattr(ctx.builder, "opset", 21))
    return graph


def _result_name(ctx: LoweringContextProtocol, var: Any) -> str:
    if isinstance(var, DropVar):
        return ctx.fresh_name("loop_state_unused")
    name = ctx.get_value_for_var(var, name_hint=ctx.fresh_name("loop_out")).name
    return name or ctx.fresh_name("loop_out")


def _declare(ctx: LoweringContextProtocol, value: ir.Value, var: Any) -> None:
    value.type = ir.TensorType(numpy_dtype_to_ir(np.dtype(var.aval.dtype)))
    _stamp_type_and_shape(value, var.aval.shape)
    _ensure_value_metadata(ctx, value)


def _finish_stacked_result(
    ctx: LoweringContextProtocol,
    value: ir.Value,
    shape: tuple[Any, ...],
    length: Any,
    *,
    reverse: bool,
) -> ir.Value:
    if reverse:
        end = np.iinfo(np.int64).min
        bounds = [
            _const_i64(ctx, [number], f"scan_rev_{name}")
            for name, number in (
                ("starts", -1),
                ("ends", end),
                ("axes", 0),
                ("steps", -1),
            )
        ]
        value = _emit(ctx, "Slice", [value, *bounds], shape, "scan_rev_out")
    if is_at_most(1, length) or all(isinstance(size, int) for size in shape[1:]):
        return value
    # Without a step, ONNX Runtime cannot know a symbolic size and returns zero.
    value.shape = ir.Shape([None] * len(shape))
    target = _lower_i64_vector(ctx, shape, "scan_result_shape")
    return _emit(ctx, "Reshape", [value, target], shape, "scan_result")
