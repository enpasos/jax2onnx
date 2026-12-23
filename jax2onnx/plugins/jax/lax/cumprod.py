# jax2onnx/plugins/jax/lax/cumprod.py

from __future__ import annotations

from typing import Any, Final, cast

import jax
import numpy as np
import onnx_ir as ir
from jax import lax

from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._index_utils import _const_i64
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)

# ONNX introduced CumProd in opset 26.
CUMPROD_MIN_OPSET: Final[int] = 26


def running_product(x: jax.Array, *, axis: int, reverse: bool = False) -> jax.Array:
    """Compute ``lax.cumprod`` in a loop, for opsets without CumProd."""
    order = (axis, *(i for i in range(x.ndim) if i != axis))
    entries = lax.transpose(x, order)

    def step(total: jax.Array, entry: jax.Array) -> tuple[jax.Array, jax.Array]:
        total = lax.mul(total, entry)
        return total, total

    start = lax.full(entries.shape[1:], 1, x.dtype)
    _, products = lax.scan(step, start, entries, reverse=reverse)
    return lax.transpose(products, tuple(order.index(i) for i in range(x.ndim)))


@register_native_primitive(
    jaxpr_primitive=jax.lax.cumprod_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.cumprod.html",
    onnx=[
        {
            "component": "CumProd",
            "doc": "https://onnx.ai/onnx/operators/onnx__CumProd.html",
        },
        {
            "component": "Loop",
            "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="cumprod",
    testcases=[
        {
            "testcase": "cumprod_loop_below_opset26",
            "callable": lambda x: jax.lax.cumprod(x, axis=1),
            "input_values": [
                np.asarray([[1.5, -2.0, 0.5], [3.0, 0.25, 4.0]], dtype=np.float32)
            ],
            "expected_output_shapes": [(2, 3)],
            "post_check_onnx_graph": EG(["Loop"], must_absent=["CumProd"]),
        },
        {
            "testcase": "cumprod_i32_axis2",
            "callable": lambda x: jax.lax.cumprod(x, axis=2),
            "input_shapes": [(2, 3, 4)],
            "input_dtypes": [np.int32],
            "opset_version": CUMPROD_MIN_OPSET,
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "CumProd:2x3x4",
                        "inputs": {1: {"const": 2.0}},
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "cumprod_f32_axism1_reverse",
            "callable": lambda x: jax.lax.cumprod(x, axis=x.ndim - 1, reverse=True),
            "input_shapes": [(1, 2, 3, 4)],
            "input_dtypes": [np.float32],
            "opset_version": CUMPROD_MIN_OPSET,
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "CumProd:1x2x3x4",
                        "inputs": {1: {"const": 3.0}},
                    }
                ],
                no_unused_inputs=True,
            ),
        },
    ],
)
class CumProdPlugin(PrimitiveLeafPlugin):
    """IR-only lowering of ``lax.cumprod`` via ONNX ``CumProd``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        operand_var = eqn.invars[0]
        if ctx.opset < CUMPROD_MIN_OPSET:
            lower_decomposition(
                ctx,
                eqn,
                running_product,
                axis=int(eqn.params["axis"]) % operand_var.aval.ndim,
                reverse=bool(eqn.params["reverse"]),
            )
            return

        out_var = eqn.outvars[0]

        params = getattr(eqn, "params", {})
        axis_param = int(params.get("axis", 0))
        reverse = bool(params.get("reverse", False))

        operand_val = ctx.get_value_for_var(
            operand_var, name_hint=ctx.fresh_name("cumprod_in")
        )
        out_spec = ctx.get_value_for_var(
            out_var, name_hint=ctx.fresh_name("cumprod_out")
        )

        operand_shape = tuple(getattr(operand_var.aval, "shape", ()))
        rank = len(operand_shape)
        axis = axis_param % rank if rank > 0 and axis_param < 0 else axis_param

        axis_const = _const_i64(ctx, np.asarray(axis, dtype=np.int64), "cumprod_axis")

        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name("CumProd")
        result = cast(
            ir.Value,
            ctx.builder.CumProd(
                operand_val,
                axis_const,
                exclusive=0,
                reverse=1 if reverse else 0,
                _outputs=[desired_name],
            ),
        )

        out_shape = tuple(getattr(out_var.aval, "shape", ()))
        out_dtype_enum = numpy_dtype_to_ir(out_var.aval.dtype)
        result.type = ir.TensorType(out_dtype_enum)
        _stamp_type_and_shape(result, out_shape)
        _ensure_value_metadata(ctx, result)
        ctx.bind_value_for_var(out_var, result)
