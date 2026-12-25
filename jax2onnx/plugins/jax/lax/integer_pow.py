# jax2onnx/plugins/jax/lax/integer_pow.py

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir

from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._complex_forms import power_by_multiplication
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.integer_pow_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.integer_pow.html",
    onnx=[
        {
            "component": "Pow",
            "doc": "https://onnx.ai/onnx/operators/onnx__Pow.html",
        },
        {
            "component": "Mul",
            "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html",
        },
        {
            "component": "Reciprocal",
            "doc": "https://onnx.ai/onnx/operators/onnx__Reciprocal.html",
        },
    ],
    since="0.2.0",
    context="primitives.lax",
    component="integer_pow",
    testcases=[
        {
            "testcase": "integer_pow",
            "callable": lambda x: jax.lax.integer_pow(x, 2),
            "input_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {1: {"const": 2.0}},
                        "path": "Pow:5",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "integer_pow_of_integers",
            "callable": lambda x: jax.lax.integer_pow(x, 7),
            "input_values": [np.array([-70_000, 0, 3, 46_341], dtype=np.int32)],
            "post_check_onnx_graph": EG(
                [("Mul:4 -> Mul:4 -> Mul:4", {"counts": {"Mul": 4}})],
                must_absent=["Pow"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "integer_pow_reciprocal",
            "callable": lambda x: jax.lax.integer_pow(x, -1),
            "input_values": [np.array([1.0, 2.0, 4.0], dtype=np.float32)],
            "post_check_onnx_graph": EG(
                ["Reciprocal:3"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class IntegerPowPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.integer_pow`` to ONNX ``Pow`` with constant exponent.

    Integers are multiplied: ``Pow`` does not wrap them on overflow, and ONNX
    does not define it for INT8, INT16 and unsigned numbers.
    """

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        base_var = eqn.invars[0]
        out_var = eqn.outvars[0]

        params = getattr(eqn, "params", {})
        exponent = int(params.get("y", 2))
        if not jnp.issubdtype(base_var.aval.dtype, jnp.inexact):
            lower_decomposition(ctx, eqn, power_by_multiplication, y=exponent)
            return

        base_val = ctx.get_value_for_var(
            base_var, name_hint=ctx.fresh_name("ipow_base")
        )
        out_spec = ctx.get_value_for_var(out_var, name_hint=ctx.fresh_name("ipow_out"))

        target_dtype: np.dtype[Any] = np.dtype(base_var.aval.dtype)
        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name("ipow_out")
        producer = getattr(out_spec, "producer", lambda: None)
        if callable(producer) and producer() is not None:
            desired_name = ctx.fresh_name("ipow_out")

        if exponent == -1:
            result = cast(
                ir.Value, ctx.builder.Reciprocal(base_val, _outputs=[desired_name])
            )
        else:
            exp_const = ctx.builder.add_initializer_from_scalar(
                name=ctx.fresh_name("ipow_exp"),
                value=np.array(exponent, dtype=target_dtype),
            )
            result = cast(
                ir.Value, ctx.builder.Pow(base_val, exp_const, _outputs=[desired_name])
            )

        out_dtype_enum = numpy_dtype_to_ir(target_dtype)
        out_shape = tuple(getattr(out_var.aval, "shape", ()))
        result.type = ir.TensorType(out_dtype_enum)
        _stamp_type_and_shape(result, out_shape)
        _ensure_value_metadata(ctx, result)
        ctx.bind_value_for_var(out_var, result)
