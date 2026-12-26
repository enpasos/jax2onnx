# jax2onnx/plugins/jax/lax/rng_uniform.py

from __future__ import annotations

from typing import Any, cast

import jax
import numpy as np
import onnx_ir as ir

from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.random._onnx_random import uniform_numbers
from jax2onnx.plugins.jax.random._threefry import normalized_shape
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.rng_uniform_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.rng_uniform.html",
    onnx=[
        {
            "component": "RandomUniform",
            "doc": "https://onnx.ai/onnx/operators/onnx__RandomUniform.html",
        },
        {
            "component": "RandomUniformLike",
            "doc": "https://onnx.ai/onnx/operators/onnx__RandomUniformLike.html",
        },
        {"component": "Sub", "doc": "https://onnx.ai/onnx/operators/onnx__Sub.html"},
        {"component": "Mul", "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html"},
        {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
    ],
    since="0.12.1",
    context="primitives.lax",
    component="rng_uniform",
    testcases=[
        {
            "testcase": "rng_uniform_f32",
            "callable": lambda lo, hi: jax.lax.rng_uniform(lo, hi, (2, 3)),
            "input_values": [
                np.asarray(0.0, dtype=np.float32),
                np.asarray(1.0, dtype=np.float32),
            ],
            "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(
                ["Sub", "RandomUniform:3x3 -> Slice:2x3 -> Mul:2x3 -> Add:2x3"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
    ],
)
class RngUniformPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.rng_uniform`` using ONNX ``RandomUniform`` + affine scaling."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        lo_var, hi_var = eqn.invars
        out_var = eqn.outvars[0]

        lo_val = ctx.get_value_for_var(lo_var, name_hint=ctx.fresh_name("rng_lo"))
        hi_val = ctx.get_value_for_var(hi_var, name_hint=ctx.fresh_name("rng_hi"))
        out_spec = ctx.get_value_for_var(out_var, name_hint=ctx.fresh_name("rng_out"))

        out_shape = normalized_shape(out_var.aval.shape)
        out_dtype_enum = numpy_dtype_to_ir(np.dtype(out_var.aval.dtype))
        unit_uniform = uniform_numbers(ctx, out_shape, out_dtype_enum)

        span = cast(
            ir.Value,
            ctx.builder.Sub(
                hi_val,
                lo_val,
                _outputs=[ctx.fresh_name("rng_span")],
            ),
        )
        if getattr(lo_val, "type", None) is not None:
            span.type = lo_val.type
        if getattr(lo_val, "shape", None) is not None:
            span.shape = lo_val.shape
        _ensure_value_metadata(ctx, span)

        scaled = cast(
            ir.Value,
            ctx.builder.Mul(
                unit_uniform,
                span,
                _outputs=[ctx.fresh_name("rng_scaled")],
            ),
        )
        scaled.type = ir.TensorType(out_dtype_enum)
        _stamp_type_and_shape(scaled, out_shape)
        _ensure_value_metadata(ctx, scaled)

        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name("rng_out")
        result = cast(
            ir.Value,
            ctx.builder.Add(
                scaled,
                lo_val,
                _outputs=[desired_name],
            ),
        )
        result.type = ir.TensorType(out_dtype_enum)
        _stamp_type_and_shape(result, out_shape)
        _ensure_value_metadata(ctx, result)

        if getattr(out_spec, "type", None) is not None:
            result.type = out_spec.type
        if getattr(out_spec, "shape", None) is not None:
            result.shape = out_spec.shape
        ctx.bind_value_for_var(out_var, result)
