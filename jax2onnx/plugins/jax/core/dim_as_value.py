# jax2onnx/plugins/jax/core/dim_as_value.py

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx.plugins.jax.lax._index_utils import (
    _builder_op,
    _const_i64,
    _lower_i64_vector,
)
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _dynamic_or_constant(specs: list[Any]) -> Callable[[Any], bool]:
    dynamic_checker = EG(specs, no_unused_inputs=True)
    constant_checker = EG([])

    def _check(model: Any) -> bool:
        return bool(dynamic_checker(model) or constant_checker(model))

    return _check


@register_native_primitive(
    jaxpr_primitive="dim_as_value",
    jax_doc="https://github.com/jax-ml/jax/blob/main/jax/_src/export/shape_poly.py",
    onnx=[
        {
            "component": "Shape",
            "doc": "https://onnx.ai/onnx/operators/onnx__Shape.html",
        },
        {
            "component": "Gather",
            "doc": "https://onnx.ai/onnx/operators/onnx__Gather.html",
        },
        {
            "component": "Cast",
            "doc": "https://onnx.ai/onnx/operators/onnx__Cast.html",
        },
    ],
    since="0.5.0",
    context="primitives.core",
    component="dim_as_value",
    testcases=[
        {
            "testcase": "dim_as_value",
            "callable": lambda x: x.shape[0],
            "input_shapes": [("B", 8)],
            "post_check_onnx_graph": _dynamic_or_constant(
                ["Shape:1 -> Gather -> Cast"]
            ),
        }
    ],
)
class DimAsValuePlugin(PrimitiveLeafPlugin):
    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        out_var = eqn.outvars[0]
        dtype = numpy_dtype_to_ir(out_var.aval.dtype)
        size = _builder_op(
            ctx,
            "Gather",
            [
                _lower_i64_vector(ctx, [eqn.params["dim"]], "size"),
                _const_i64(ctx, 0, "size_index"),
            ],
            name_hint="size",
            dtype=ir.DataType.INT64,
            shape=(),
        )
        ctx.bind_value_for_var(
            out_var, cast_value_to_dtype(ctx, size, dtype, name_hint="size")
        )
