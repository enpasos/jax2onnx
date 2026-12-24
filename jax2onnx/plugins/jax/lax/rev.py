# jax2onnx/plugins/jax/lax/rev.py

from __future__ import annotations

import jax
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import NativeLoweringContext
from jax2onnx.plugins._ir_shapes import _stamp_type_and_shape
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.rev_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.rev.html",
    onnx=[
        {
            "component": "Slice",
            "doc": "https://onnx.ai/onnx/operators/onnx__Slice.html",
        },
    ],
    since="0.7.5",
    context="primitives.lax",
    component="rev",
    testcases=[
        {
            "testcase": "rev_vector",
            "callable": lambda x: jax.lax.rev(x, (0,)),
            "input_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                ["Slice:5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "rev_matrix_axes01",
            "callable": lambda x: jax.lax.rev(x, (0, 1)),
            "input_shapes": [(3, 4)],
            "post_check_onnx_graph": EG(
                ["Slice:3x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "rev_symbolic_size",
            "callable": lambda x: jax.lax.rev(x, (0,)),
            "input_shapes": [("B", 4)],
            "post_check_onnx_graph": EG(
                ["Slice:Bx4"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
    ],
)
class RevPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.rev`` to a ``Slice`` with steps of -1."""

    def lower(self, ctx: NativeLoweringContext, eqn: JaxprEqn) -> None:
        (x_var,), (out_var,) = eqn.invars, eqn.outvars
        x = ctx.require_value_for_var(x_var)
        # Reversing up to one entry changes nothing. For an empty axis, ONNX before
        # 1.24 also infers a wrong size.
        axes = tuple(
            int(axis)
            for axis in eqn.params["dimensions"]
            if x_var.aval.shape[axis] not in (0, 1)
        )
        if not axes:
            ctx.bind_value_for_var(out_var, x)
            return
        # From the last entry to the start of an axis of any size.
        starts, ends = [-1] * len(axes), [np.iinfo(np.int64).min] * len(axes)
        inputs = [
            ctx.bind_const_for_var(object(), np.asarray(values, dtype=np.int64))
            for values in (starts, ends, axes, starts)
        ]
        output = ir.Value(name=ctx.fresh_name("rev_out"), type=x.type)
        _stamp_type_and_shape(output, x_var.aval.shape)
        result = ctx.builder.op("Slice", [x, *inputs], output=output)
        ctx.bind_value_for_var(out_var, result)
