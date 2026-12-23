# jax2onnx/plugins/jax/numpy/tan.py

from __future__ import annotations

from typing import ClassVar, Final

import jax
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    ShapedArray,
)
import jax.numpy as jnp
import numpy as np

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax._autodiff_utils import register_jvp_via_jax_jvp
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax import _formulas
from jax2onnx.plugins.jax.numpy._common import (
    get_orig_impl,
    jnp_binding_specs,
    make_jnp_primitive,
)
from jax2onnx.plugins.jax.numpy._unary_utils import (
    abstract_eval_via_orig_unary,
    cast_input_to_output_dtype,
    register_unary_elementwise_batch_rule,
)
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_TAN_PRIM: Final = make_jnp_primitive("jax.numpy.tan")


def _tan64(x: jax.Array) -> jax.Array:
    return _formulas.tan(jax.lax.convert_element_type(x, jnp.float64))


@register_native_primitive(
    jaxpr_primitive=_TAN_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.tan.html",
    onnx=[
        {
            "component": "Tan",
            "doc": "https://onnx.ai/onnx/operators/onnx__Tan.html",
        }
    ],
    since="0.12.2",
    context="primitives.jnp",
    component="tan",
    testcases=[
        {
            "testcase": "jnp_tan_basic",
            "callable": lambda x: jnp.tan(x),
            "input_shapes": [(3,)],
            "post_check_onnx_graph": EG(
                ["Tan:3", "Sin:3 -> Div:3"],
                mode="any",
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_tan_int_promote",
            "callable": lambda x: jnp.tan(x),
            "input_values": [np.array([0, 1, 2], dtype=np.int32)],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                ["Cast:3 -> Tan:3", "Cast:3 -> Sin:3 -> Div:3"],
                mode="any",
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "tan_vmap_batching",
            "callable": lambda x: jax.vmap(jnp.tan)(x),
            "input_shapes": [(3, 4)],
        },
        {
            "testcase": "tan_grad_issue_batch_diff_rules",
            "callable": lambda x: jax.grad(lambda y: jnp.sum(jnp.tan(y)))(x),
            "input_shapes": [(2, 3)],
            "run_only_f32_variant": True,
        },
    ],
)
class JnpTanPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _TAN_PRIM
    _FUNC_NAME: ClassVar[str] = "tan"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(x: AbstractValue) -> ShapedArray:
        return abstract_eval_via_orig_unary(
            JnpTanPlugin._PRIM,
            JnpTanPlugin._FUNC_NAME,
            x,
        )

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        (x_var,) = eqn.invars
        (out_var,) = eqn.outvars
        if out_var.aval.dtype == np.float64:
            # ONNX Runtime has no float64 kernel for Tan.
            lower_decomposition(ctx, eqn, _tan64)
            return

        x_val = ctx.get_value_for_var(x_var, name_hint=ctx.fresh_name("jnp_tan_in"))
        out_spec = ctx.get_value_for_var(
            out_var,
            name_hint=ctx.fresh_name("jnp_tan_out"),
        )
        op_input = cast_input_to_output_dtype(
            ctx,
            x_var,
            out_var,
            x_val,
            output_hint="jnp_tan",
        )

        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name("jnp_tan_out")
        producer = getattr(out_spec, "producer", None)
        if callable(producer) and producer() is not None:
            desired_name = ctx.fresh_name("jnp_tan_out")

        result = ctx.builder.Tan(op_input, _outputs=[desired_name])

        if getattr(out_spec, "type", None) is not None:
            result.type = out_spec.type
        if getattr(out_spec, "shape", None) is not None:
            result.shape = out_spec.shape
        ctx.bind_value_for_var(out_var, result)

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        specs: list[AssignSpec | MonkeyPatchSpec] = jnp_binding_specs(
            cls._PRIM, cls._FUNC_NAME
        )
        return specs


@JnpTanPlugin._PRIM.def_impl
def _tan_impl(x: object) -> object:
    orig = get_orig_impl(JnpTanPlugin._PRIM, JnpTanPlugin._FUNC_NAME)
    return orig(x)


register_jvp_via_jax_jvp(JnpTanPlugin._PRIM, _tan_impl)
register_unary_elementwise_batch_rule(JnpTanPlugin._PRIM)
