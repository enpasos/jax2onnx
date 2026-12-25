# jax2onnx/plugins/jax/nn/leaky_relu.py

from __future__ import annotations

from typing import Callable, ClassVar, Final

import jax
import jax.numpy as jnp
import numpy as np
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    Primitive,
    ShapedArray,
    ad,
)
from numpy.typing import ArrayLike

from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax._autodiff_utils import register_jvp_rule
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)
from jax2onnx.plugins.jax.nn._builder_utils import (
    floating_like,
    lower_unary_elementwise,
    register_unary_elementwise_batch_rule,
)


_LEAKY_RELU_PRIM: Final[Primitive] = Primitive("jax.nn.leaky_relu")
_LEAKY_RELU_PRIM.multiple_results = False
_JAX_LEAKY_RELU_ORIG: Final = jax.nn.leaky_relu


@register_native_primitive(
    jaxpr_primitive=_LEAKY_RELU_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.nn.leaky_relu.html",
    onnx=[
        {
            "component": "LeakyRelu",
            "doc": "https://onnx.ai/onnx/operators/onnx__LeakyRelu.html",
        }
    ],
    since="0.7.1",
    context="primitives.nn",
    component="leaky_relu",
    testcases=[
        {
            "testcase": "jaxnn_leaky_relu",
            "callable": lambda x: jax.nn.leaky_relu(x, negative_slope=0.1),
            "input_shapes": [(1,)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["LeakyRelu:1"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jaxnn_leaky_relu_1",
            "callable": lambda x: jax.nn.leaky_relu(x, negative_slope=0.2),
            "input_shapes": [(2, 5)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["LeakyRelu:2x5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jaxnn_leaky_relu_default",
            "callable": lambda x: jax.nn.leaky_relu(x),
            "input_shapes": [("B", 3, 4)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["LeakyRelu:Bx3x4"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jaxnn_leaky_relu_custom",
            "callable": lambda x: jax.nn.leaky_relu(x, negative_slope=0.3),
            "input_shapes": [(5,)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["LeakyRelu:5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "leaky_relu_grad_issue_batch_diff_rules",
            "callable": lambda x: jax.grad(
                lambda y: jnp.sum(jax.nn.leaky_relu(y, negative_slope=0.2) ** 2)
            )(x),
            "input_shapes": [(2, 3)],
            "run_only_f32_variant": True,
        },
    ],
)
class LeakyReluPlugin(PrimitiveLeafPlugin):
    """Lower ``jax.nn.leaky_relu`` to ONNX ``LeakyRelu``."""

    _PRIM: ClassVar[Primitive] = _LEAKY_RELU_PRIM
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(x: AbstractValue, negative_slope: float = 0.01) -> ShapedArray:
        del negative_slope
        return floating_like(x)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        negative_slope = float(eqn.params.get("negative_slope", 0.01))

        lower_unary_elementwise(
            ctx,
            eqn,
            op_name="LeakyRelu",
            input_hint="leaky_relu_in",
            output_hint="leaky_relu_out",
            attrs={"alpha": negative_slope},
        )

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if not cls._ABSTRACT_EVAL_BOUND:
            cls._PRIM.def_abstract_eval(cls.abstract_eval)
            cls._ABSTRACT_EVAL_BOUND = True

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        def _make_value(
            orig: Callable[..., ArrayLike] | None,
        ) -> Callable[..., ArrayLike]:
            if orig is None:
                raise RuntimeError("Original jax.nn.leaky_relu not found")

            def _patched(x: ArrayLike, negative_slope: ArrayLike = 0.01) -> ArrayLike:
                # The attribute cannot hold a learned parameter.
                if not np.isscalar(negative_slope):
                    return orig(x, negative_slope)
                # ORT can merge LeakyRelu(+0) and LeakyRelu(-0). Select a
                # factor so Where never has to carry a signed zero. For -0,
                # negate both operands to keep the zero factor positive.
                if (
                    isinstance(negative_slope, (float, np.floating))
                    and negative_slope == 0.0
                ):
                    value = jnp.asarray(x, dtype=jnp.result_type(x, negative_slope))
                    negative = np.signbit(negative_slope)
                    factor = jnp.where(
                        value >= 0,
                        jnp.asarray(-1 if negative else 1, dtype=value.dtype),
                        jnp.asarray(0, dtype=value.dtype),
                    )
                    return (-value if negative else value) * factor
                return cls._PRIM.bind(x, negative_slope=negative_slope)

            return _patched

        return [
            AssignSpec("jax.nn", "leaky_relu_p", cls._PRIM, delete_if_missing=True),
            MonkeyPatchSpec(
                target="jax.nn",
                attr="leaky_relu",
                make_value=_make_value,
                delete_if_missing=False,
            ),
            MonkeyPatchSpec(
                target="flax.linen.activation",
                attr="leaky_relu",
                make_value=_make_value,
                delete_if_missing=False,
            ),
            MonkeyPatchSpec(
                target="flax.linen",
                attr="leaky_relu",
                make_value=_make_value,
                delete_if_missing=False,
            ),
        ]


@LeakyReluPlugin._PRIM.def_impl
def _leaky_relu_impl(x: ArrayLike, negative_slope: float = 0.01) -> ArrayLike:
    return _JAX_LEAKY_RELU_ORIG(x, negative_slope=negative_slope)


register_unary_elementwise_batch_rule(LeakyReluPlugin._PRIM)


def _leaky_relu_jvp_rule(
    primals: tuple[ArrayLike, ...], tangents: tuple[ArrayLike, ...], **params: object
) -> tuple[ArrayLike, ArrayLike]:
    slope_param = params.get("negative_slope", 0.01)
    negative_slope = (
        float(slope_param) if isinstance(slope_param, (int, float)) else 0.01
    )

    (x,) = primals
    (x_dot,) = tangents
    x_dot = ad.instantiate_zeros(x_dot)

    zero = jnp.asarray(0.0, dtype=x.dtype)
    one = jnp.asarray(1.0, dtype=x.dtype)
    slope = jnp.asarray(negative_slope, dtype=x.dtype)

    neg_branch = jax.lax.mul(slope, x)
    primal_out = jax.lax.select(jax.lax.gt(x, zero), x, neg_branch)

    one_like_x = jax.lax.broadcast_in_dim(one, x.shape, ())
    slope_like_x = jax.lax.broadcast_in_dim(slope, x.shape, ())
    deriv = jax.lax.select(jax.lax.gt(x, zero), one_like_x, slope_like_x)
    tangent_out = jax.lax.mul(x_dot, deriv)
    return primal_out, tangent_out


register_jvp_rule(LeakyReluPlugin._PRIM, _leaky_relu_jvp_rule)
