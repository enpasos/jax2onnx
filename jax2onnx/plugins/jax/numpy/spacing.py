# jax2onnx/plugins/jax/numpy/spacing.py

from __future__ import annotations

from typing import Any, ClassVar, Final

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
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax.nextafter import neighbour
from jax2onnx.plugins.jax.numpy._common import (
    get_orig_impl,
    jnp_binding_specs,
    make_jnp_primitive,
)
from jax2onnx.plugins.jax.numpy._unary_utils import (
    register_unary_elementwise_batch_rule,
)
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_SPACING_PRIM: Final = make_jnp_primitive("jax.numpy.spacing")


def _abstract_eval_via_orig(
    prim: Any,
    func_name: str,
    x: AbstractValue,
) -> ShapedArray:
    x_shape = tuple(getattr(x, "shape", ()))
    x_dtype: np.dtype[Any] = np.dtype(x.dtype)
    x_spec = jax.ShapeDtypeStruct(x_shape, x_dtype)
    orig = get_orig_impl(prim, func_name)
    out = jax.eval_shape(lambda value: orig(value), x_spec)
    out_shape = tuple(getattr(out, "shape", ()))
    out_dtype = np.dtype(out.dtype)
    return ShapedArray(out_shape, out_dtype)


def _spacing(x: jax.Array) -> jax.Array:
    one = jnp.asarray(1, x.dtype)
    if x.dtype == jnp.float16:
        # JAX takes the next larger number for this type.
        larger = neighbour(x, one)
        return (larger.astype(jnp.float32) - x.astype(jnp.float32)).astype(x.dtype)
    # For the other types, JAX moves away from zero, so that the result has the
    # sign of ``x``. The quotient also tells -0.0 from 0.0.
    direction = jnp.where(one / x < 0, -one, one)
    return neighbour(x, direction) - x


@register_native_primitive(
    jaxpr_primitive=_SPACING_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.spacing.html",
    onnx=[
        {"component": "Abs", "doc": "https://onnx.ai/onnx/operators/onnx__Abs.html"},
        {"component": "Max", "doc": "https://onnx.ai/onnx/operators/onnx__Max.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.13.0",
    context="primitives.jnp",
    component="spacing",
    testcases=[
        {
            "testcase": "jnp_spacing_basic",
            "callable": lambda x: jnp.spacing(x),
            "input_values": [
                np.asarray([-2.0, -1.0, -0.0, 0.0, 1.0, 2.0], dtype=np.float32)
            ],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Abs:6", "Max:6", "Where:6"],
                must_absent=["Log", "Pow"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_spacing_subnormal_and_special",
            "callable": lambda x: jnp.spacing(x),
            "input_values": [
                np.asarray(
                    [
                        np.nextafter(np.float32(0.0), np.float32(1.0)),
                        np.finfo(np.float32).tiny,
                        np.inf,
                        -np.inf,
                        np.nan,
                    ],
                    dtype=np.float32,
                )
            ],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Abs:5", "Max:5", "Where:5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "spacing_vmap_batching",
            "callable": lambda x: jax.vmap(jnp.spacing)(x),
            "input_shapes": [(3, 4)],
            "run_only_f32_variant": True,
        },
    ],
)
class JnpSpacingPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _SPACING_PRIM
    _FUNC_NAME: ClassVar[str] = "spacing"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(x: AbstractValue) -> ShapedArray:
        return _abstract_eval_via_orig(
            JnpSpacingPlugin._PRIM,
            JnpSpacingPlugin._FUNC_NAME,
            x,
        )

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        dtype = eqn.outvars[0].aval.dtype
        lower_decomposition(ctx, eqn, lambda x: _spacing(x.astype(dtype)))

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        specs: list[AssignSpec | MonkeyPatchSpec] = jnp_binding_specs(
            cls._PRIM, cls._FUNC_NAME
        )
        return specs


@JnpSpacingPlugin._PRIM.def_impl
def _spacing_impl(*args: object, **kwargs: object) -> object:
    orig = get_orig_impl(JnpSpacingPlugin._PRIM, JnpSpacingPlugin._FUNC_NAME)
    return orig(*args, **kwargs)


register_unary_elementwise_batch_rule(JnpSpacingPlugin._PRIM)
