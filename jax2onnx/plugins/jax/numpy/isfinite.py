# jax2onnx/plugins/jax/numpy/isfinite.py

from __future__ import annotations

from typing import ClassVar, Final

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
from jax2onnx.plugins.jax.numpy._common import (
    get_orig_impl,
    jnp_binding_specs,
    make_jnp_primitive,
)
from jax2onnx.plugins.jax.numpy._unary_utils import (
    abstract_eval_via_orig_unary,
    register_unary_elementwise_batch_rule,
)
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_ISFINITE_PRIM: Final = make_jnp_primitive("jax.numpy.isfinite")


@register_native_primitive(
    jaxpr_primitive=_ISFINITE_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.isfinite.html",
    onnx=[
        {
            "component": "IsInf",
            "doc": "https://onnx.ai/onnx/operators/onnx__IsInf.html",
        },
        {
            "component": "IsNaN",
            "doc": "https://onnx.ai/onnx/operators/onnx__IsNaN.html",
        },
        {"component": "Or", "doc": "https://onnx.ai/onnx/operators/onnx__Or.html"},
        {"component": "Not", "doc": "https://onnx.ai/onnx/operators/onnx__Not.html"},
    ],
    since="0.12.2",
    context="primitives.jnp",
    component="isfinite",
    testcases=[
        {
            "testcase": "jnp_isfinite_basic",
            "callable": lambda x: jnp.isfinite(x),
            "input_values": [
                np.array([-np.inf, -1.0, 0.0, np.inf, np.nan], dtype=np.float32)
            ],
            "expected_output_dtypes": [np.bool_],
            "post_check_onnx_graph": EG(
                ["IsInf:5 -> Or:5 -> Not:5", "IsNaN:5 -> Or:5 -> Not:5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_isfinite_integers",
            "callable": lambda x: jnp.isfinite(x),
            "input_values": [np.array([-1, 0, 2**31 - 1], dtype=np.int32)],
            "expected_output_dtypes": [np.bool_],
            "post_check_onnx_graph": EG([], must_absent=["IsInf", "IsNaN"]),
        },
    ],
)
class JnpIsFinitePlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _ISFINITE_PRIM
    _FUNC_NAME: ClassVar[str] = "isfinite"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(x: AbstractValue) -> ShapedArray:
        return abstract_eval_via_orig_unary(
            JnpIsFinitePlugin._PRIM,
            JnpIsFinitePlugin._FUNC_NAME,
            x,
        )

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        # Integers have no infinity, and a complex number has two parts.
        lower_decomposition(ctx, eqn, get_orig_impl(self._PRIM, self._FUNC_NAME))

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return jnp_binding_specs(cls._PRIM, cls._FUNC_NAME)


@JnpIsFinitePlugin._PRIM.def_impl
def _isfinite_impl(x: object) -> object:
    orig = get_orig_impl(JnpIsFinitePlugin._PRIM, JnpIsFinitePlugin._FUNC_NAME)
    return orig(x)


register_unary_elementwise_batch_rule(JnpIsFinitePlugin._PRIM)
