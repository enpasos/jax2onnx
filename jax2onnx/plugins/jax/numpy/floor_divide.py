# jax2onnx/plugins/jax/numpy/floor_divide.py

from __future__ import annotations

from typing import Any, ClassVar, Final, cast

import jax
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    ShapedArray,
    batching,
)
import jax.numpy as jnp
import numpy as np

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax._batching_utils import broadcast_batcher_compat
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.numpy._common import (
    abstract_eval_via_jax,
    get_orig_impl,
    jnp_binding_specs,
    make_jnp_primitive,
)
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_FLOOR_DIVIDE_PRIM: Final = make_jnp_primitive("jax.numpy.floor_divide")


@register_native_primitive(
    jaxpr_primitive=_FLOOR_DIVIDE_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.floor_divide.html",
    onnx=[
        {"component": "Div", "doc": "https://onnx.ai/onnx/operators/onnx__Div.html"},
        {"component": "Mod", "doc": "https://onnx.ai/onnx/operators/onnx__Mod.html"},
        {"component": "Sub", "doc": "https://onnx.ai/onnx/operators/onnx__Sub.html"},
        {
            "component": "Round",
            "doc": "https://onnx.ai/onnx/operators/onnx__Round.html",
        },
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.12.2",
    context="primitives.jnp",
    component="floor_divide",
    testcases=[
        {
            "testcase": "jnp_floor_divide_float",
            "callable": lambda x, y: jnp.floor_divide(x, y),
            "input_values": [
                np.array([-3.5, -2.0, -0.1, 0.1, 2.5], dtype=np.float32),
                np.array([2.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(
                ["Mod:5 -> Sub:5 -> Where:5 -> Div:5", "Round:5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_floor_divide_rounded_quotient",
            "callable": lambda x: jnp.floor_divide(x, 0.1),
            "input_values": [np.arange(-50, 50, dtype=np.float32) / 10],
        },
        {
            "testcase": "jnp_floor_divide_int_neg",
            "callable": lambda x, y: jnp.floor_divide(x, y),
            "input_values": [
                np.array([-3, -2, -1, 1, 2, 3], dtype=np.int32),
                np.array([2, 2, 2, 2, 2, 2], dtype=np.int32),
            ],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Div:6 -> Mul:6 -> Sub:6", "Where:6"],
                mode="all",
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_floor_divide_by_number",
            "callable": lambda x: jnp.floor_divide(x, 3),
            "input_values": [np.array([-7, -6, -1, 0, 5, 6], dtype=np.int32)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Div:6 -> Mul:6 -> Less:6 -> Cast:6 -> Sub:6"],
                mode="all",
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_floor_divide_broadcast",
            "callable": lambda x, y: jnp.floor_divide(x, y),
            "input_shapes": [(2, 1), (1, 3)],
            "expected_output_shapes": [(2, 3)],
            "post_check_onnx_graph": EG(
                ["Mod:2x3 -> Sub:2x3 -> Where:2x3 -> Div:2x3", "Round:2x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "floor_divide_vmap_batching",
            "callable": lambda x, y: jax.vmap(jnp.floor_divide)(x, y),
            "input_shapes": [(3, 4), (3, 4)],
        },
    ],
)
class JnpFloorDividePlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _FLOOR_DIVIDE_PRIM
    _FUNC_NAME: ClassVar[str] = "floor_divide"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        x: AbstractValue,
        y: AbstractValue,
    ) -> ShapedArray:
        return abstract_eval_via_jax(
            get_orig_impl(JnpFloorDividePlugin._PRIM, JnpFloorDividePlugin._FUNC_NAME),
            x,
            y,
        )

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        # The rounded quotient x / y can reach the next integer: 1.0 // 0.1 is 9 for
        # Python and JAX, which subtract the remainder first.
        lower_decomposition(ctx, eqn, get_orig_impl(self._PRIM, self._FUNC_NAME))

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        specs: list[AssignSpec | MonkeyPatchSpec] = jnp_binding_specs(
            cls._PRIM, cls._FUNC_NAME
        )
        return specs


@JnpFloorDividePlugin._PRIM.def_impl
def _floor_divide_impl(*args: object, **kwargs: object) -> object:
    orig = get_orig_impl(JnpFloorDividePlugin._PRIM, JnpFloorDividePlugin._FUNC_NAME)
    return orig(*args, **kwargs)


def _floor_divide_batch_rule(
    args: tuple[Any, ...], dims: tuple[Any, ...], **params: Any
) -> tuple[Any, Any]:
    return cast(
        tuple[Any, Any],
        broadcast_batcher_compat(JnpFloorDividePlugin._PRIM, args, dims, **params),
    )


batching.primitive_batchers[JnpFloorDividePlugin._PRIM] = _floor_divide_batch_rule
