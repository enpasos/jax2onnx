# jax2onnx/plugins/jax/numpy/left_shift.py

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

from jax2onnx.converter.typing_support import NativeLoweringContext
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax._batching_utils import broadcast_batcher_compat
from jax2onnx.plugins.jax.lax._shift_utils import lower_shift
from jax2onnx.plugins.jax.numpy._common import (
    get_orig_impl,
    jnp_binding_specs,
    make_jnp_primitive,
)
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_LEFT_SHIFT_PRIM: Final = make_jnp_primitive("jax.numpy.left_shift")


def abstract_eval_via_orig_binary(
    prim: Any,
    func_name: str,
    x: AbstractValue,
    y: AbstractValue,
) -> ShapedArray:
    x_shape = tuple(getattr(x, "shape", ()))
    y_shape = tuple(getattr(y, "shape", ()))
    x_dtype: np.dtype[Any] = np.dtype(getattr(x, "dtype", np.int32))
    y_dtype: np.dtype[Any] = np.dtype(getattr(y, "dtype", np.int32))
    x_spec = jax.ShapeDtypeStruct(x_shape, x_dtype)
    y_spec = jax.ShapeDtypeStruct(y_shape, y_dtype)
    orig = get_orig_impl(prim, func_name)
    out = jax.eval_shape(lambda a, b: orig(a, b), x_spec, y_spec)
    out_shape = tuple(getattr(out, "shape", ()))
    out_dtype = np.dtype(getattr(out, "dtype", x_dtype))
    return ShapedArray(out_shape, out_dtype)


def lower_left_shift_core(
    ctx: NativeLoweringContext, eqn: JaxprEqn, *, prefix: str
) -> None:
    lower_shift(ctx, eqn, direction="LEFT", prefix=prefix)


@register_native_primitive(
    jaxpr_primitive=_LEFT_SHIFT_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.left_shift.html",
    onnx=[
        {
            "component": "BitShift",
            "doc": "https://onnx.ai/onnx/operators/onnx__BitShift.html",
        },
    ],
    since="0.12.2",
    context="primitives.jnp",
    component="left_shift",
    testcases=[
        {
            "testcase": "jnp_left_shift_int",
            "callable": lambda x, s: jnp.left_shift(x, s),
            "input_values": [
                np.array([1, 2, 3], dtype=np.int32),
                np.array([1, 2, 1], dtype=np.int32),
            ],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["BitShift:3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_left_shift_unsigned",
            "callable": lambda x, s: jnp.left_shift(x, s),
            "input_values": [
                np.array([1, 2, 3], dtype=np.uint32),
                np.array([1, 2, 1], dtype=np.uint32),
            ],
            "expected_output_dtypes": [np.uint32],
            "post_check_onnx_graph": EG(
                ["BitShift:3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_left_shift_int16",
            "callable": lambda x, s: jnp.left_shift(x, s),
            "input_values": [
                np.array([-3, 5, 32767, -32768], dtype=np.int16),
                np.array([1, 4, 1, 15], dtype=np.int16),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.int16],
            "post_check_onnx_graph": EG(
                ["Cast:4 -> Cast:4 -> BitShift:4 -> Mul:4 -> Cast:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_left_shift_uint16",
            "callable": lambda x, s: jnp.left_shift(x, s),
            "input_values": [
                np.array([3, 5, 65535, 1], dtype=np.uint16),
                np.array([1, 4, 1, 15], dtype=np.uint16),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.uint16],
            "post_check_onnx_graph": EG(
                ["Cast:4 -> BitShift:4 -> Mul:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_left_shift_mixed_bool_rhs",
            "callable": lambda x, s: jnp.left_shift(x, s),
            "input_values": [
                np.array([1, 2, 3], dtype=np.int32),
                np.array([True, False, True], dtype=np.bool_),
            ],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Cast:3 -> BitShift:3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_left_shift_broadcast",
            "callable": lambda x, s: jnp.left_shift(x, s),
            "input_shapes": [(2, 3), (1, 3)],
            "input_dtypes": [np.int32, np.int32],
            "post_check_onnx_graph": EG(
                ["BitShift:2x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "left_shift_vmap_batching",
            "callable": lambda x, s: jax.vmap(jnp.left_shift)(x, s),
            "input_shapes": [(3, 4), (3, 4)],
            "input_dtypes": [np.int32, np.int32],
        },
    ],
)
class JnpLeftShiftPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _LEFT_SHIFT_PRIM
    _FUNC_NAME: ClassVar[str] = "left_shift"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        x: AbstractValue,
        y: AbstractValue,
    ) -> ShapedArray:
        return abstract_eval_via_orig_binary(
            JnpLeftShiftPlugin._PRIM,
            JnpLeftShiftPlugin._FUNC_NAME,
            x,
            y,
        )

    def lower(self, ctx: NativeLoweringContext, eqn: JaxprEqn) -> None:
        lower_left_shift_core(ctx, eqn, prefix="jnp_left_shift")

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        specs: list[AssignSpec | MonkeyPatchSpec] = jnp_binding_specs(
            cls._PRIM, cls._FUNC_NAME
        )
        return specs


@JnpLeftShiftPlugin._PRIM.def_impl
def _left_shift_impl(*args: object, **kwargs: object) -> object:
    orig = get_orig_impl(JnpLeftShiftPlugin._PRIM, JnpLeftShiftPlugin._FUNC_NAME)
    return orig(*args, **kwargs)


def _left_shift_batch_rule(
    args: tuple[Any, ...], dims: tuple[Any, ...], **params: Any
) -> tuple[Any, Any]:
    return cast(
        tuple[Any, Any],
        broadcast_batcher_compat(JnpLeftShiftPlugin._PRIM, args, dims, **params),
    )


batching.primitive_batchers[JnpLeftShiftPlugin._PRIM] = _left_shift_batch_rule
