# jax2onnx/plugins/jax/numpy/frexp.py

from __future__ import annotations

from typing import Any, Callable, ClassVar, Final, TypeAlias, cast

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
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.numpy._common import get_orig_impl, make_jnp_primitive
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_FREXP_PRIM: Final = make_jnp_primitive("jax.numpy.frexp")
_FREXP_PRIM.multiple_results = True

BatchDim: TypeAlias = int | None


def _abstract_eval_via_orig(
    prim: Any,
    func_name: str,
    x: AbstractValue,
) -> tuple[ShapedArray, ShapedArray]:
    x_shape = tuple(getattr(x, "shape", ()))
    x_dtype: np.dtype[Any] = np.dtype(x.dtype)
    x_spec = jax.ShapeDtypeStruct(x_shape, x_dtype)
    orig = get_orig_impl(prim, func_name)
    mantissa, exponent = jax.eval_shape(lambda value: orig(value), x_spec)
    mantissa_shape = tuple(getattr(mantissa, "shape", ()))
    exponent_shape = tuple(getattr(exponent, "shape", ()))
    mantissa_dtype = np.dtype(mantissa.dtype)
    exponent_dtype = np.dtype(exponent.dtype)
    return (
        ShapedArray(mantissa_shape, mantissa_dtype),
        ShapedArray(exponent_shape, exponent_dtype),
    )


def _frexp(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    # The 16-bit types take part in float32, which represents them exactly.
    dtype = jnp.float32 if jnp.finfo(x.dtype).bits == 16 else x.dtype
    value = x.astype(dtype)
    info = jnp.finfo(dtype)
    digits = info.nmant + 1
    magnitude = jnp.abs(value)
    ordinary = (magnitude > 0) & (magnitude < np.inf)
    subnormal = magnitude < info.tiny
    value = jnp.where(subnormal, value * 2.0**digits, value)
    value = jnp.where(ordinary, value, 1)
    # The logarithm is inexact. The addend makes sure that the exponent is
    # never too small, and at most one too large near a power of two.
    logarithm = jnp.log(jnp.abs(value)) / np.log(2.0)
    exponent = jnp.floor(logarithm + 4.0 * info.maxexp * float(info.eps)) + 1
    mantissa = value * jnp.power(jnp.asarray(2, dtype), -exponent)
    too_large = jnp.abs(mantissa) < 0.5
    mantissa = jnp.where(too_large, 2 * mantissa, mantissa)
    exponent = exponent - too_large.astype(dtype)
    exponent = jnp.where(subnormal, exponent - digits, exponent)
    return (
        jnp.where(ordinary, mantissa.astype(x.dtype), x),
        jnp.where(ordinary, exponent, 0).astype(jnp.int32),
    )


@register_native_primitive(
    jaxpr_primitive=_FREXP_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.frexp.html",
    onnx=[
        {"component": "Log", "doc": "https://onnx.ai/onnx/operators/onnx__Log.html"},
        {"component": "Pow", "doc": "https://onnx.ai/onnx/operators/onnx__Pow.html"},
        {"component": "Cast", "doc": "https://onnx.ai/onnx/operators/onnx__Cast.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.13.0",
    context="primitives.jnp",
    component="frexp",
    testcases=[
        {
            "testcase": "jnp_frexp_basic",
            "callable": lambda x: jnp.frexp(x),
            "input_values": [
                np.asarray(
                    [-8.0, -1.5, -1.0, -0.0, 0.0, 0.75, 1.0, 2.0, 3.5],
                    dtype=np.float32,
                )
            ],
            "expected_output_dtypes": [np.float32, np.int32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Abs:9", "Log:9", "Floor:9", "Pow:9", "Where:9"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_frexp_special",
            "callable": lambda x: jnp.frexp(x),
            "input_values": [
                np.asarray([np.inf, -np.inf, np.nan, 0.0], dtype=np.float32)
            ],
            "expected_output_dtypes": [np.float32, np.int32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Pow:4", "Where:4", "Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "frexp_vmap_batching",
            "callable": lambda x: jax.vmap(jnp.frexp)(x),
            "input_shapes": [(3, 4)],
            "expected_output_dtypes": [np.float32, np.int32],
            "run_only_f32_variant": True,
        },
    ],
)
class JnpFrexpPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _FREXP_PRIM
    _FUNC_NAME: ClassVar[str] = "frexp"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(x: AbstractValue) -> tuple[ShapedArray, ...]:
        return _abstract_eval_via_orig(
            JnpFrexpPlugin._PRIM,
            JnpFrexpPlugin._FUNC_NAME,
            x,
        )

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        dtype = eqn.outvars[0].aval.dtype
        lower_decomposition(ctx, eqn, lambda x: _frexp(x.astype(dtype)))

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        storage_slot = f"__orig_impl__{cls._FUNC_NAME}"

        def _make_value(
            orig: Callable[..., tuple[jax.Array, jax.Array]] | None,
        ) -> Callable[..., tuple[jax.Array, jax.Array]]:
            if orig is None:
                raise RuntimeError("Original jnp.frexp not found for monkey patching")
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(x: object) -> tuple[jax.Array, jax.Array]:
                mantissa, exponent = cls._PRIM.bind(x)
                return mantissa, exponent

            return _patched

        return [
            AssignSpec(
                "jax.numpy", f"{cls._FUNC_NAME}_p", cls._PRIM, delete_if_missing=True
            ),
            MonkeyPatchSpec(
                target="jax.numpy",
                attr=cls._FUNC_NAME,
                make_value=_make_value,
                delete_if_missing=False,
            ),
        ]


@JnpFrexpPlugin._PRIM.def_impl
def _frexp_impl(x: object) -> tuple[jax.Array, jax.Array]:
    orig = get_orig_impl(JnpFrexpPlugin._PRIM, JnpFrexpPlugin._FUNC_NAME)
    return cast(tuple[jax.Array, jax.Array], orig(x))


JnpFrexpPlugin._PRIM.def_abstract_eval(JnpFrexpPlugin.abstract_eval)


def _frexp_batch_rule(
    batched_args: tuple[jax.Array, ...],
    batch_dims: tuple[BatchDim, ...],
) -> tuple[tuple[jax.Array, jax.Array], tuple[BatchDim, BatchDim]]:
    (x,) = batched_args
    (bdim,) = batch_dims
    mantissa, exponent = JnpFrexpPlugin._PRIM.bind(x)
    return (mantissa, exponent), (bdim, bdim)


batching.primitive_batchers[JnpFrexpPlugin._PRIM] = _frexp_batch_rule
