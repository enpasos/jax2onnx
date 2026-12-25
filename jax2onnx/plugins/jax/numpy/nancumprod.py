# jax2onnx/plugins/jax/numpy/nancumprod.py

from __future__ import annotations

from functools import partial
from typing import Any, Callable, ClassVar, Final, TypeAlias

import jax
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    ShapedArray,
    batching,
)
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.numpy._common import get_orig_impl, make_jnp_primitive
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_NANCUMPROD_PRIM: Final = make_jnp_primitive("jax.numpy.nancumprod")
_JAX_NANCUMPROD_ORIG: Final = jnp.nancumprod

BatchDim: TypeAlias = int | None


def _abstract_eval_via_orig(
    x: AbstractValue,
    *,
    axis: int | None,
    dtype: np.dtype[Any] | type | None,
) -> ShapedArray:
    x_shape = tuple(getattr(x, "shape", ()))
    x_dtype = np.dtype(x.dtype)
    if np.issubdtype(x_dtype, np.complexfloating):
        raise TypeError("jnp.nancumprod lowering does not support complex inputs")

    out = jax.eval_shape(
        lambda value: _JAX_NANCUMPROD_ORIG(value, axis=axis, dtype=dtype),
        jax.ShapeDtypeStruct(x_shape, x_dtype),
    )
    out_dtype = np.dtype(out.dtype)
    if np.issubdtype(out_dtype, np.complexfloating):
        raise TypeError("jnp.nancumprod lowering does not support complex outputs")
    return ShapedArray(tuple(getattr(out, "shape", ())), out_dtype)


@register_native_primitive(
    jaxpr_primitive=_NANCUMPROD_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.nancumprod.html",
    onnx=[
        {
            "component": "CumProd",
            "doc": "https://onnx.ai/onnx/operators/onnx__CumProd.html",
        },
        {"component": "Loop", "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.13.0",
    context="primitives.jnp",
    component="nancumprod",
    testcases=[
        {
            "testcase": "jnp_nancumprod_axis1",
            "callable": lambda x: jnp.nancumprod(x, axis=1),
            "input_values": [
                np.asarray(
                    [[2.0, np.nan, 3.0], [np.nan, 4.0, 5.0]],
                    dtype=np.float32,
                )
            ],
            "expected_output_shapes": [(2, 3)],
            "expected_output_dtypes": [np.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Equal:2x3 -> Not:2x3 -> Where:2x3 -> Transpose:3x2 -> Loop"],
                must_absent=["ReduceProd"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_nancumprod_axis_none_flatten",
            "callable": lambda x: jnp.nancumprod(x),
            "input_values": [
                np.asarray(
                    [[1.0, np.nan, 2.0], [3.0, np.nan, 4.0]],
                    dtype=np.float32,
                )
            ],
            "expected_output_shapes": [("JAX2ONNX_DYNAMIC_DIM_SENTINEL",)],
            "expected_output_dtypes": [np.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Reshape:6 -> Equal:6 -> Not:6 -> Where:6 -> Loop"],
                must_absent=["ReduceProd"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_nancumprod_dtype_cast_i32",
            "callable": lambda x: jnp.nancumprod(x, axis=0, dtype=jnp.float32),
            "input_values": [
                np.asarray(
                    [[1, 2, 3], [4, 5, 6]],
                    dtype=np.int32,
                )
            ],
            "expected_output_shapes": [("JAX2ONNX_DYNAMIC_DIM_SENTINEL", 3)],
            "expected_output_dtypes": [np.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Cast:2x3 -> Loop"],
                must_absent=["ReduceProd"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class JnpNanCumProdPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _NANCUMPROD_PRIM
    _FUNC_NAME: ClassVar[str] = "nancumprod"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        x: AbstractValue,
        *,
        axis: int | None = None,
        dtype: np.dtype[Any] | type | None = None,
    ) -> ShapedArray:
        return _abstract_eval_via_orig(x, axis=axis, dtype=dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        original = get_orig_impl(self._PRIM, self._FUNC_NAME)
        lower_decomposition(ctx, eqn, partial(original, **eqn.params))

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        storage_slot = f"__orig_impl__{cls._FUNC_NAME}"

        def _make_value(
            orig: Callable[..., jax.Array] | None,
        ) -> Callable[..., jax.Array]:
            if orig is None:
                raise RuntimeError(
                    "Original jnp.nancumprod not found for monkey patching"
                )
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(
                a: ArrayLike,
                axis: int | None = None,
                dtype: np.dtype[Any] | type | None = None,
                out: Any | None = None,
            ) -> jax.Array:
                if out is not None:
                    raise NotImplementedError(
                        "jnp.nancumprod with 'out' is not supported for ONNX export"
                    )
                axis_arg = None if axis is None else int(axis)
                return cls._PRIM.bind(
                    jnp.asarray(a),
                    axis=axis_arg,
                    dtype=dtype,
                )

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


@JnpNanCumProdPlugin._PRIM.def_impl
def _nancumprod_impl(
    a: ArrayLike,
    *,
    axis: int | None = None,
    dtype: np.dtype[Any] | type | None = None,
) -> jax.Array:
    try:
        orig = get_orig_impl(
            JnpNanCumProdPlugin._PRIM,
            JnpNanCumProdPlugin._FUNC_NAME,
        )
    except RuntimeError:
        orig = _JAX_NANCUMPROD_ORIG
    return orig(jnp.asarray(a), axis=axis, dtype=dtype)


def _nancumprod_batch_rule(
    batched_args: tuple[jax.Array, ...],
    batch_dims: tuple[BatchDim, ...],
    *,
    axis: int | None = None,
    dtype: np.dtype[Any] | type | None = None,
) -> tuple[jax.Array, BatchDim]:
    (operand,), (bdim,) = batched_args, batch_dims

    if bdim is None:
        out = JnpNanCumProdPlugin._PRIM.bind(
            operand,
            axis=axis,
            dtype=dtype,
        )
        return out, None

    axis_size = operand.shape[bdim]
    operand = batching.bdim_at_front(operand, bdim, axis_size)

    if axis is None:
        axis_body = None
    else:
        slice_rank = operand.ndim - 1
        axis_int = int(axis)
        axis_body = axis_int % slice_rank if slice_rank and axis_int < 0 else axis_int

    out = jax.vmap(
        lambda x: _JAX_NANCUMPROD_ORIG(x, axis=axis_body, dtype=dtype),
        in_axes=0,
    )(operand)
    return out, 0


batching.primitive_batchers[JnpNanCumProdPlugin._PRIM] = _nancumprod_batch_rule
