# jax2onnx/plugins/jax/numpy/linalg_norm.py

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import ClassVar, Final, TypeAlias

import jax
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    ShapedArray,
    batching,
)
import jax.numpy as jnp
from numpy.typing import ArrayLike

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax._reduce_utils import lower_reduction
from jax2onnx.plugins.jax.numpy._common import make_jnp_primitive
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)

_LINALG_NORM_PRIM: Final = make_jnp_primitive("jax.numpy.linalg.norm")


def _reduced_axes(
    rank: int, ord: object, axis: object
) -> tuple[int, tuple[int, ...]] | None:
    """The order (1 or 2) and the axes of a norm that is one ONNX reduction.

    The result is None for every other norm, such as a spectral norm, and for
    arguments that JAX rejects.
    """
    if axis is None:
        axes = tuple(range(rank))
    else:
        axes = axis if isinstance(axis, tuple) else (axis,)
    if not axes or not all(isinstance(a, int) and -rank <= a < rank for a in axes):
        return None
    axes = tuple(a % rank for a in axes)
    if len(set(axes)) != len(axes):
        return None
    if ord is None and (axis is None or len(axes) <= 2):
        return 2, axes
    if len(axes) == 1 and not isinstance(ord, str) and ord in (1, 2):
        return (1 if ord == 1 else 2), axes
    return (2, axes) if len(axes) == 2 and ord == "fro" else None


@register_native_primitive(
    jaxpr_primitive=_LINALG_NORM_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.norm.html",
    onnx=[
        {
            "component": "ReduceL2",
            "doc": "https://onnx.ai/onnx/operators/onnx__ReduceL2.html",
        },
        {
            "component": "ReduceL1",
            "doc": "https://onnx.ai/onnx/operators/onnx__ReduceL1.html",
        },
    ],
    since="0.12.1",
    context="primitives.jnp",
    component="linalg_norm",
    testcases=[
        {
            "testcase": "linalg_norm_global_fro",
            "callable": lambda x: jnp.linalg.norm(
                x, ord="fro", axis=(1, 2), keepdims=True
            ),
            "input_shapes": [(2, 8, 8, 3)],
            "expected_output_shapes": [(2, 1, 1, 3)],
            "post_check_onnx_graph": EG(["ReduceL2:2x1x1x3"], no_unused_inputs=True),
        },
        {
            "testcase": "linalg_norm_global_default",
            "callable": lambda x: jnp.linalg.norm(x, axis=(1, 2), keepdims=True),
            "input_shapes": [("B", 8, 8, 3)],
            "expected_output_shapes": [("B", 1, 1, 3)],
            "post_check_onnx_graph": EG(
                ["ReduceL2:Bx1x1x3"], symbols={"B": None}, no_unused_inputs=True
            ),
        },
        {
            "testcase": "linalg_norm_global_ord1",
            "callable": lambda x: jnp.linalg.norm(x, ord=1, axis=(1,), keepdims=True),
            "input_shapes": [(2, 8, 3)],
            "expected_output_shapes": [(2, 1, 3)],
            "post_check_onnx_graph": EG(["ReduceL1:2x1x3"], no_unused_inputs=True),
        },
        {
            "testcase": "linalg_norm_global_ord1_nokeepdims",
            "callable": lambda x: jnp.linalg.norm(x, ord=1, axis=(1,), keepdims=False),
            "input_shapes": [(2, 8, 3)],
            "expected_output_shapes": [(2, 3)],
            "post_check_onnx_graph": EG(["ReduceL1:2x3"], no_unused_inputs=True),
        },
        {
            "testcase": "linalg_norm_all_axes",
            "callable": lambda x: jnp.linalg.norm(x),
            "input_shapes": [("B", 4, 3)],
            "expected_output_shapes": [()],
            "post_check_onnx_graph": EG(["ReduceL2"], no_unused_inputs=True),
        },
        {
            "testcase": "linalg_norm_last_axis",
            "callable": lambda x: jnp.linalg.norm(x, axis=-1, keepdims=True),
            "input_shapes": [("B", 5)],
            "expected_output_shapes": [("B", 1)],
            "post_check_onnx_graph": EG(
                ["ReduceL2:Bx1"], symbols={"B": None}, no_unused_inputs=True
            ),
        },
    ],
)
class JnpLinalgNormPlugin(PrimitiveLeafPlugin):
    """Lower the vector 1-norm, 2-norm and Frobenius norm to one ONNX reduction.

    JAX decomposes all other norms.
    """

    _PRIM: ClassVar = _LINALG_NORM_PRIM
    _FUNC_NAME: ClassVar[str] = "norm"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        x: AbstractValue,
        *,
        axes: tuple[int, ...],
        ord_value: int,
        keepdims: bool,
    ) -> ShapedArray:
        shape = tuple(
            1 if axis in axes else size
            for axis, size in enumerate(x.shape)
            if keepdims or axis not in axes
        )
        return ShapedArray(shape, x.dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        op_type = "ReduceL2" if eqn.params["ord_value"] == 2 else "ReduceL1"
        lower_reduction(ctx, eqn, op_type=op_type)

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        storage_slot = f"__orig_impl__{cls._FUNC_NAME}"

        def _make_value(
            orig: Callable[..., jax.Array] | None,
        ) -> Callable[..., jax.Array]:
            if orig is None:
                raise RuntimeError(
                    "Original jnp.linalg.norm not found for monkey patching"
                )
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(
                x: ArrayLike,
                ord: int | float | str | None = None,
                axis: int | Sequence[int] | None = None,
                keepdims: bool = False,
            ) -> jax.Array:
                if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating):
                    reduction = _reduced_axes(x.ndim, ord, axis)
                    if reduction is not None:
                        ord_value, axes = reduction
                        return cls._PRIM.bind(
                            x, axes=axes, ord_value=ord_value, keepdims=bool(keepdims)
                        )
                return orig(x, ord=ord, axis=axis, keepdims=keepdims)

            return _patched

        return [
            MonkeyPatchSpec(
                target="jax.numpy.linalg",
                attr=cls._FUNC_NAME,
                make_value=_make_value,
                delete_if_missing=False,
            )
        ]


@JnpLinalgNormPlugin._PRIM.def_impl
def _norm_impl(
    x: ArrayLike,
    *,
    axes: tuple[int, ...],
    ord_value: int,
    keepdims: bool,
) -> jax.Array:
    x = jnp.asarray(x)
    if ord_value == 1:
        return jnp.sum(jnp.abs(x), axis=axes, keepdims=keepdims)
    return jnp.sqrt(jnp.sum(x * x, axis=axes, keepdims=keepdims))


BatchDim: TypeAlias = int | None


def _norm_batch_rule(
    batched_args: tuple[jax.Array, ...],
    batch_dims: tuple[BatchDim, ...],
    *,
    axes: tuple[int, ...],
    ord_value: int,
    keepdims: bool,
) -> tuple[jax.Array, BatchDim]:
    (operand,), (bdim,) = batched_args, batch_dims
    if bdim is None:
        out = JnpLinalgNormPlugin._PRIM.bind(
            operand,
            axes=axes,
            ord_value=ord_value,
            keepdims=keepdims,
        )
        return out, None

    axis_size = operand.shape[bdim]
    operand = batching.bdim_at_front(operand, bdim, axis_size)
    shifted_axes = tuple(int(a) + 1 for a in axes)
    out = JnpLinalgNormPlugin._PRIM.bind(
        operand,
        axes=shifted_axes,
        ord_value=ord_value,
        keepdims=keepdims,
    )
    return out, 0


batching.primitive_batchers[JnpLinalgNormPlugin._PRIM] = _norm_batch_rule
