# jax2onnx/plugins/jax/numpy/prod.py

from __future__ import annotations

from collections.abc import Sequence as _Seq
from typing import Any, Callable, ClassVar, Final, Sequence, TypeAlias

import numpy as np
from numpy.typing import ArrayLike

import jax
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    ShapedArray,
    ad,
    batching,
)
import jax.numpy as jnp

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax._reduce_utils import lower_reduction
from jax2onnx.plugins.jax._autodiff_utils import register_jvp_rule
from jax2onnx.plugins.jax.numpy._common import (
    get_orig_impl,
    make_jnp_primitive,
)
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    construct_and_call,
    register_native_primitive,
    with_requested_dtype,
)


_PROD_PRIM: Final = make_jnp_primitive("jax.numpy.prod")


def _prod_fixture(
    *,
    size: int,
    shape: tuple[int, ...],
    dtype: Any,
    axis: int | None = None,
    keepdims: bool = False,
) -> Callable[[], jax.Array]:
    values = np.arange(size, dtype=dtype).reshape(shape)

    def call() -> jax.Array:
        return jnp.prod(values, axis=axis, keepdims=keepdims)

    return call


@register_native_primitive(
    jaxpr_primitive=_PROD_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.prod.html",
    onnx=[
        {
            "component": "ReduceProd",
            "doc": "https://onnx.ai/onnx/operators/onnx__ReduceProd.html",
        }
    ],
    since="0.8.0",
    context="primitives.jnp",
    component="prod",
    testcases=[
        {
            "testcase": "basic_prod",
            "callable": construct_and_call(
                _prod_fixture, size=12, shape=(3, 4), dtype=with_requested_dtype()
            ),
            "input_values": [],
            "expected_output_shapes": [()],
            "expected_output_dtypes": [with_requested_dtype()],
            "post_check_onnx_graph": EG(
                ["ReduceProd"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "prod_with_axis",
            "callable": construct_and_call(
                _prod_fixture,
                size=60,
                shape=(3, 4, 5),
                axis=1,
                dtype=with_requested_dtype(),
            ),
            "input_values": [],
            "expected_output_shapes": [(3, 5)],
            "expected_output_dtypes": [with_requested_dtype()],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {1: {"const": 1.0}},
                        "path": "ReduceProd:3x5",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "prod_with_keepdims",
            "callable": construct_and_call(
                _prod_fixture,
                size=12,
                shape=(3, 4),
                axis=0,
                keepdims=True,
                dtype=with_requested_dtype(),
            ),
            "input_values": [],
            "expected_output_shapes": [(1, 4)],
            "expected_output_dtypes": [with_requested_dtype()],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {1: {"const": 0.0}},
                        "path": "ReduceProd:1x4",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_prod_basic",
            "callable": lambda x: jnp.prod(x),
            "input_shapes": [(3, 4)],
            "post_check_onnx_graph": EG(
                ["ReduceProd"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_prod_axis",
            "callable": lambda x: jnp.prod(x, axis=1),
            "input_shapes": [(3, 4, 5)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {1: {"const": 1.0}},
                        "path": "ReduceProd:3x5",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_prod_keepdims",
            "callable": lambda x: jnp.prod(x, axis=0, keepdims=True),
            "input_shapes": [(3, 4)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {1: {"const": 0.0}},
                        "path": "ReduceProd:1x4",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "prod_grad_issue_batch_diff_rules",
            "callable": lambda x: jax.grad(lambda y: jnp.sum(jnp.prod(y, axis=1)))(x),
            "input_values": [
                np.asarray(
                    [[0.0, 2.0, 3.0], [4.0, 0.0, 6.0]],
                    dtype=np.float32,
                )
            ],
            "run_only_f32_variant": True,
        },
        {
            "testcase": "prod_vmap_batching",
            "callable": lambda x: jax.vmap(jnp.prod)(x),
            "input_shapes": [(3, 4)],
        },
    ],
)
class JnpProdPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _PROD_PRIM
    _FUNC_NAME: ClassVar[str] = "prod"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        x: AbstractValue,
        *,
        axes: Sequence[int] | None = None,
        axes_is_tuple: bool = False,  # ignored, kept for signature symmetry
        dtype: np.dtype[Any] | type | None = None,
        keepdims: bool = False,
        initial: ArrayLike | None = None,
        where: bool = True,
    ) -> ShapedArray:
        if initial is not None:
            raise NotImplementedError(
                "jnp.prod with 'initial' is not supported in ONNX lowering"
            )
        if where is not True:
            raise NotImplementedError(
                "jnp.prod with 'where' mask is not supported in ONNX lowering"
            )

        ndim = len(x.shape)
        out_dtype = np.dtype(dtype) if dtype is not None else np.dtype(x.dtype)

        if axes is None:
            axes_tuple = tuple(range(ndim))
        else:
            axes_tuple = tuple(
                int(ax) % ndim if ndim and int(ax) < 0 else int(ax) for ax in axes
            )

        if axes is None:
            if keepdims:
                out_shape = tuple(1 for _ in range(ndim))
            else:
                out_shape = ()
        else:
            if keepdims:
                out_shape = tuple(
                    1 if i in axes_tuple else dim for i, dim in enumerate(x.shape)
                )
            else:
                out_shape = tuple(
                    dim for i, dim in enumerate(x.shape) if i not in axes_tuple
                )

        return ShapedArray(out_shape, out_dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_reduction(ctx, eqn, op_type="ReduceProd", allow_dtype_param=True)

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        storage_slot = f"__orig_impl__{cls._FUNC_NAME}"

        def _make_value(
            orig: Callable[..., jax.Array] | None,
        ) -> Callable[..., jax.Array]:
            if orig is None:
                raise RuntimeError("Original jnp.prod not found for monkey patching")
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(
                a: ArrayLike,
                axis: int | _Seq[int] | None = None,
                dtype: np.dtype[Any] | type | None = None,
                keepdims: bool = False,
                *,
                initial: ArrayLike | None = None,
                where: bool = True,
            ) -> jax.Array:
                if initial is not None:
                    raise NotImplementedError(
                        "jnp.prod with 'initial' is not supported for ONNX export"
                    )
                if where is not True:
                    raise NotImplementedError(
                        "jnp.prod with 'where' is not supported for ONNX export"
                    )
                axes_param: tuple[int, ...] | None = None
                axes_is_tuple = False
                if axis is not None:
                    if isinstance(axis, _Seq) and not isinstance(axis, (str, bytes)):
                        axes_param = tuple(int(ax) for ax in axis)
                        axes_is_tuple = True
                    else:
                        axes_param = (int(axis),)
                        axes_is_tuple = False
                x = jnp.asarray(a)
                # JAX widens small integers and booleans before it multiplies.
                result = jax.eval_shape(lambda v: orig(v, dtype=dtype), x).dtype
                return cls._PRIM.bind(
                    x.astype(result),
                    axes=axes_param,
                    axes_is_tuple=axes_is_tuple,
                    dtype=None,
                    keepdims=keepdims,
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


@JnpProdPlugin._PRIM.def_impl
def _prod_impl(
    a: ArrayLike,
    *,
    axes: tuple[int, ...] | None = None,
    axes_is_tuple: bool = False,
    dtype: np.dtype[Any] | type | None = None,
    keepdims: bool = False,
    initial: ArrayLike | None = None,
    where: bool = True,
) -> jax.Array:
    if initial is not None:
        raise NotImplementedError(
            "jnp.prod with 'initial' is not supported for ONNX export"
        )
    if where is not True:
        raise NotImplementedError(
            "jnp.prod with 'where' is not supported for ONNX export"
        )

    try:
        orig = get_orig_impl(JnpProdPlugin._PRIM, JnpProdPlugin._FUNC_NAME)
    except RuntimeError:
        orig = jnp.prod

    axis_arg: int | tuple[int, ...] | None = None
    if axes is not None:
        axis_vals = tuple(int(ax) for ax in axes)
        axis_arg = axis_vals if axes_is_tuple else axis_vals[0]

    return orig(jnp.asarray(a), axis=axis_arg, dtype=dtype, keepdims=keepdims)


JnpProdPlugin._PRIM.def_abstract_eval(JnpProdPlugin.abstract_eval)


BatchDim: TypeAlias = int | None


def _prod_batch_rule(
    batched_args: tuple[jax.Array, ...],
    batch_dims: tuple[BatchDim, ...],
    *,
    axes: tuple[int, ...] | None = None,
    axes_is_tuple: bool = False,
    dtype: np.dtype[Any] | type | None = None,
    keepdims: bool = False,
) -> tuple[jax.Array, BatchDim]:
    (operand,), (bdim,) = batched_args, batch_dims
    if bdim is None:
        out = JnpProdPlugin._PRIM.bind(
            operand,
            axes=axes,
            axes_is_tuple=axes_is_tuple,
            dtype=dtype,
            keepdims=keepdims,
        )
        return out, None

    axis_size = operand.shape[bdim]
    operand = batching.bdim_at_front(operand, bdim, axis_size)

    slice_rank = operand.ndim - 1
    if axes is None:
        axes_full = tuple(range(1, operand.ndim))
        axes_is_tuple = True
    else:
        axes_norm = tuple(int(ax) % slice_rank for ax in axes)
        axes_full = tuple(ax + 1 for ax in axes_norm)
        axes_is_tuple = True

    out = JnpProdPlugin._PRIM.bind(
        operand,
        axes=axes_full,
        axes_is_tuple=axes_is_tuple,
        dtype=dtype,
        keepdims=keepdims,
    )
    return out, 0


batching.primitive_batchers[JnpProdPlugin._PRIM] = _prod_batch_rule


def _normalize_reduction_axes(
    axes: tuple[int, ...] | None, rank: int
) -> tuple[int, ...]:
    if axes is None:
        return tuple(range(rank))
    if rank == 0:
        return ()
    normalized = tuple((int(ax) + rank) % rank for ax in axes)
    # Keep a stable unique ordering for squeeze/reduction usage.
    return tuple(sorted(dict.fromkeys(normalized)))


def _prod_jvp_rule(
    primals: tuple[jax.Array, ...],
    tangents: tuple[jax.Array, ...],
    *,
    axes: tuple[int, ...] | None = None,
    axes_is_tuple: bool = False,
    dtype: np.dtype[Any] | type | None = None,
    keepdims: bool = False,
) -> tuple[jax.Array, jax.Array]:
    (x,) = primals
    (x_dot,) = tangents
    x_dot = ad.instantiate_zeros(x_dot)

    primal_out = JnpProdPlugin._PRIM.bind(
        x,
        axes=axes,
        axes_is_tuple=axes_is_tuple,
        dtype=dtype,
        keepdims=keepdims,
    )

    reduction_axes = _normalize_reduction_axes(axes, x.ndim)
    if not reduction_axes:
        tangent_out = jax.lax.convert_element_type(x_dot, primal_out.dtype)
        return primal_out, tangent_out

    zero = jnp.asarray(0.0, dtype=primal_out.dtype)
    x_cast = jax.lax.convert_element_type(x, primal_out.dtype)
    x_dot_cast = jax.lax.convert_element_type(x_dot, primal_out.dtype)
    is_zero = jax.lax.eq(x_cast, zero)

    y_keep = JnpProdPlugin._PRIM.bind(
        x,
        axes=axes,
        axes_is_tuple=axes_is_tuple,
        dtype=dtype,
        keepdims=True,
    )

    safe_x = jax.lax.select(is_zero, jnp.ones_like(x_cast), x_cast)
    safe_ratio = jax.lax.select(
        is_zero, jnp.zeros_like(x_dot_cast), jax.lax.div(x_dot_cast, safe_x)
    )
    tangent_no_zero = jax.lax.mul(
        y_keep,
        jnp.sum(safe_ratio, axis=reduction_axes, keepdims=True),
    )

    nonzero_prod = JnpProdPlugin._PRIM.bind(
        safe_x,
        axes=axes,
        axes_is_tuple=axes_is_tuple,
        dtype=dtype,
        keepdims=True,
    )
    tangent_zero_terms = jnp.sum(
        jax.lax.select(is_zero, x_dot_cast, jnp.zeros_like(x_dot_cast)),
        axis=reduction_axes,
        keepdims=True,
    )
    tangent_one_zero = jax.lax.mul(nonzero_prod, tangent_zero_terms)

    zero_count = jnp.sum(
        jax.lax.convert_element_type(is_zero, jnp.int32),
        axis=reduction_axes,
        keepdims=True,
    )
    tangent_keep = jax.lax.select(
        jax.lax.eq(zero_count, 0),
        tangent_no_zero,
        jax.lax.select(
            jax.lax.eq(zero_count, 1), tangent_one_zero, jnp.zeros_like(tangent_no_zero)
        ),
    )

    if keepdims:
        tangent_out = tangent_keep
    else:
        tangent_out = jax.lax.squeeze(tangent_keep, reduction_axes)

    return primal_out, tangent_out


register_jvp_rule(JnpProdPlugin._PRIM, _prod_jvp_rule)
