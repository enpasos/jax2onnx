# jax2onnx/plugins/jax/numpy/interp.py

from __future__ import annotations

from functools import partial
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
from numpy.typing import ArrayLike


from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._positions import with_valid_positions
from jax2onnx.plugins.jax.numpy._common import (
    abstract_eval_via_jax,
    get_orig_impl,
    make_jnp_primitive,
)
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
    with_requested_dtype,
)


_INTERP_PRIM: Final = make_jnp_primitive("jax.numpy.interp")

BatchDim: TypeAlias = int | None


def _inexact_type(*operands: jax.Array) -> np.dtype[Any]:
    """The type in which JAX calculates; only 64-bit integers lead to float64."""
    dtype: np.dtype[Any] = np.dtype(jnp.result_type(*operands))
    if jnp.issubdtype(dtype, jnp.inexact):
        return dtype
    return np.dtype(np.float64 if dtype.itemsize == 8 else np.float32)


def _interp(
    x: jax.Array,
    xp: jax.Array,
    fp: jax.Array,
    *,
    known_xp: np.ndarray | None,
    known_fp: np.ndarray | None,
) -> jax.Array:
    """Interpolate like NumPy and the current JAX.

    ``known_xp`` and ``known_fp`` are the values of tables that are constants.
    """
    # JAX prepares the positions and the values in separate types.
    positions, values = _inexact_type(x, xp), _inexact_type(fp)
    x, xp, fp = x.astype(positions), xp.astype(positions), fp.astype(values)
    last = xp.shape[0] - 1

    def read(table: jax.Array, index: ArrayLike) -> jax.Array:
        return table.at[jnp.asarray(index)].get(
            mode="promise_in_bounds", wrap_negative_indices=False
        )

    def ends(table: jax.Array, known: np.ndarray | None) -> tuple[Any, Any]:
        if known is None:
            return read(table, 0), read(table, last)
        return tuple(jnp.asarray(known[index], table.dtype) for index in (0, last))

    interval = jnp.clip(jnp.sum(xp <= x[..., None], axis=-1) - 1, 0, last - 1)
    x0, x1 = read(xp, interval), read(xp, interval + 1)
    f0, f1 = read(fp, interval), read(fp, interval + 1)
    result = f0 + (x - x0) / (x1 - x0) * (f1 - f0)
    if not all(
        known is not None and np.isfinite(known).all() for known in (known_xp, known_fp)
    ):
        # Next to an infinite number, start at the other end of the interval.
        # A position of the table has its value, whatever the neighbours are.
        other = f1 + (x - x1) / (x1 - x0) * (f1 - f0)
        other = jnp.where(jnp.isnan(other) & (f0 == f1), f0, other)
        other = jnp.where(x == x0, f0, other)
        result = jnp.where(jnp.isnan(result) & (x == x), other, result)
    (x_first, x_last), (f_first, f_last) = ends(xp, known_xp), ends(fp, known_fp)
    result = jnp.where(x < x_first, f_first, result)
    # The last position belongs here, because the table can repeat it.
    return jnp.where(x >= x_last, f_last, result)


def _abstract_eval_via_orig(
    prim: Any,
    func_name: str,
    x: AbstractValue,
    xp: AbstractValue,
    fp: AbstractValue,
) -> ShapedArray:
    xp_shape = tuple(getattr(xp, "shape", ()))
    fp_shape = tuple(getattr(fp, "shape", ()))
    if len(xp_shape) != 1 or len(fp_shape) != 1:
        raise TypeError("jnp.interp lowering requires 1-D xp and fp")
    if not all(isinstance(dim, (int, np.integer)) for dim in xp_shape + fp_shape):
        raise TypeError("jnp.interp lowering requires static xp/fp lengths")
    if int(xp_shape[0]) != int(fp_shape[0]):
        raise TypeError("jnp.interp lowering requires xp and fp with equal length")
    if int(xp_shape[0]) < 2:
        raise ValueError("jnp.interp lowering requires at least two samples")

    orig = get_orig_impl(prim, func_name)
    out = abstract_eval_via_jax(orig, x, xp, fp)
    out_dtype = np.dtype(out.dtype)
    if np.issubdtype(out_dtype, np.complexfloating):
        raise TypeError("jnp.interp lowering does not support complex fp values")
    return out


@register_native_primitive(
    jaxpr_primitive=_INTERP_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.interp.html",
    onnx=[
        {
            "component": "LessOrEqual",
            "doc": "https://onnx.ai/onnx/operators/onnx__LessOrEqual.html",
        },
        {
            "component": "ReduceSum",
            "doc": "https://onnx.ai/onnx/operators/onnx__ReduceSum.html",
        },
        {"component": "Clip", "doc": "https://onnx.ai/onnx/operators/onnx__Clip.html"},
        {
            "component": "Gather",
            "doc": "https://onnx.ai/onnx/operators/onnx__Gather.html",
        },
        {"component": "Div", "doc": "https://onnx.ai/onnx/operators/onnx__Div.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.13.0",
    context="primitives.jnp",
    component="interp",
    testcases=[
        {
            "testcase": "jnp_interp_vector_default_bounds",
            "callable": lambda x, xp, fp: jnp.interp(x, xp, fp),
            "input_values": [
                np.asarray([-1.0, 0.0, 0.5, 1.0, 2.0, 4.0], dtype=np.float32),
                np.asarray([0.0, 1.0, 3.0], dtype=np.float32),
                np.asarray([0.0, 10.0, 30.0], dtype=np.float32),
            ],
            "expected_output_dtypes": [with_requested_dtype()],
            "post_check_onnx_graph": EG(
                [
                    "Gather:6",
                    "Div:6 -> Mul:6 -> Add:6",
                    "GreaterOrEqual:6 -> Where:6",
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_interp_matrix_values",
            "callable": lambda x, xp, fp: jnp.interp(x, xp, fp),
            "input_values": [
                np.asarray([[-1.0, 0.0, 0.5], [1.0, 2.0, 4.0]], dtype=np.float32),
                np.asarray([0.0, 1.0, 3.0], dtype=np.float32),
                np.asarray([0.0, 10.0, 30.0], dtype=np.float32),
            ],
            "expected_output_shapes": [(2, 3)],
            "expected_output_dtypes": [with_requested_dtype()],
        },
        {
            "testcase": "jnp_interp_integer_inputs",
            "callable": lambda x, xp, fp: jnp.interp(x, xp, fp),
            "input_values": [
                np.asarray([-1, 0, 1, 2, 4], dtype=np.int32),
                np.asarray([0, 1, 3], dtype=np.int32),
                np.asarray([0, 10, 30], dtype=np.int32),
            ],
            "expected_output_dtypes": [np.float32],
        },
    ],
)
class JnpInterpPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _INTERP_PRIM
    _FUNC_NAME: ClassVar[str] = "interp"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        x: AbstractValue,
        xp: AbstractValue,
        fp: AbstractValue,
    ) -> ShapedArray:
        return _abstract_eval_via_orig(
            JnpInterpPlugin._PRIM,
            JnpInterpPlugin._FUNC_NAME,
            x,
            xp,
            fp,
        )

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        _, xp, fp = eqn.invars
        interpolate = partial(
            _interp,
            known_xp=ctx.try_evaluate_const(xp),
            known_fp=ctx.try_evaluate_const(fp),
        )
        with with_valid_positions():
            lower_decomposition(ctx, eqn, interpolate)

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        storage_slot = f"__orig_impl__{cls._FUNC_NAME}"

        def _make_value(
            orig: Callable[..., jax.Array] | None,
        ) -> Callable[..., jax.Array]:
            if orig is None:
                raise RuntimeError("Original jnp.interp not found for monkey patching")
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(
                x: ArrayLike,
                xp: ArrayLike,
                fp: ArrayLike,
                left: ArrayLike | str | None = None,
                right: ArrayLike | str | None = None,
                period: ArrayLike | None = None,
            ) -> jax.Array:
                if (
                    period is not None
                    or isinstance(left, str)
                    or isinstance(right, str)
                    or jnp.iscomplexobj(fp)
                ):
                    return orig(x, xp, fp, left=left, right=right, period=period)
                x, xp, fp = map(_narrowed, (x, xp, fp))
                result = cls._PRIM.bind(x, xp, fp)
                if left is not None:
                    result = jnp.where(x < xp[0], left, result)
                if right is not None:
                    result = jnp.where(x > xp[-1], right, result)
                return cast(jax.Array, result)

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


def _narrowed(value: ArrayLike) -> jax.Array:
    """Narrow 64 bits outside of x64 mode, as JAX does. A number stays weakly typed."""
    array = jnp.asarray(value)
    dtype = jax.dtypes.canonicalize_dtype(array.dtype)
    return array if array.dtype == dtype else array.astype(dtype)


@JnpInterpPlugin._PRIM.def_impl
def _interp_impl(x: object, xp: object, fp: object) -> jax.Array:
    orig = get_orig_impl(JnpInterpPlugin._PRIM, JnpInterpPlugin._FUNC_NAME)
    return cast(jax.Array, orig(x, xp, fp))


def _interp_batch_rule(
    batched_args: tuple[jax.Array, ...],
    batch_dims: tuple[BatchDim, ...],
) -> tuple[jax.Array, BatchDim]:
    x, xp, fp = batched_args
    x_bdim, xp_bdim, fp_bdim = batch_dims
    if xp_bdim is not None or fp_bdim is not None:
        raise NotImplementedError("vmap over jnp.interp xp/fp is not supported")
    result = JnpInterpPlugin._PRIM.bind(x, xp, fp)
    return result, x_bdim


batching.primitive_batchers[JnpInterpPlugin._PRIM] = _interp_batch_rule
