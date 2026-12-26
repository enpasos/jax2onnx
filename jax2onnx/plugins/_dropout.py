# jax2onnx/plugins/_dropout.py

"""Shared decision between the ONNX ``Dropout`` operator and JAX's own dropout."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
from jax.interpreters import batching
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn, Primitive, Tracer
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins._runtime_flags import is_runtime_flag
from jax2onnx.plugins.jax.lax._index_utils import _builder_op, _lower_i64_vector
from jax2onnx.plugins.jax.random._prng_mode import threefry_enabled


def uses_onnx_dropout(flag_name: str, inference: object, *, call_time: bool) -> bool:
    """Whether a dropout call becomes an ONNX ``Dropout`` node.

    In inference mode the node is the identity. In training mode it draws a mask
    of its own, so the result does not follow the JAX key. That happens only if
    the caller asked for it: with ``prng_mode="onnx"``, or by making the flag an
    input of the exported model. Otherwise the framework's own dropout is
    traced and reproduces JAX for the same key.
    """
    if is_runtime_flag(flag_name if call_time else "", inference):
        return True
    if inference is None or bool(inference):
        # Without a flag the framework reports what is missing.
        return inference is not None
    return not threefry_enabled()


def require_inference(rate: float, inference: Any) -> None:
    """Raise an error if a dropout that can be active is evaluated during the export."""
    traced = isinstance(inference, Tracer)
    if rate != 0 and (traced or not bool(inference)):
        raise NotImplementedError(
            "The random numbers of an ONNX Dropout are not known during the export. "
            + (
                "Pass True or False as its flag, not an array."
                if traced
                else "Use prng_mode='threefry' for dropout in a derivative or a "
                "compile-time calculation."
            )
        )


def _evaluate(x: jax.Array, inference: Any, *, rate: float, **params: Any) -> jax.Array:
    """Evaluate a dropout primitive outside of the traced program."""
    require_inference(rate, inference)
    return x


def register_dropout_primitive(primitive: Primitive) -> None:
    """Define how a dropout primitive is evaluated and batched."""

    def batch(
        operands: Sequence[Any], axes: Sequence[int | None], **params: Any
    ) -> tuple[Any, int | None]:
        x, flag = operands
        batch_axis, flag_axis = axes
        if flag_axis is not None:
            raise NotImplementedError(
                "The inference flag of a dropout must be the same for the whole batch."
            )
        if batch_axis is not None and params.get("broadcast_dims"):
            rank = x.ndim - 1
            positions = [axis % rank for axis in params["broadcast_dims"]]
            params["broadcast_dims"] = tuple(
                axis + (axis >= batch_axis) for axis in positions
            )
        return primitive.bind(x, flag, **params), batch_axis

    primitive.def_impl(_evaluate)
    batching.primitive_batchers[primitive] = batch


def lower_dropout(
    ctx: LoweringContextProtocol,
    eqn: JaxprEqn,
    *,
    flag_name: str,
    rate: float,
    call_time: bool,
    broadcast_dims: Sequence[int] = (),
) -> None:
    """Emit ``Dropout`` for a primitive with an array and an inference flag."""
    x_var, flag_var = eqn.invars
    x = ctx.get_value_for_var(x_var)
    shape = tuple(x_var.aval.shape)
    constant = ctx.try_evaluate_const(flag_var)
    flag = flag_value(ctx, flag_name if call_time else "", flag_var)
    if flag is None:
        training = ctx.builder.add_initializer_from_scalar(
            name=ctx.fresh_name("training"),
            value=np.asarray(not constant, dtype=np.bool_),
        )
    else:
        training = _builder_op(
            ctx, "Not", [flag], name_hint="training", dtype=ir.DataType.BOOL, shape=()
        )
    if flag is None and constant:
        result = _builder_op(
            ctx,
            "Dropout",
            [x, _ratio(ctx, rate), training],
            name_hint="dropout_out",
            dtype=x.dtype,
            shape=shape,
        )
    else:
        result = active_dropout(
            ctx, x, shape, rate=rate, training=training, broadcast_dims=broadcast_dims
        )
    ctx.bind_value_for_var(eqn.outvars[0], result)


def _ratio(ctx: LoweringContextProtocol, rate: float) -> ir.Value:
    return ctx.builder.add_initializer_from_scalar(
        name=ctx.fresh_name("ratio"), value=np.asarray(rate, dtype=np.float32)
    )


def flag_value(ctx: LoweringContextProtocol, name: str, var: Any) -> ir.Value | None:
    """The value of a flag that the model decides about, or None if it is fixed."""
    constant = ctx.try_evaluate_const(var)
    if constant is None:
        return ctx.get_value_for_var(var)
    if _is_model_input(ctx, name, bool(constant)):
        return ctx.ensure_external_flag(name, None)
    return None


def _is_model_input(ctx: LoweringContextProtocol, name: str, value: bool) -> bool:
    """Whether the caller of ``to_onnx`` made the flag an input of the model.

    The trace contains only the value of the flag. A call with the other value,
    such as a dropout that is always active, has a flag of its own.
    """
    literals = ctx._call_input_param_literals
    return (
        ctx._promote_call_input_params
        and name in literals
        and bool(literals[name]) == value
    )


def active_dropout(
    ctx: LoweringContextProtocol,
    x: ir.Value,
    shape: Sequence[Any],
    *,
    rate: float,
    training: ir.Value,
    broadcast_dims: Sequence[int] = (),
) -> ir.Value:
    """Emit a dropout that can drop elements when the model runs.

    With ``broadcast_dims``, all elements along these axes share a mask entry. The
    ONNX operator draws a number for every element of its input. So it gets an
    array of ones with one element per mask entry, which also carries the scale.
    """
    if not broadcast_dims:
        return _dropout_with_mask(ctx, x, shape, rate=rate, training=training)
    dtype = x.dtype
    if dtype is None:
        raise TypeError("Dropout needs a typed input")
    axes = {axis % len(shape) for axis in broadcast_dims}
    mask_shape = tuple(1 if axis in axes else dim for axis, dim in enumerate(shape))
    one = ctx.builder.add_initializer_from_scalar(
        name=ctx.fresh_name("dropout_one"), value=np.asarray(1, dtype=dtype.numpy())
    )
    ones = _builder_op(
        ctx,
        "Expand",
        [one, _lower_i64_vector(ctx, mask_shape, "dropout_mask_shape")],
        name_hint="dropout_ones",
        dtype=dtype,
        shape=mask_shape,
    )
    factors = _dropout_with_mask(ctx, ones, mask_shape, rate=rate, training=training)
    return _builder_op(
        ctx, "Mul", [x, factors], name_hint="dropout_out", dtype=dtype, shape=shape
    )


def _dropout_with_mask(
    ctx: LoweringContextProtocol,
    x: ir.Value,
    shape: Sequence[Any],
    *,
    rate: float,
    training: ir.Value,
) -> ir.Value:
    """Emit a ``Dropout`` that ONNX Runtime keeps.

    A default session of the versions 1.25 to 1.32 removes the node, even if its
    ``training_mode`` is true. It stays if another node reads the mask.
    """
    dtype = x.dtype
    if dtype is None:
        raise TypeError("Dropout needs a typed input")
    kept, mask = (
        ir.Value(name=ctx.fresh_name(name), type=ir.TensorType(element), shape=x.shape)
        for name, element in (("dropout_kept", dtype), ("mask", ir.DataType.BOOL))
    )
    ctx.builder.op_multi_out(
        "Dropout", [x, _ratio(ctx, rate), training], outputs=[kept, mask]
    )
    for value in (kept, mask):
        _stamp_type_and_shape(value, tuple(shape))
        _ensure_value_metadata(ctx, value)
    zero = ctx.builder.add_initializer_from_scalar(
        name=ctx.fresh_name("zero"), value=np.asarray(0, dtype=dtype.numpy())
    )
    return _builder_op(
        ctx,
        "Where",
        [mask, kept, zero],
        name_hint="dropout_out",
        dtype=dtype,
        shape=shape,
    )
