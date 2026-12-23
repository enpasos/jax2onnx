# jax2onnx/plugins/_dropout.py

"""Shared decision between the ONNX ``Dropout`` operator and JAX's own dropout."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import onnx_ir as ir

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._runtime_flags import is_runtime_flag
from jax2onnx.plugins.jax.lax._index_utils import _builder_op, _lower_i64_vector
from jax2onnx.plugins.jax.random._prng_mode import threefry_enabled


def uses_onnx_dropout(
    flag_name: str,
    inference: object,
    *,
    call_time: bool,
    broadcast_dims: Sequence[int] = (),
) -> bool:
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
    return not threefry_enabled() and not broadcast_dims


def shared_mask_dropout(
    ctx: LoweringContextProtocol,
    x: ir.Value,
    shape: Sequence[Any],
    *,
    broadcast_dims: Sequence[int],
    ratio: ir.Value,
    training: ir.Value,
) -> ir.Value:
    """Emit dropout with one mask entry for all elements along some axes.

    The ONNX operator draws a number for every element of its input. It gets an
    array of ones with one element per mask entry, which also carries the scale.
    """
    dtype = x.dtype
    if dtype is None:
        raise TypeError("Dropout needs a typed input")
    axes = {axis % len(shape) for axis in broadcast_dims}
    mask_shape = tuple(1 if axis in axes else dim for axis, dim in enumerate(shape))
    one = ctx.builder.add_initializer_from_scalar(
        name=ctx.fresh_name("dropout_one"), value=np.asarray(1, dtype=dtype.numpy())
    )
    # ONNX Runtime 1.32 skips a Dropout of constant data or cannot load it, so the
    # ones depend on an input of the model.
    start = _builder_op(
        ctx,
        "Where",
        [training, one, one],
        name_hint="dropout_one",
        dtype=dtype,
        shape=(),
    )
    ones = _builder_op(
        ctx,
        "Expand",
        [start, _lower_i64_vector(ctx, mask_shape, "dropout_mask_shape")],
        name_hint="dropout_ones",
        dtype=dtype,
        shape=mask_shape,
    )
    mask = _builder_op(
        ctx,
        "Dropout",
        [ones, ratio, training],
        name_hint="dropout_mask",
        dtype=dtype,
        shape=mask_shape,
    )
    return _builder_op(
        ctx,
        "Mul",
        [x, mask],
        name_hint="dropout_out",
        dtype=dtype,
        shape=shape,
    )
