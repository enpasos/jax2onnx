# jax2onnx/plugins/_utils.py

from __future__ import annotations

from typing import Sequence

import numpy as np
import onnx_ir as ir

from jax2onnx.converter.typing_support import (
    LoweringContextProtocol,
    NativeLoweringContext,
)
from jax2onnx.ir_utils import const_value_to_numpy, ir_dtype_to_numpy
from jax2onnx.plugins._loop_extent_meta import propagate_axis0_override


def cast_value_to_dtype(
    ctx: NativeLoweringContext,
    value: ir.Value,
    dtype: ir.DataType,
    *,
    name_hint: str,
) -> ir.Value:
    """Cast this consumer's operand without changing its source binding."""
    if value.dtype == dtype:
        return value
    output = ir.Value(
        name=ctx.fresh_name(name_hint),
        type=ir.TensorType(dtype),
        shape=value.shape,
    )
    result: ir.Value = ctx.builder.op(
        "Cast", [value], {"to": int(dtype.value)}, output=output
    )
    propagate_axis0_override(value, result)
    return result


def matrix_product(
    ctx: LoweringContextProtocol, a: ir.Value, b: ir.Value, *, name: str
) -> ir.Value:
    """Multiply ``a`` and ``b`` like ``MatMul``.

    A floating-point product with a vector is an ``Einsum``. ONNX Runtime combines a
    ``Transpose`` and such a ``MatMul`` into an operator that ignores the
    transposition (see "ONNX Runtime kernel gaps" in the dependency guide).
    """
    output = ir.Value(name=name)
    if (
        a.shape is None
        or b.shape is None
        or 1 not in (len(a.shape), len(b.shape))
        or a.dtype is None
        or not a.dtype.is_floating_point()
    ):
        product: ir.Value = ctx.builder.op("MatMul", [a, b], output=output)
        return product
    batch = "abcdefgh"[: max(len(a.shape), len(b.shape), 2) - 2]
    rows = "i" if len(a.shape) > 1 else ""
    columns = "k" if len(b.shape) > 1 else ""
    left = f"{batch if rows else ''}{rows}j"
    right = f"{batch if columns else ''}j{columns}"
    equation = f"{left},{right}->{batch}{rows}{columns}"
    product = ctx.builder.op("Einsum", [a, b], {"equation": equation}, output=output)
    return product


def cast_param_like(
    ctx: LoweringContextProtocol,
    param: ir.Value,
    like: ir.Value,
    name_hint: str = "param_cast",
) -> ir.Value:
    """
    If `param`'s dtype differs from `like`'s dtype, cast `param` to `like`'s
    dtype. Returns a consumer-local value without changing either original
    binding or a shared constant's payload.

    Both dtypes are known here, so the conversion is a Cast at every opset and
    never a CastLike. ONNX Runtime before 1.30 aborts while creating a session
    for a CastLike that widens a float16 constant to float32 (see "ONNX Runtime
    kernel gaps" in the dependency guide); it folds the equivalent Cast.

    Safe to call when dtypes are unknown (no-op). Preserves shape.
    """
    p_dt = param.dtype
    l_dt = like.dtype
    if p_dt is None or l_dt is None or p_dt == l_dt:
        return param

    return cast_value_to_dtype(ctx, param, l_dt, name_hint=name_hint)


def _is_stored_constant(value: ir.Value) -> bool:
    """Exclude overridable inputs and inferred constants on runtime nodes."""
    if value.const_value is None or value.is_graph_input() or value.graph is None:
        return False
    producer = value.producer()
    if producer is None:
        return value.is_initializer()
    return (
        producer.graph is value.graph
        and producer.op_type == "Constant"
        and producer.domain == ""
        and not producer.overload
        and not producer.inputs
        and not any(attribute.is_ref() for attribute in producer.attributes.values())
    )


def inline_reshape_initializer(
    ctx: LoweringContextProtocol,
    val: ir.Value,
    new_shape: tuple[int, ...],
    name_hint: str,
) -> ir.Value:
    """
    Return a graph-local constant view, reusing the same source/shape pair.

    Returning ``val`` signals that the caller must emit a runtime Reshape. Even
    an unchanged constant shape therefore gets a distinct derived value on its
    first use. Equal payloads from different source values remain independent.
    """
    if not _is_stored_constant(val):
        return val  # not a constant → caller must insert a Reshape node

    graph = ctx.builder.graph
    cache = ctx.builder.reshaped_initializers
    key = (val, new_shape)
    cached = cache.get(key)
    if cached is not None and cached.graph is graph and _is_stored_constant(cached):
        return cached

    arr = const_value_to_numpy(val)
    if arr is None:
        return val

    np_arr = np.asarray(arr).reshape(new_shape)
    # Preserve dtype from the original value when available
    target_dtype = val.dtype
    target_np_dtype = ir_dtype_to_numpy(target_dtype, default=None)
    if target_np_dtype is not None:
        np_arr = np_arr.astype(target_np_dtype, copy=False)

    initializer: ir.Value = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name(name_hint), array=np_arr
    )
    tensor = initializer.const_value
    if tensor is not None and val.const_value is not None:
        tensor.metadata_props.update(val.const_value.metadata_props)
        tensor.doc_string = val.const_value.doc_string
    initializer.metadata_props.update(val.metadata_props)
    initializer.doc_string = val.doc_string
    cache[key] = initializer
    return initializer


def normalize_builder_outputs(
    outputs: ir.Value | Sequence[ir.Value],
) -> tuple[ir.Value, ...]:
    """
    Normalize ONNX IR builder outputs to a tuple of values.

    The underlying builder collapses op results to a bare ``ir.Value`` whenever
    the requested output arity is 1, even if the caller passed a one-element
    ``_outputs`` sequence. Multi-result lowerings that iterate over the builder
    result should use this helper so the single-output edge case behaves like
    the general multi-output path.
    """

    if isinstance(outputs, ir.Value):
        return (outputs,)
    return tuple(outputs)
