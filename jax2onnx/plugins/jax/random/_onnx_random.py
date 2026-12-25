# jax2onnx/plugins/jax/random/_onnx_random.py

"""Random numbers from the operators of ONNX, which ignore the key.

The nodes have no ``seed``. Two nodes with the same seed give the same numbers, also
if they stand for different keys or for two calls of one function.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np
import onnx_ir as ir

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx.plugins.jax.lax._index_utils import (
    _builder_op,
    _const_i64,
    _lower_i64_vector,
)

# A float32 number in [0, 1) has 24 random bits. Take 16 of them from each number.
_PART: Final[int] = 2**16
# With an odd factor for the second number, all integers stay equally likely. A large
# factor lets this number change the high bits, too.
_SPREAD: Final[int] = 40503


def draw(
    ctx: LoweringContextProtocol,
    op_type: str,
    shape: Sequence[Any],
    dtype: ir.DataType,
) -> ir.Value:
    """Draw numbers with ``RandomUniform`` or ``RandomNormal``."""
    drawn = dtype if dtype == ir.DataType.DOUBLE else ir.DataType.FLOAT
    attributes: dict[str, Any] = {"dtype": int(drawn.value)}
    inputs: list[ir.Value] = []
    static = [size for size in shape if isinstance(size, int)]
    if len(static) == len(shape):
        attributes["shape"] = ir.AttrInt64s("shape", static)
    else:
        sizes = _lower_i64_vector(ctx, shape, "random_shape")
        inputs = [
            _builder_op(
                ctx,
                "ConstantOfShape",
                [sizes],
                name_hint="random_template",
                dtype=ir.DataType.FLOAT,
                shape=shape,
            )
        ]
        op_type += "Like"
    numbers = _builder_op(
        ctx,
        op_type,
        inputs,
        name_hint="random_numbers",
        dtype=drawn,
        shape=shape,
        attributes=attributes,
    )
    return cast_value_to_dtype(ctx, numbers, dtype, name_hint="random_numbers_cast")


def uniform_numbers(
    ctx: LoweringContextProtocol, shape: Sequence[Any], dtype: ir.DataType
) -> ir.Value:
    """Draw independent numbers in [0, 1).

    ONNX Runtime gives neighbouring nodes neighbouring seeds, and then their first
    numbers are almost equal. So draw more numbers, and leave the first ones out.
    """
    if shape:
        drawn = draw(ctx, "RandomUniform", (shape[0] + 1, *shape[1:]), dtype)
        ends = np.iinfo(np.int64).max
        bounds = [_const_i64(ctx, [value], "random_slice") for value in (1, ends, 0)]
        inputs, op_type = [drawn, *bounds], "Slice"
    else:
        drawn = draw(ctx, "RandomUniform", (2,), dtype)
        inputs, op_type = [drawn, _const_i64(ctx, 1, "random_index")], "Gather"
    return _builder_op(
        ctx, op_type, inputs, name_hint="random_uniform", dtype=dtype, shape=shape
    )


def uniform_bits(
    ctx: LoweringContextProtocol, shape: Sequence[Any], dtype: np.dtype[Any]
) -> ir.Value:
    """Draw unsigned integers in which every bit is random."""
    is_long = dtype.itemsize == 8
    weights = [_PART, _SPREAD]
    if is_long:
        weights += [weight << 32 for weight in weights]
    word, numpy_word = (
        (ir.DataType.UINT64, np.uint64) if is_long else (ir.DataType.UINT32, np.uint32)
    )
    drawn_shape = (*shape, len(weights))
    numbers = draw(ctx, "RandomUniform", drawn_shape, ir.DataType.FLOAT)
    scale = ctx.builder.add_initializer_from_scalar(
        name=ctx.fresh_name("random_scale"), value=np.asarray(_PART, np.float32)
    )
    scaled = _builder_op(
        ctx,
        "Mul",
        [numbers, scale],
        name_hint="random_scaled",
        dtype=ir.DataType.FLOAT,
        shape=drawn_shape,
    )
    parts = cast_value_to_dtype(ctx, scaled, word, name_hint="random_parts")
    factors = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name("random_weights"), array=np.asarray(weights, numpy_word)
    )
    bits = _builder_op(
        ctx,
        "MatMul",
        [parts, factors],
        name_hint="random_bits",
        dtype=word,
        shape=shape,
    )
    target = numpy_dtype_to_ir(dtype)
    return cast_value_to_dtype(ctx, bits, target, name_hint="random_bits_narrow")
