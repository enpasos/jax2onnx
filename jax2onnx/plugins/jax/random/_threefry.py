# jax2onnx/plugins/jax/random/_threefry.py

"""Threefry-2x32 built from integer ONNX operators.

JAX's default PRNG is Threefry-2x32 (20 rounds) with the partitionable counter
layout. It is a pure function of a ``uint32[2]`` key and ``uint32`` counters,
so it maps onto ``Add``, ``BitShift``, ``BitwiseOr`` and ``BitwiseXor`` (opset
18+) with no stateful random operator.
"""

from __future__ import annotations

import math
from typing import Any, Final, Sequence, cast

import jax
import numpy as np
import onnx_ir as ir

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import DimInput, _stamp_type_and_shape

_U32: Final[ir.DataType] = ir.DataType.UINT32
_ROTATIONS: Final[tuple[tuple[int, int, int, int], ...]] = (
    (13, 15, 26, 6),
    (17, 29, 16, 24),
)
_KS_PARITY: Final[int] = 0x1BD11BDA

Shape = tuple[DimInput, ...]


def require_partitionable() -> None:
    if not bool(jax.config.jax_threefry_partitionable):
        raise NotImplementedError(
            "prng_mode='threefry' reproduces JAX with "
            "jax_threefry_partitionable=True (the JAX default). Enable it, or "
            "export with prng_mode='onnx'."
        )


def static_shape(shape: Sequence[Any], what: str) -> tuple[int, ...]:
    dims: list[int] = []
    for dim in shape:
        if not isinstance(dim, (int, np.integer)):
            raise NotImplementedError(
                f"{what} with prng_mode='threefry' requires static shapes; "
                f"got {tuple(shape)}"
            )
        dims.append(int(dim))
    return tuple(dims)


def _typed(value: ir.Value, dtype: ir.DataType, shape: Shape) -> ir.Value:
    value.type = ir.TensorType(dtype)
    _stamp_type_and_shape(value, shape)
    return value


def _broadcast(a: Shape, b: Shape) -> Shape:
    broadcast: Shape = tuple(np.broadcast_shapes(cast(Any, a), cast(Any, b)))
    return broadcast


def const_u32(ctx: LoweringContextProtocol, array: Any, name_hint: str) -> ir.Value:
    arr = np.asarray(array, dtype=np.uint32)
    value: ir.Value = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name(name_hint), array=arr
    )
    return value


def _binary(
    ctx: LoweringContextProtocol,
    op: str,
    a: ir.Value,
    b: ir.Value,
    shape: Shape,
    name_hint: str,
    **attrs: Any,
) -> ir.Value:
    builder_op = getattr(ctx.builder, op)
    out = cast(
        ir.Value,
        builder_op(a, b, _outputs=[ctx.fresh_name(name_hint)], **attrs),
    )
    return _typed(out, _U32, shape)


def key_halves(
    ctx: LoweringContextProtocol, key: ir.Value, batch_shape: Shape
) -> tuple[ir.Value, ir.Value]:
    """Split a ``uint32[..., 2]`` key into its two words of shape ``batch_shape``."""
    halves: list[ir.Value] = []
    for index in (0, 1):
        idx = ctx.builder.add_initializer_from_array(
            name=ctx.fresh_name("threefry_key_index"),
            array=np.asarray(index, dtype=np.int64),
        )
        half = cast(
            ir.Value,
            ctx.builder.Gather(
                key, idx, axis=-1, _outputs=[ctx.fresh_name(f"threefry_k{index}")]
            ),
        )
        halves.append(_typed(half, _U32, batch_shape))
    return halves[0], halves[1]


def expand_trailing(
    ctx: LoweringContextProtocol, value: ir.Value, shape: Shape, extra: int
) -> tuple[ir.Value, Shape]:
    """Append ``extra`` unit axes so ``value`` broadcasts against trailing dims."""
    if extra == 0:
        return value, shape
    axes = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name("threefry_axes"),
        array=np.arange(len(shape), len(shape) + extra, dtype=np.int64),
    )
    new_shape: Shape = tuple(shape) + (1,) * extra
    out = cast(
        ir.Value,
        ctx.builder.Unsqueeze(value, axes, _outputs=[ctx.fresh_name("threefry_bk")]),
    )
    return _typed(out, _U32, new_shape), new_shape


def iota_2x32(
    ctx: LoweringContextProtocol, shape: tuple[int, ...]
) -> tuple[ir.Value, ir.Value]:
    """Row-major element index of ``shape`` as (high word, low word) constants."""
    size = math.prod(shape)
    if size > 2**64:
        raise NotImplementedError("threefry counters are limited to 2**64 elements")
    index: np.ndarray[Any, np.dtype[np.uint64]] = np.arange(
        size, dtype=np.uint64
    ).reshape(shape)
    hi = (index >> np.uint64(32)).astype(np.uint32)
    lo = (index & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    return const_u32(ctx, hi, "threefry_count_hi"), const_u32(
        ctx, lo, "threefry_count_lo"
    )


def threefry2x32(
    ctx: LoweringContextProtocol,
    k0: ir.Value,
    k1: ir.Value,
    key_shape: Shape,
    x0: ir.Value,
    x1: ir.Value,
    count_shape: Shape,
) -> tuple[ir.Value, ir.Value, Shape]:
    """Threefry-2x32 (20 rounds), elementwise over broadcast key and counters."""
    shape = _broadcast(key_shape, count_shape)

    k2 = _binary(ctx, "BitwiseXor", k0, k1, key_shape, "threefry_k01")
    k2 = _binary(
        ctx,
        "BitwiseXor",
        k2,
        const_u32(ctx, _KS_PARITY, "threefry_parity"),
        key_shape,
        "threefry_k2",
    )
    ks = (k0, k1, k2)
    shift_consts = {
        d: (
            const_u32(ctx, d, "threefry_rot"),
            const_u32(ctx, 32 - d, "threefry_rot_rev"),
        )
        for d in sorted({d for rots in _ROTATIONS for d in rots})
    }

    def rotl(x: ir.Value, d: int) -> ir.Value:
        left_amt, right_amt = shift_consts[d]
        left = _binary(
            ctx, "BitShift", x, left_amt, shape, "threefry_shl", direction="LEFT"
        )
        right = _binary(
            ctx, "BitShift", x, right_amt, shape, "threefry_shr", direction="RIGHT"
        )
        return _binary(ctx, "BitwiseOr", left, right, shape, "threefry_rotl")

    y0 = _binary(ctx, "Add", x0, ks[0], shape, "threefry_x0")
    y1 = _binary(ctx, "Add", x1, ks[1], shape, "threefry_x1")
    for i in range(5):
        for r in _ROTATIONS[i % 2]:
            y0 = _binary(ctx, "Add", y0, y1, shape, "threefry_mix")
            y1 = rotl(y1, r)
            y1 = _binary(ctx, "BitwiseXor", y0, y1, shape, "threefry_xor")
        y0 = _binary(ctx, "Add", y0, ks[(i + 1) % 3], shape, "threefry_inj0")
        y1 = _binary(ctx, "Add", y1, ks[(i + 2) % 3], shape, "threefry_inj1")
        y1 = _binary(
            ctx,
            "Add",
            y1,
            const_u32(ctx, i + 1, "threefry_round"),
            shape,
            "threefry_inj1c",
        )
    return y0, y1, shape


def stack_key(
    ctx: LoweringContextProtocol,
    y0: ir.Value,
    y1: ir.Value,
    shape: Shape,
    output_name: str,
) -> ir.Value:
    """Stack two words into a ``uint32[*shape, 2]`` key tensor."""
    axes = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name("threefry_stack_axis"),
        array=np.asarray([len(shape)], dtype=np.int64),
    )
    expanded: list[ir.Value] = []
    for y in (y0, y1):
        e = cast(
            ir.Value,
            ctx.builder.Unsqueeze(y, axes, _outputs=[ctx.fresh_name("threefry_word")]),
        )
        expanded.append(_typed(e, _U32, (*shape, 1)))
    out = cast(
        ir.Value,
        ctx.builder.Concat(*expanded, axis=len(shape), _outputs=[output_name]),
    )
    return _typed(out, _U32, (*shape, 2))
