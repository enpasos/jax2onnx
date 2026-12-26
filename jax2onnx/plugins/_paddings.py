# jax2onnx/plugins/_paddings.py

"""Paddings of convolutions and pools over axes of known and unknown size."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from operator import ge
from typing import Any, Final, TypeAlias

from jax import lax
import numpy as np
import onnx_ir as ir

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins.jax.lax._index_utils import _lower_i64_vector

# One (low, high) pair per spatial axis: numbers, or expressions of unknown sizes.
Pads: TypeAlias = Sequence[Sequence[Any]]
# Whether an operator itself pads an axis by (low, high) for a window of a size.
Supports: TypeAlias = Callable[[int, int, int], bool]

# The names that ONNX has for the paddings that depend on the size of the input, with an
# example: an odd element goes to the end or to the start.
_AUTO_PAD: Final[dict[str, tuple[str, tuple[int, int]]]] = {
    "SAME": ("SAME_UPPER", (0, 1)),
    "SAME_LOWER": ("SAME_LOWER", (1, 0)),
}


def is_known(amount: object) -> bool:
    """Whether ``amount`` is a number, not an expression of unknown sizes."""
    return isinstance(amount, (int, np.integer))


def _supports_all(low: int, high: int, size: int) -> bool:
    return True


def pool_supports(low: int, high: int, size: int) -> bool:
    """Whether the pools of ONNX Runtime pad an axis for a window of ``size`` elements."""
    return 0 <= low < size and 0 <= high < size


def padding_attributes(
    padding: str | Pads,
    *,
    sizes: Sequence[Any],
    window: Sequence[int],
    strides: Sequence[int],
    dilations: Sequence[int],
    supports: Supports = _supports_all,
) -> dict[str, Any] | Pads:
    """The attributes that make an ONNX operator pad as JAX does.

    ``sizes`` are the spatial sizes of the input as JAX knows them. Known paddings are
    written as numbers. An attribute can depend on an unknown size only by the names of
    ``auto_pad``, which not every runtime computes for a dilated window or for a window
    smaller than the stride. If no attribute works, the result is the padding itself.
    """
    reach = [(size - 1) * step + 1 for size, step in zip(window, dilations)]
    if isinstance(padding, str):
        name = padding.upper()
        if name not in ("VALID", *_AUTO_PAD):
            raise NotImplementedError(f"Unsupported padding {padding!r}")
        padding = lax.padtype_to_pads(sizes, reach, strides, name)
    pads = [tuple(pair) for pair in padding]
    named = {
        name: lax.padtype_to_pads(sizes, reach, strides, name) for name in _AUTO_PAD
    }
    for axis, size in enumerate(reach):
        # A window of one element never reaches beyond the input.
        if size == 1 and any(pads[axis] == same[axis] for same in named.values()):
            pads[axis] = (0, 0)

    amounts = [low for low, _ in pads] + [high for _, high in pads]
    if all(map(is_known, amounts)):
        if not any(amounts):
            return {}
        if all(supports(low, high, k) for (low, high), k in zip(pads, window)):
            return {"pads": [int(amount) for amount in amounts]}
    elif all(step == 1 for step in dilations) and all(map(ge, window, strides)):
        for name, (auto_pad, example) in _AUTO_PAD.items():
            if pads == named[name] and all(supports(*example, k) for k in window):
                return {"auto_pad": auto_pad}
    return pads


def pad_spatial_axes(
    ctx: LoweringContextProtocol,
    value: ir.Value,
    padding: str | Pads,
    *,
    sizes: Sequence[Any],
    window: Sequence[int],
    strides: Sequence[int],
    dilations: Sequence[int],
    supports: Supports = _supports_all,
    fill: np.generic | np.ndarray | None = None,
) -> tuple[ir.Value, dict[str, Any]]:
    """The input and the attributes of an ONNX operator that pads as JAX does.

    ``value`` has the layout ``NC...``. If the operator cannot pad it, a ``Pad`` node adds
    elements with the value ``fill``, by default 0.
    """
    pads = padding_attributes(
        padding,
        sizes=sizes,
        window=window,
        strides=strides,
        dilations=dilations,
        supports=supports,
    )
    if isinstance(pads, dict):
        return value, pads
    lows, highs = [low for low, _ in pads], [high for _, high in pads]
    inputs = [
        value,
        _lower_i64_vector(ctx, (0, 0, *lows, 0, 0, *highs), "window_pads"),
    ]
    if fill is not None:
        name = ctx.fresh_name("window_fill")
        inputs.append(ctx.builder.add_initializer_from_scalar(name=name, value=fill))
    padded: ir.Value = ctx.builder.Pad(
        *inputs, mode="constant", _outputs=[ctx.fresh_name("padded")]
    )
    if value.type is not None:
        padded.type = value.type
    if value.shape is not None:
        spatial = [size + sum(pair) for size, pair in zip(sizes, pads, strict=True)]
        _stamp_type_and_shape(padded, (*value.shape[:2], *spatial))
    _ensure_value_metadata(ctx, padded)
    return padded, {}
