# jax2onnx/plugins/jax/lax/_window_layout.py

"""Put a ``reduce_window`` operand into the layout of the ONNX pooling operators.

JAX slides a window over any axes of an array. ONNX pools and convolutions read
``(batch, channel, *spatial)``, and ONNX Runtime implements at most three spatial
axes. The axes the window does not move along therefore become the batch and
channel axes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, TypeGuard

import jax.numpy as jnp
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins._ir_shapes import DimInput, _stamp_type_and_shape
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx.plugins.jax.lax._index_utils import _const_i64


def pooled_type(dtype: np.dtype[Any]) -> ir.DataType:
    """Return a type of ``MaxPool`` that holds every value of ``dtype``."""
    if jnp.issubdtype(dtype, jnp.floating):
        return numpy_dtype_to_ir(dtype)
    if dtype.itemsize <= 2:
        return ir.DataType.FLOAT
    if dtype.itemsize == 4:
        return ir.DataType.DOUBLE
    raise NotImplementedError(f"ONNX MaxPool cannot hold every {dtype} value")


def _is_static(dims: Sequence[DimInput]) -> TypeGuard[Sequence[int]]:
    return all(isinstance(dim, (int, np.integer)) for dim in dims)


def moving_axes(
    window: Sequence[int], strides: Sequence[int], padding: Sequence[Sequence[int]]
) -> tuple[int, ...]:
    """Return the axes along which the window does more than copy an element."""
    return tuple(
        axis
        for axis, (size, stride, pads) in enumerate(zip(window, strides, padding))
        if size != 1 or stride != 1 or any(pads)
    )


class WindowLayout:
    """Lift an operand to ``(batch, channel, *moving)`` and restore the result."""

    def __init__(
        self,
        ctx: LoweringContextProtocol,
        operand_shape: Sequence[DimInput],
        moving: Sequence[int],
        *,
        name: str,
        channels: bool,
    ) -> None:
        """``channels`` allows a second fixed axis to stay a real channel axis."""
        self._ctx = ctx
        self._name = name
        self._shape = tuple(operand_shape)
        self._moving = tuple(moving)
        self._fixed = tuple(a for a in range(len(self._shape)) if a not in self._moving)
        self._perm = (*self._fixed, *self._moving)
        self._keeps_axes = len(self._fixed) == 2 and channels
        self._permuted: ir.Value | None = None
        fixed_dims = tuple(self._shape[a] for a in self._fixed)
        self._prefix: tuple[DimInput, ...]
        if self._keeps_axes:
            self._prefix = fixed_dims
        elif len(self._fixed) < 2:
            self._prefix = (*fixed_dims, *(1,) * (2 - len(self._fixed)))
        else:
            batch = math.prod(fixed_dims) if _is_static(fixed_dims) else None
            self._prefix = (batch, 1)

    @property
    def shape(self) -> tuple[DimInput, ...]:
        """The operand shape in the pooling layout."""
        return (*self._prefix, *(self._shape[a] for a in self._moving))

    def _op(
        self,
        op_type: str,
        inputs: Sequence[ir.Value],
        shape: Sequence[DimInput],
        attributes: dict[str, ir.Attr] | None = None,
        *,
        dtype: ir.DataType | None = None,
        output: ir.Value | None = None,
    ) -> ir.Value:
        if output is None:
            output = ir.Value(
                name=self._ctx.fresh_name(f"{self._name}_{op_type.lower()}"),
                type=ir.TensorType(dtype or inputs[0].dtype or ir.DataType.FLOAT),
            )
            _stamp_type_and_shape(output, tuple(shape))
        result: ir.Value = self._ctx.builder.op(
            op_type, list(inputs), attributes or {}, output=output
        )
        return result

    def _i64(self, values: Sequence[int], name: str) -> ir.Value:
        constant: ir.Value = _const_i64(
            self._ctx, np.asarray(values, dtype=np.int64), f"{self._name}_{name}"
        )
        return constant

    def _dims_of(self, value: ir.Value, start: int, end: int) -> ir.Value:
        return self._op(
            "Shape",
            [value],
            (end - start,),
            {
                "start": ir.AttrInt64("start", start),
                "end": ir.AttrInt64("end", end),
            },
            dtype=ir.DataType.INT64,
        )

    def enter(self, value: ir.Value) -> ir.Value:
        shape = tuple(self._shape[a] for a in self._perm)
        if self._perm != tuple(range(len(self._perm))):
            value = self._op(
                "Transpose",
                [value],
                shape,
                {"perm": ir.AttrInt64s("perm", self._perm)},
            )
        self._permuted = value
        if self._keeps_axes:
            return value
        count = len(self._fixed)
        if count < 2:
            for axis in range(count, 2):
                shape = (*shape[:axis], 1, *shape[axis:])
                value = self._op("Unsqueeze", [value, self._i64([axis], "axes")], shape)
            return value
        spatial = shape[count:]
        if _is_static(spatial):
            target = self._i64([-1, 1, *spatial], "shape")
        else:
            target = self._op(
                "Concat",
                [
                    self._i64([-1, 1], "batch"),
                    self._dims_of(value, count, len(self._perm)),
                ],
                (len(spatial) + 2,),
                {"axis": ir.AttrInt64("axis", 0)},
                dtype=ir.DataType.INT64,
            )
        return self._op("Reshape", [value, target], self.shape)

    def leave(
        self, value: ir.Value, out_shape: Sequence[DimInput], output: ir.Value
    ) -> ir.Value:
        """Write ``value``, a result in the pooling layout, into ``output``."""
        inverse = tuple(self._perm.index(a) for a in range(len(self._perm)))
        transposed = inverse != tuple(range(len(inverse)))
        permuted_shape = tuple(out_shape[a] for a in self._perm)
        count = len(self._fixed)
        last = None if transposed else output
        if self._keeps_axes:
            if not transposed:
                return self._op("Identity", [value], permuted_shape, output=output)
        elif count < 2:
            axes = self._i64(list(range(count, 2)), "axes")
            value = self._op("Squeeze", [value, axes], permuted_shape, output=last)
        else:
            unknown = [
                index
                for index, dim in enumerate(permuted_shape)
                if not isinstance(dim, (int, np.integer))
            ]
            if len(unknown) <= 1:
                target = self._i64(
                    [
                        int(dim) if isinstance(dim, (int, np.integer)) else -1
                        for dim in permuted_shape
                    ],
                    "shape",
                )
            else:
                assert self._permuted is not None
                target = self._op(
                    "Concat",
                    [
                        self._dims_of(self._permuted, 0, count),
                        self._dims_of(value, 2, 2 + len(self._moving)),
                    ],
                    (len(permuted_shape),),
                    {"axis": ir.AttrInt64("axis", 0)},
                    dtype=ir.DataType.INT64,
                )
            value = self._op("Reshape", [value, target], permuted_shape, output=last)
        if transposed:
            value = self._op(
                "Transpose",
                [value],
                out_shape,
                {"perm": ir.AttrInt64s("perm", inverse)},
                output=output,
            )
        return value


def _lowest(dtype: np.dtype[Any], *, negated: bool) -> int:
    """Return the smallest value of an integer type, or of its negation."""
    if dtype == np.bool_:
        return -1 if negated else 0
    limits = np.iinfo(dtype)
    return -int(limits.max) if negated else int(limits.min)


def lower_window_extreme(
    ctx: LoweringContextProtocol, eqn: JaxprEqn, *, minimum: bool, name: str
) -> None:
    """Lower a ``max`` or ``min`` window reduction to ONNX ``MaxPool``."""
    params = eqn.params
    window = tuple(int(size) for size in params["window_dimensions"])
    if not window:
        raise ValueError(f"{name} requires non-empty window_dimensions")
    ones = (1,) * len(window)
    strides = tuple(int(s) for s in params.get("window_strides") or ones)
    padding = tuple(
        (int(low), int(high))
        for low, high in params.get("padding") or ((0, 0),) * len(window)
    )
    if any(int(d) != 1 for d in params.get("base_dilation") or ones):
        raise NotImplementedError(
            f"{name} with base_dilation != 1 is not yet supported"
        )
    dilation = tuple(int(d) for d in params.get("window_dilation") or ones)

    operand_var, out_var = eqn.invars[0], eqn.outvars[0]
    np_dtype = np.dtype(operand_var.aval.dtype)
    work_type = pooled_type(np_dtype)
    is_float = work_type == numpy_dtype_to_ir(np_dtype)
    operand = ctx.get_value_for_var(operand_var, name_hint=ctx.fresh_name(f"{name}_in"))
    output = ctx.get_value_for_var(out_var, name_hint=ctx.fresh_name(f"{name}_out"))
    out_shape: tuple[DimInput, ...] = tuple(out_var.aval.shape)

    moving = moving_axes(window, strides, padding)
    if not moving:
        ctx.bind_value_for_var(
            out_var, ctx.builder.op("Identity", [operand], {}, output=output)
        )
        return

    def work(
        op_type: str,
        inputs: list[ir.Value],
        attributes: dict[str, ir.Attr],
        shape: tuple[DimInput, ...],
    ) -> ir.Value:
        value = ir.Value(
            name=ctx.fresh_name(f"{name}_{op_type.lower()}"),
            type=ir.TensorType(work_type),
        )
        _stamp_type_and_shape(value, shape)
        result: ir.Value = ctx.builder.op(op_type, inputs, attributes, output=value)
        return result

    def pool(
        value: ir.Value, axes: tuple[int, ...], shape: tuple[DimInput, ...]
    ) -> tuple[ir.Value, tuple[DimInput, ...]]:
        kernel = tuple(window[a] for a in axes)
        lows, highs = zip(*(padding[a] for a in axes))
        pads = (*lows, *highs)
        if any(pad >= size for pad, size in zip(pads, kernel * 2)) or (
            any(pads) and not is_float
        ):
            # ONNX Runtime requires pads smaller than the kernel. A window that
            # covers only padding must give an integer of the original type.
            identity = ctx.builder.add_initializer_from_scalar(
                name=ctx.fresh_name(f"{name}_identity"),
                value=np.asarray(
                    -np.inf if is_float else _lowest(np_dtype, negated=minimum),
                    dtype=work_type.numpy(),
                ),
            )
            amounts = np.asarray((0, 0, *lows, 0, 0, *highs), dtype=np.int64)
            shape = (
                *shape[:2],
                *(
                    dim + low + high if isinstance(dim, (int, np.integer)) else None
                    for dim, low, high in zip(shape[2:], lows, highs)
                ),
            )
            value = work(
                "Pad",
                [value, _const_i64(ctx, amounts, f"{name}_pads"), identity],
                {},
                shape,
            )
            pads = (0,) * len(pads)
        attributes: dict[str, ir.Attr] = {
            "kernel_shape": ir.AttrInt64s("kernel_shape", kernel),
            "strides": ir.AttrInt64s("strides", tuple(strides[a] for a in axes)),
        }
        if any(pads):
            attributes["pads"] = ir.AttrInt64s("pads", pads)
        if any(dilation[a] != 1 for a in axes):
            attributes["dilations"] = ir.AttrInt64s(
                "dilations", tuple(dilation[a] for a in axes)
            )
        shape = (*shape[:2], *(out_shape[a] for a in axes))
        return work("MaxPool", [value], attributes, shape), shape

    value = cast_value_to_dtype(ctx, operand, work_type, name_hint=f"{name}_wide")
    shape: tuple[DimInput, ...] = tuple(operand_var.aval.shape)
    # A maximum over a window is the maximum of maxima, so more than three axes,
    # which ONNX Runtime does not pool at once, are pooled in groups.
    groups = [moving[i : i + 3] for i in range(0, len(moving), 3)]
    for index, axes in enumerate(groups):
        layout = WindowLayout(ctx, shape, axes, name=name, channels=True)
        lifted = layout.enter(value)
        if minimum:
            # min(x) = -max(-x). MaxPool leaves padded positions out of the
            # maximum, which matches JAX padding with the identity +inf.
            lifted = work("Neg", [lifted], {}, layout.shape)
        pooled, pooled_shape = pool(lifted, axes, layout.shape)
        if minimum:
            pooled = work("Neg", [pooled], {}, pooled_shape)
        shape = tuple(out_shape[a] if a in axes else dim for a, dim in enumerate(shape))
        target = output
        if index + 1 < len(groups) or not is_float:
            target = ir.Value(
                name=ctx.fresh_name(f"{name}_part"), type=ir.TensorType(work_type)
            )
            _stamp_type_and_shape(target, shape)
        value = layout.leave(pooled, shape, target)
    if not is_float:
        to = ir.AttrInt64("to", int(numpy_dtype_to_ir(np_dtype).value))
        value = ctx.builder.op("Cast", [value], {"to": to}, output=output)
    ctx.bind_value_for_var(out_var, value)
