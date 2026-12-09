# jax2onnx/plugins/jax/image/resize.py

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Final, cast

import jax
import jax.image as jimage
import numpy as np
import numpy.typing as npt
import onnx_ir as ir
from numpy.typing import ArrayLike

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins._ir_shapes import _stamp_type_and_shape
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx._compat.jax import AbstractValue, JaxprEqn, ShapedArray
from jax2onnx.plugins.jax.image._common import get_orig_impl, make_image_primitive
from jax2onnx.plugins.jax.lax._index_utils import _const_i64, _lower_i64_vector
from jax2onnx.plugins.jax.numpy._common import abstract_eval_via_jax
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)
from jax2onnx.utils.shape_poly import dim_expr_constant_value


_RESIZE_PRIM: Final = make_image_primitive("jax.image.resize")


def _resize_at_compile_time(image: np.ndarray) -> jax.Array:
    with jax.ensure_compile_time_eval():
        return jimage.resize(image, (3, 3), method="linear", antialias=True)


_CUBIC_ATTRS: Final[dict[str, object]] = {
    "mode": "cubic",
    "coordinate_transformation_mode": "half_pixel",
    "cubic_coeff_a": -0.5,
    "exclude_outside": 1,
}
_CUBIC_PYTORCH_ATTRS: Final[dict[str, object]] = {
    "mode": "cubic",
    "coordinate_transformation_mode": "half_pixel",
    "cubic_coeff_a": -0.75,
}
_LINEAR_ANTIALIAS_ATTRS: Final[dict[str, object]] = {
    "mode": "linear",
    "coordinate_transformation_mode": "half_pixel",
    "antialias": 1,
    "exclude_outside": 1,
}


def _normalize_method(method: str | jimage.ResizeMethod) -> str:
    if isinstance(method, jimage.ResizeMethod):
        method = method.name.lower()
    if not isinstance(method, str):
        raise TypeError("resize 'method' must be a string or ResizeMethod enum")
    return method.lower()


def _canonical_method(method: str) -> str:
    method = method.replace("_", "-")
    alias_map = {
        "bilinear": "linear",
        "trilinear": "linear",
        "triangle": "linear",
        "bicubic": "cubic",
        "tricubic": "cubic",
        "cubic-pytorch": "cubic_pytorch",
        "bicubic-pytorch": "cubic_pytorch",
    }
    return alias_map.get(method, method)


def _jax_resize_impl() -> Callable[..., jax.Array]:
    """Return JAX's resize, called as ``(image, shape, method, antialias, precision)``."""
    try:
        from jax._src.image.scale import _resize as jax_resize_impl  # noqa: PLC0415
    except Exception:
        orig_resize = get_orig_impl(_RESIZE_PRIM, "resize")

        def jax_resize_impl(
            image: ArrayLike,
            shape: Sequence[int],
            method: str,
            antialias: bool,
            precision: object,
        ) -> jax.Array:
            return orig_resize(
                image,
                shape,
                method=method,
                antialias=antialias,
                precision=precision,
            )

    return cast(Callable[..., jax.Array], jax_resize_impl)


def _compute_axis_resize_weights(
    *,
    input_size: int,
    output_size: int,
    method: str,
    antialias: bool,
    dtype: np.dtype[Any],
    precision: object,
) -> np.ndarray:
    """Return the ``(input_size, output_size)`` matrix JAX uses for one axis."""
    jax_resize_impl = _jax_resize_impl()
    basis = np.eye(input_size, dtype=dtype)
    jax_method = "cubic-pytorch" if method == "cubic_pytorch" else method

    resized_basis = jax.vmap(
        lambda x: jax_resize_impl(x, (output_size,), jax_method, antialias, precision)
    )(basis)
    return cast(
        np.ndarray[Any, np.dtype[Any]],
        np.asarray(resized_basis, dtype=dtype),
    )


# A size is a plain int when it is known at export and a symbolic dimension
# otherwise.
DimLike = Any
# One entry of a shape vector: a known size, the runtime size of a value along
# an axis, or a symbolic dimension.
ShapeEntry = Any


def _export_sizes(dims: Sequence[object]) -> tuple[DimLike, ...]:
    """Return ints for the sizes known at export and keep symbolic dimensions."""
    sizes: list[DimLike] = []
    for dim in dims:
        constant = dim_expr_constant_value(dim)
        sizes.append(dim if constant is None else constant)
    return tuple(sizes)


def _all_known(dims: Sequence[DimLike]) -> bool:
    return all(isinstance(dim, int) for dim in dims)


def _same_size(size_in: DimLike, size_out: DimLike) -> bool:
    """Whether JAX leaves the axis untouched: both sizes are provably equal."""
    try:
        return bool(size_in == size_out)
    except Exception:  # an undecidable symbolic comparison
        return False


def _may_shrink(size_in: DimLike, size_out: DimLike) -> bool:
    """Whether the axis can be downsampled, which is where antialias applies."""
    try:
        return not bool(size_out >= size_in)
    except Exception:  # undecidable until the model runs
        return True


def _new_value(
    ctx: LoweringContextProtocol,
    name_hint: str,
    dtype: ir.DataType,
    shape: Sequence[DimLike],
) -> ir.Value:
    """Allocate the output of a node, typed and shaped for ``ctx.builder.op``."""
    output = ir.Value(name=ctx.fresh_name(name_hint), type=ir.TensorType(dtype))
    _stamp_type_and_shape(output, tuple(shape))
    return output


class _ShapeVectors:
    """Build INT64 shape vectors whose entries may be unknown at export."""

    def __init__(self, ctx: LoweringContextProtocol) -> None:
        self._ctx = ctx
        self._shapes: dict[int, ir.Value] = {}

    def _shape_of(self, value: ir.Value) -> ir.Value:
        shape = self._shapes.get(id(value))
        if shape is None:
            if value.shape is None:
                raise TypeError("resize operand is missing its shape")
            shape = self._ctx.builder.op(
                "Shape",
                [value],
                output=_new_value(
                    self._ctx,
                    "resize_runtime_shape",
                    ir.DataType.INT64,
                    [len(value.shape)],
                ),
            )
            self._shapes[id(value)] = shape
        return shape

    def build(
        self, entries: Sequence[ShapeEntry], name_hint: str, *, infer: bool = False
    ) -> ir.Value:
        """Return the vector for ``entries``.

        An entry is a known size, a ``(value, axis)`` pair for the runtime size
        of ``value`` along ``axis``, or a symbolic dimension. With ``infer``, a
        single unknown entry is left to ``Reshape`` as ``-1``.
        """
        ctx = self._ctx
        unknown = [entry for entry in entries if not isinstance(entry, int)]
        if infer and len(unknown) == 1:
            entries = [entry if isinstance(entry, int) else -1 for entry in entries]
            unknown = []
        if not unknown:
            return _const_i64(ctx, np.asarray(entries, dtype=np.int64), name_hint)

        parts: list[ir.Value] = []
        known_run: list[int] = []
        axes_run: list[int] = []
        axes_source: ir.Value | None = None

        def flush() -> None:
            nonlocal axes_source
            if known_run:
                parts.append(
                    _const_i64(
                        ctx, np.asarray(known_run, dtype=np.int64), f"{name_hint}_known"
                    )
                )
                known_run.clear()
            if axes_source is not None:
                parts.append(
                    ctx.builder.op(
                        "Gather",
                        [
                            self._shape_of(axes_source),
                            _const_i64(
                                ctx,
                                np.asarray(axes_run, dtype=np.int64),
                                f"{name_hint}_axes",
                            ),
                        ],
                        {"axis": 0},
                        output=_new_value(
                            ctx,
                            f"{name_hint}_runtime",
                            ir.DataType.INT64,
                            [len(axes_run)],
                        ),
                    )
                )
                axes_run.clear()
                axes_source = None

        for entry in entries:
            if isinstance(entry, int):
                if axes_source is not None:
                    flush()
                known_run.append(entry)
            elif isinstance(entry, tuple):
                source, axis = entry
                if known_run or (axes_source is not None and axes_source is not source):
                    flush()
                axes_source = source
                axes_run.append(int(axis))
            else:
                flush()
                parts.append(_lower_i64_vector(ctx, [entry], f"{name_hint}_symbolic"))
        flush()

        if len(parts) == 1:
            return parts[0]
        return ctx.builder.op(
            "Concat",
            parts,
            {"axis": 0},
            output=_new_value(ctx, name_hint, ir.DataType.INT64, [len(entries)]),
        )


def _emit_reshape(
    ctx: LoweringContextProtocol,
    value: ir.Value,
    shape: Sequence[DimLike],
    target: ir.Value | None = None,
    *,
    name_hint: str,
) -> ir.Value:
    if target is None:
        target = _const_i64(
            ctx, np.asarray(shape, dtype=np.int64), f"{name_hint}_shape"
        )
    dtype = value.dtype
    if dtype is None:
        raise TypeError("resize reshape operand is missing its dtype")
    return ctx.builder.op(
        "Reshape", [value, target], output=_new_value(ctx, name_hint, dtype, shape)
    )


def _resize_attributes(method: str, antialias: bool) -> dict[str, Any]:
    attributes: dict[str, Any] = {
        "mode": "linear" if method == "linear" else "cubic",
        # JAX samples output pixel centres for every size. pytorch_half_pixel
        # would map a length-1 output to the first input pixel instead.
        "coordinate_transformation_mode": "half_pixel",
    }
    if method != "linear":
        attributes["cubic_coeff_a"] = -0.75 if method == "cubic_pytorch" else -0.5
    if antialias:
        attributes["antialias"] = 1
    # JAX drops kernel taps outside the input and renormalizes the rest, except
    # for cubic_pytorch, which repeats edge pixels as ONNX does by default.
    # Linear taps only leave the input once antialias widens the kernel, and ONNX
    # Runtime rejects exclude_outside on linear Resize without antialias.
    if method == "cubic" or antialias:
        attributes["exclude_outside"] = 1
    return attributes


def _emit_canonical_resize(
    ctx: LoweringContextProtocol,
    image: ir.Value,
    *,
    input_shape: Sequence[DimLike],
    output_shape: Sequence[DimLike],
    resized_axes: Sequence[int],
    method: str,
    antialias: bool,
) -> ir.Value:
    """Resize through ``(N, C, H, W)`` with only ``H`` and ``W`` resized.

    ONNX Runtime implements cubic Resize, and linear Resize for several layouts,
    only for 2-D inputs or this layout. The kept axes are folded into ``C``.

    Its optimizer moves a Transpose that feeds Resize directly behind it. That
    restores the original layout, which the kernel may reject, so a Reshape
    always separates the two.
    """
    dtype = image.dtype
    if dtype is None:
        raise TypeError("resize operand is missing its dtype")
    rank = len(input_shape)
    kept_axes = [axis for axis in range(rank) if axis not in resized_axes]
    perm = [*kept_axes, *resized_axes]
    kept = [input_shape[axis] for axis in kept_axes]
    spatial_in = [input_shape[axis] for axis in resized_axes]
    spatial_out = [output_shape[axis] for axis in resized_axes]
    shapes = _ShapeVectors(ctx)

    # A kept axis of size 1 holds nothing to reorder, so only the other axes
    # decide whether the data has to be transposed.
    moved = [axis for axis in perm if axis in resized_axes or input_shape[axis] != 1]
    transpose = moved != sorted(moved)
    layout_axes = perm if transpose else list(range(rank))
    layout_in = [input_shape[axis] for axis in layout_axes]
    layout_out = [output_shape[axis] for axis in layout_axes]

    if perm == [0, 1, 2, 3] and len(resized_axes) == 2:
        # Already (N, C, H, W).
        canonical_in, canonical_out = layout_in, layout_out
    else:
        # A folded size unknown at export is left to Reshape as -1.
        folded = int(np.prod(kept, dtype=np.int64)) if _all_known(kept) else None
        pad = [1] * (2 - len(resized_axes))
        lead = [1, folded]
        if transpose and layout_in == [*lead, *pad, *spatial_in]:
            # (1, C, H, W) needs no Reshape, so C becomes N to keep one.
            lead = [folded, 1]
        canonical_in = [*lead, *pad, *spatial_in]
        canonical_out = [*lead, *pad, *spatial_out]

    value = image
    if transpose:
        value = ctx.builder.op(
            "Transpose",
            [value],
            {"perm": ir.AttrInt64s("perm", perm)},
            output=_new_value(ctx, "resize_spatial_last", dtype, layout_in),
        )
    if layout_in != canonical_in:
        target = shapes.build(
            [
                *(-1 if size is None else size for size in canonical_in[:2]),
                *canonical_in[2 : 4 - len(resized_axes)],
                *(
                    size if isinstance(size, int) else (image, axis)
                    for axis, size in zip(resized_axes, spatial_in)
                ),
            ],
            "resize_nchw_shape",
            infer=None not in canonical_in,
        )
        value = _emit_reshape(ctx, value, canonical_in, target, name_hint="resize_nchw")

    empty_f32: npt.NDArray[np.float32] = np.asarray([], dtype=np.float32)
    roi = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name("resize_roi"), array=empty_f32
    )
    scales = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name("resize_scales"), array=empty_f32
    )
    sizes = shapes.build(
        [
            *(
                size if isinstance(size, int) else (value, axis)
                for axis, size in enumerate(canonical_in[:2])
            ),
            *canonical_out[2:],
        ],
        "resize_sizes",
    )
    value = ctx.builder.op(
        "Resize",
        [value, roi, scales, sizes],
        _resize_attributes(method, antialias),
        output=_new_value(ctx, "resize_out", dtype, canonical_out),
    )

    if layout_out != canonical_out:
        target = shapes.build(
            [
                (
                    output_shape[axis]
                    if axis in resized_axes or isinstance(input_shape[axis], int)
                    else (image, axis)
                )
                for axis in layout_axes
            ],
            "resize_unfolded_shape",
            infer=True,
        )
        value = _emit_reshape(
            ctx, value, layout_out, target, name_hint="resize_unfolded"
        )
    if transpose:
        value = ctx.builder.op(
            "Transpose",
            [value],
            {"perm": ir.AttrInt64s("perm", [int(axis) for axis in np.argsort(perm)])},
            output=_new_value(ctx, "resize_restored", dtype, output_shape),
        )
    return value


def _emit_runtime_nearest_indices(
    ctx: LoweringContextProtocol,
    value: ir.Value,
    *,
    axis: int,
    size_in: DimLike,
    size_out: DimLike,
    shapes: _ShapeVectors,
) -> ir.Value:
    """Compute JAX's float32 ``floor((i + 0.5) * in / out)`` in the graph."""
    f32 = ir.DataType.FLOAT

    def as_f32(size: DimLike, source: ShapeEntry, name_hint: str) -> ir.Value:
        if isinstance(size, int):
            known: npt.NDArray[np.float32] = np.asarray([size], dtype=np.float32)
            return ctx.builder.add_initializer_from_array(
                name=ctx.fresh_name(name_hint), array=known
            )
        return ctx.builder.op(
            "Cast",
            [shapes.build([source], f"{name_hint}_i64")],
            {"to": int(f32.value)},
            output=_new_value(ctx, name_hint, f32, [1]),
        )

    if isinstance(size_out, int):
        half_steps: npt.NDArray[np.float32] = np.arange(
            size_out, dtype=np.float32
        ) + np.float32(0.5)
        centres = ctx.builder.add_initializer_from_array(
            name=ctx.fresh_name("resize_nearest_centres"), array=half_steps
        )
    else:
        limit = ctx.builder.op(
            "Gather",
            [
                shapes.build([size_out], "resize_nearest_size"),
                _const_i64(ctx, np.asarray(0, dtype=np.int64), "resize_nearest_first"),
            ],
            {"axis": 0},
            output=_new_value(ctx, "resize_nearest_limit", ir.DataType.INT64, []),
        )
        steps = ctx.builder.op(
            "Range",
            [
                _const_i64(ctx, np.asarray(0, dtype=np.int64), "resize_nearest_start"),
                limit,
                _const_i64(ctx, np.asarray(1, dtype=np.int64), "resize_nearest_step"),
            ],
            output=_new_value(
                ctx, "resize_nearest_steps", ir.DataType.INT64, [size_out]
            ),
        )
        steps = ctx.builder.op(
            "Cast",
            [steps],
            {"to": int(f32.value)},
            output=_new_value(ctx, "resize_nearest_steps_f32", f32, [size_out]),
        )
        half: npt.NDArray[np.float32] = np.asarray(0.5, dtype=np.float32)
        centres = ctx.builder.op(
            "Add",
            [
                steps,
                ctx.builder.add_initializer_from_array(
                    name=ctx.fresh_name("resize_nearest_half"), array=half
                ),
            ],
            output=_new_value(ctx, "resize_nearest_centres", f32, [size_out]),
        )

    positions = ctx.builder.op(
        "Mul",
        [centres, as_f32(size_in, (value, axis), "resize_nearest_size_in")],
        output=_new_value(ctx, "resize_nearest_scaled", f32, [size_out]),
    )
    positions = ctx.builder.op(
        "Div",
        [positions, as_f32(size_out, size_out, "resize_nearest_size_out")],
        output=_new_value(ctx, "resize_nearest_positions", f32, [size_out]),
    )
    positions = ctx.builder.op(
        "Floor",
        [positions],
        output=_new_value(ctx, "resize_nearest_floor", f32, [size_out]),
    )
    return ctx.builder.op(
        "Cast",
        [positions],
        {"to": int(ir.DataType.INT64.value)},
        output=_new_value(ctx, "resize_nearest_indices", ir.DataType.INT64, [size_out]),
    )


def _emit_nearest_gather(
    ctx: LoweringContextProtocol,
    image: ir.Value,
    *,
    input_shape: Sequence[DimLike],
    output_shape: Sequence[DimLike],
    resized_axes: Sequence[int],
) -> ir.Value:
    """Select JAX's nearest source index along each resized axis.

    Resize and Upsample round the sample position themselves and disagree with
    JAX's float32 ``floor((i + 0.5) * in / out)`` on some sizes. The indices of
    an axis with known sizes are taken from JAX; otherwise the graph computes
    the same float32 expression.
    """
    dtype = image.dtype
    if dtype is None:
        raise TypeError("resize operand is missing its dtype")
    jax_resize_impl = _jax_resize_impl()
    shapes = _ShapeVectors(ctx)
    current = list(input_shape)
    value = image
    for axis in resized_axes:
        size_in, size_out = current[axis], output_shape[axis]
        if isinstance(size_in, int) and isinstance(size_out, int):
            positions: npt.NDArray[np.float32] = np.arange(size_in, dtype=np.float32)
            indices = _const_i64(
                ctx,
                np.asarray(
                    jax_resize_impl(positions, (size_out,), "nearest", False, None)
                ).astype(np.int64),
                "resize_nearest_indices",
            )
        else:
            indices = _emit_runtime_nearest_indices(
                ctx, value, axis=axis, size_in=size_in, size_out=size_out, shapes=shapes
            )
        current[axis] = size_out
        value = ctx.builder.op(
            "Gather",
            [value, indices],
            {"axis": axis},
            output=_new_value(ctx, "resize_nearest", dtype, current),
        )
    return value


def _emit_separable_resize(
    ctx: LoweringContextProtocol,
    image: ir.Value,
    *,
    input_shape: Sequence[DimLike],
    output_shape: Sequence[DimLike],
    resized_axes: Sequence[int],
    method: str,
    antialias: bool,
    precision: object,
    result_dtype: np.dtype[Any],
) -> ir.Value:
    """Apply JAX's per-axis weight matrices with one MatMul per resized axis.

    The sizes of the resized axes must be known at export, because JAX computes
    the weights from them.
    """
    work_dtype = numpy_dtype_to_ir(result_dtype)
    value = cast_value_to_dtype(ctx, image, work_dtype, name_hint="resize_work")
    current = list(input_shape)
    value_shape = list(current)
    rank = len(current)
    static = _all_known(current)
    # Shrinking axes first keeps the intermediate tensors small.
    for axis in sorted(
        resized_axes, key=lambda axis: output_shape[axis] / input_shape[axis]
    ):
        size_in, size_out = current[axis], output_shape[axis]
        weights = _compute_axis_resize_weights(
            input_size=size_in,
            output_size=size_out,
            method=method,
            antialias=antialias,
            dtype=result_dtype,
            precision=precision,
        )
        resized = [*current[:axis], size_out, *current[axis + 1 :]]
        swap: list[int] | None = None
        if not static:
            # Without known sizes the other axes cannot be folded away, so the
            # axis is moved next to the end, where MatMul broadcasts over them.
            weights_first = axis == rank - 2
            if axis < rank - 2:
                swap = list(range(rank))
                swap[axis], swap[-1] = swap[-1], swap[axis]
                operand_shape = [current[index] for index in swap]
                result_shape = [resized[index] for index in swap]
                value = ctx.builder.op(
                    "Transpose",
                    [value],
                    {"perm": ir.AttrInt64s("perm", swap)},
                    output=_new_value(
                        ctx, "resize_axis_last", work_dtype, operand_shape
                    ),
                )
            else:
                operand_shape, result_shape = list(current), resized
        else:
            before = int(np.prod(current[:axis], dtype=np.int64))
            after = int(np.prod(current[axis + 1 :], dtype=np.int64))
            weights_first = after != 1
            if after == 1:
                operand_shape = [before, size_in]
                result_shape = [before, size_out]
            else:
                # (out, in) @ (before, in, after) broadcasts over ``before``, so
                # the axis is contracted in place without a Transpose.
                outer = [] if before == 1 else [before]
                operand_shape = [*outer, size_in, after]
                result_shape = [*outer, size_out, after]
            if value_shape != operand_shape:
                value = _emit_reshape(
                    ctx, value, operand_shape, name_hint="resize_axis_view"
                )
        if weights_first:
            weights = weights.T
        weights_value = ctx.builder.add_initializer_from_array(
            name=ctx.fresh_name("resize_weights"), array=weights
        )
        operands = [weights_value, value] if weights_first else [value, weights_value]
        value = ctx.builder.op(
            "MatMul",
            operands,
            output=_new_value(ctx, "resize_axis_out", work_dtype, result_shape),
        )
        if swap is not None:
            value = ctx.builder.op(
                "Transpose",
                [value],
                {"perm": ir.AttrInt64s("perm", swap)},
                output=_new_value(ctx, "resize_axis_restored", work_dtype, resized),
            )
            result_shape = resized
        current = resized
        value_shape = result_shape

    if value_shape != list(output_shape):
        value = _emit_reshape(ctx, value, output_shape, name_hint="resize_out")
    return value


@register_native_primitive(
    jaxpr_primitive=_RESIZE_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.image.resize.html",
    onnx=[
        {
            "component": "Resize",
            "doc": "https://onnx.ai/onnx/operators/onnx__Resize.html",
        },
        {
            "component": "Gather",
            "doc": "https://onnx.ai/onnx/operators/onnx__Gather.html",
        },
        {
            "component": "MatMul",
            "doc": "https://onnx.ai/onnx/operators/onnx__MatMul.html",
        },
    ],
    since="0.10.0",
    context="primitives.jax_image",
    component="resize",
    testcases=[
        {
            "testcase": "resize_linear",
            "callable": lambda x: jimage.resize(
                x, (4, 4), method="linear", antialias=False
            ),
            "input_shapes": [(2, 2)],
            "expected_output_shapes": [(4, 4)],
            "post_check_onnx_graph": EG(
                ["Reshape:1x1x2x2 -> Resize:1x1x4x4 -> Reshape:4x4"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_nearest",
            "callable": lambda x: jimage.resize(
                x, (2, 2, 3), method="nearest", antialias=False
            ),
            "input_shapes": [(1, 1, 3)],
            "expected_output_shapes": [(2, 2, 3)],
            "post_check_onnx_graph": EG(
                ["Gather:2x1x3 -> Gather:2x2x3"], no_unused_inputs=True
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_nearest_sample_ties",
            "callable": lambda x: jimage.resize(
                x, (6, 3, 3), method="nearest", antialias=False
            ),
            "input_shapes": [(4, 4, 3)],
            "expected_output_shapes": [(6, 3, 3)],
            "post_check_onnx_graph": EG(
                ["Gather:6x4x3 -> Gather:6x3x3"],
                must_absent=["Resize"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_nearest_antialias_ignored",
            "callable": lambda x: jimage.resize(
                x, (2, 2, 3), method="nearest", antialias=True
            ),
            "input_shapes": [(1, 1, 3)],
            "expected_output_shapes": [(2, 2, 3)],
            "post_check_onnx_graph": EG(
                ["Gather:2x1x3 -> Gather:2x2x3"], no_unused_inputs=True
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_nearest_opset9_upsample",
            "callable": lambda x: jimage.resize(
                x, (4, 4), method="nearest", antialias=False
            ),
            "input_shapes": [(2, 2)],
            "expected_output_shapes": [(4, 4)],
            "opset_version": 9,
            "post_check_onnx_graph": EG(
                ["Gather:4x2 -> Gather:4x4"], no_unused_inputs=True
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_linear_opset9_upsample",
            "callable": lambda x: jimage.resize(
                x, (3, 5), method="linear", antialias=False
            ),
            "input_shapes": [(2, 2)],
            "expected_output_shapes": [(3, 5)],
            "opset_version": 9,
            "post_check_onnx_graph": EG(
                ["MatMul:3x2 -> MatMul:3x5"],
                must_absent=["Resize"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_nearest_rank3_opset9_upsample",
            "callable": lambda x: jimage.resize(
                x, (2, 4, 6), method="nearest", antialias=False
            ),
            "input_shapes": [(1, 2, 3)],
            "expected_output_shapes": [(2, 4, 6)],
            "opset_version": 9,
            "post_check_onnx_graph": EG(
                ["Gather:2x2x3 -> Gather:2x4x3 -> Gather:2x4x6"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_area_static_exact",
            "callable": lambda x: jimage.resize(
                x, (2, 2), method="area", antialias=False
            ),
            "input_shapes": [(4, 4)],
            "expected_output_shapes": [(2, 2)],
            "post_check_onnx_graph": EG(
                ["MatMul:2x4 -> MatMul:2x2"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_area_large_hwc",
            "callable": lambda x: jimage.resize(
                x, (16, 16, 64), method="area", antialias=False
            ),
            "input_shapes": [(37, 37, 64)],
            "expected_output_shapes": [(16, 16, 64)],
            "post_check_onnx_graph": EG(
                ["MatMul:16x2368 -> Reshape:16x37x64 -> MatMul:16x16x64"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_pytorch",
            "callable": lambda x: jimage.resize(
                x, (3, 5), method="cubic-pytorch", antialias=False
            ),
            "input_shapes": [(2, 2)],
            "expected_output_shapes": [(3, 5)],
            "post_check_onnx_graph": EG(
                [
                    (
                        "Reshape:1x1x2x2 -> Resize:1x1x3x5 -> Reshape:3x5",
                        {"attrs": {"Resize": _CUBIC_PYTORCH_ATTRS}},
                    )
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_pytorch_single_row",
            "callable": lambda x: jimage.resize(
                x, (1, 5), method="cubic-pytorch", antialias=False
            ),
            "input_shapes": [(8, 8)],
            "expected_output_shapes": [(1, 5)],
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_pytorch_large_hwc",
            "callable": lambda x: jimage.resize(
                x, (16, 16, 64), method="cubic-pytorch", antialias=False
            ),
            "input_shapes": [(37, 37, 64)],
            "expected_output_shapes": [(16, 16, 64)],
            "post_check_onnx_graph": EG(
                [
                    "Transpose:64x37x37 -> Reshape:1x64x37x37 -> "
                    "Resize:1x64x16x16 -> Reshape:64x16x16 -> Transpose:16x16x64"
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_hwc",
            "callable": lambda x: jimage.resize(
                x, (6, 6, 8), method="cubic", antialias=False
            ),
            "input_shapes": [(4, 4, 8)],
            "expected_output_shapes": [(6, 6, 8)],
            "post_check_onnx_graph": EG(
                [
                    (
                        "Transpose:8x4x4 -> Reshape:1x8x4x4 -> Resize:1x8x6x6 -> "
                        "Reshape:8x6x6 -> Transpose:6x6x8",
                        {"attrs": {"Resize": _CUBIC_ATTRS}},
                    )
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_nchw_upsample",
            "callable": lambda x: jimage.resize(
                x, (1, 8, 6, 6), method="cubic", antialias=False
            ),
            "input_shapes": [(1, 8, 4, 4)],
            "expected_output_shapes": [(1, 8, 6, 6)],
            "post_check_onnx_graph": EG(
                [("Resize:1x8x6x6", {"attrs": {"Resize": _CUBIC_ATTRS}})],
                must_absent=["Transpose", "Reshape"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_nchw_downsample",
            "callable": lambda x: jimage.resize(
                x, (1, 8, 3, 3), method="cubic", antialias=False
            ),
            "input_shapes": [(1, 8, 4, 4)],
            "expected_output_shapes": [(1, 8, 3, 3)],
            "post_check_onnx_graph": EG(
                ["Resize:1x8x3x3"], must_absent=["Transpose"], no_unused_inputs=True
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_nhwc_single_image_downsample",
            "callable": lambda x: jimage.resize(
                x, (1, 5, 5, 3), method="cubic", antialias=False
            ),
            "input_shapes": [(1, 8, 8, 3)],
            "expected_output_shapes": [(1, 5, 5, 3)],
            "post_check_onnx_graph": EG(
                [
                    "Transpose:1x3x8x8 -> Reshape:3x1x8x8 -> Resize:3x1x5x5 -> "
                    "Reshape:1x3x5x5 -> Transpose:1x5x5x3"
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_nhwc_single_channel_downsample",
            "callable": lambda x: jimage.resize(
                x, (1, 5, 5, 1), method="cubic", antialias=False
            ),
            "input_shapes": [(1, 8, 8, 1)],
            "expected_output_shapes": [(1, 5, 5, 1)],
            "post_check_onnx_graph": EG(
                ["Reshape:1x1x8x8 -> Resize:1x1x5x5 -> Reshape:1x5x5x1"],
                must_absent=["Transpose"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_nchw_batch_downsample",
            "callable": lambda x: jimage.resize(
                x, (2, 8, 3, 3), method="cubic", antialias=False
            ),
            "input_shapes": [(2, 8, 4, 4)],
            "expected_output_shapes": [(2, 8, 3, 3)],
            "post_check_onnx_graph": EG(
                ["Resize:2x8x3x3"],
                must_absent=["Transpose", "Reshape"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_unit_axes_around_resized_axis",
            "callable": lambda x: jimage.resize(
                x, (1, 5, 4, 1), method="cubic", antialias=False
            ),
            "input_shapes": [(1, 9, 4, 1)],
            "expected_output_shapes": [(1, 5, 4, 1)],
            "post_check_onnx_graph": EG(
                [
                    "Transpose:1x4x1x9 -> Reshape:4x1x1x9 -> Resize:4x1x1x5 -> "
                    "Reshape:1x4x1x5 -> Transpose:1x5x4x1"
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_from_unit_axes",
            "callable": lambda x: jimage.resize(
                x, (11, 7, 10), method="cubic", antialias=False
            ),
            "input_shapes": [(1, 7, 1)],
            "expected_output_shapes": [(11, 7, 10)],
            "post_check_onnx_graph": EG(
                [
                    "Transpose:7x1x1 -> Reshape:1x7x1x1 -> Resize:1x7x11x10 -> "
                    "Reshape:7x11x10 -> Transpose:11x7x10"
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_tricubic",
            "callable": lambda x: jimage.resize(
                x, (6, 7, 3), method="cubic", antialias=True
            ),
            "input_shapes": [(4, 4, 4)],
            "expected_output_shapes": [(6, 7, 3)],
            "post_check_onnx_graph": EG(
                [("MatMul -> Reshape -> MatMul -> MatMul", {"counts": {"MatMul": 3}})],
                must_absent=["Resize"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_linear_rank1",
            "callable": lambda x: jimage.resize(
                x, (9,), method="linear", antialias=False
            ),
            "input_shapes": [(5,)],
            "expected_output_shapes": [(9,)],
            "post_check_onnx_graph": EG(
                ["Reshape:1x1x1x5 -> Resize:1x1x1x9 -> Reshape:9"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_linear_leading_axes",
            "callable": lambda x: jimage.resize(
                x, (6, 7, 4, 5), method="linear", antialias=False
            ),
            "input_shapes": [(3, 4, 4, 5)],
            "expected_output_shapes": [(6, 7, 4, 5)],
            "post_check_onnx_graph": EG(
                [
                    "Transpose:4x5x3x4 -> Reshape:1x20x3x4 -> Resize:1x20x6x7 -> "
                    "Reshape:4x5x6x7 -> Transpose:6x7x4x5"
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_linear_antialias_downsample",
            "callable": lambda x: jimage.resize(
                x, (5, 5), method="linear", antialias=True
            ),
            "input_shapes": [(8, 8)],
            "expected_output_shapes": [(5, 5)],
            "post_check_onnx_graph": EG(
                [
                    (
                        "Reshape:1x1x8x8 -> Resize:1x1x5x5 -> Reshape:5x5",
                        {"attrs": {"Resize": _LINEAR_ANTIALIAS_ATTRS}},
                    )
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_antialias_downsample",
            "callable": lambda x: jimage.resize(
                x, (5, 12), method="cubic", antialias=True
            ),
            "input_shapes": [(8, 8)],
            "expected_output_shapes": [(5, 12)],
            "post_check_onnx_graph": EG(
                [
                    (
                        "Reshape:1x1x8x8 -> Resize:1x1x5x12 -> Reshape:5x12",
                        {"attrs": {"Resize": {**_CUBIC_ATTRS, "antialias": 1}}},
                    )
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_pytorch_antialias_downsample",
            "callable": lambda x: jimage.resize(
                x, (3, 3, 8), method="cubic-pytorch", antialias=True
            ),
            "input_shapes": [(4, 4, 8)],
            "expected_output_shapes": [(3, 3, 8)],
            "post_check_onnx_graph": EG(
                [("Resize:1x8x3x3", {"attrs": {"Resize": _CUBIC_ATTRS}})],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_linear_antialias_upsample",
            "callable": lambda x: jimage.resize(
                x, (2, 16, 16), method="linear", antialias=True
            ),
            "input_shapes": [(2, 8, 8)],
            "expected_output_shapes": [(2, 16, 16)],
            "post_check_onnx_graph": EG(
                ["Reshape:1x2x8x8 -> Resize:1x2x16x16 -> Reshape:2x16x16"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_float64",
            "callable": lambda x: jimage.resize(
                x, (6, 6, 8), method="cubic", antialias=False
            ),
            "input_shapes": [(4, 4, 8)],
            "expected_output_shapes": [(6, 6, 8)],
            "post_check_onnx_graph": EG(
                ["MatMul:6x32 -> Reshape:6x4x8 -> MatMul:6x6x8"],
                must_absent=["Resize"],
                no_unused_inputs=True,
            ),
            "run_only_f64_variant": True,
        },
        {
            "testcase": "resize_cubic_int32_image",
            "callable": lambda x: jimage.resize(
                x, (6, 6), method="cubic", antialias=False
            ),
            "input_values": [np.arange(16, dtype=np.int32).reshape(4, 4)],
            "expected_output_shapes": [(6, 6)],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                ["Cast:4x4 -> Reshape:1x1x4x4 -> Resize:1x1x6x6 -> Reshape:6x6"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_area_uint8_image",
            "callable": lambda x: jimage.resize(
                x, (2, 2, 3), method="area", antialias=True
            ),
            "input_values": [np.arange(48, dtype=np.uint8).reshape(4, 4, 3)],
            "expected_output_shapes": [(2, 2, 3)],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                ["Cast:4x4x3 -> Reshape:4x12 -> MatMul:2x12"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_int32_image_unchanged_shape",
            "callable": lambda x: jimage.resize(x, (4, 4), method="linear"),
            "input_values": [np.arange(16, dtype=np.int32).reshape(4, 4)],
            "expected_output_shapes": [(4, 4)],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(["Cast:4x4"], no_unused_inputs=True),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_nearest_int32_image",
            "callable": lambda x: jimage.resize(x, (6, 6), method="nearest"),
            "input_values": [np.arange(16, dtype=np.int32).reshape(4, 4)],
            "expected_output_shapes": [(6, 6)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Gather:6x4 -> Gather:6x6"],
                must_absent=["Cast"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_compile_time_eval",
            "callable": lambda x: x
            + _resize_at_compile_time(np.arange(4.0, dtype=np.float32).reshape(2, 2)),
            "input_shapes": [(3, 3)],
            "expected_output_shapes": [(3, 3)],
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_linear_antialias_opset17",
            "callable": lambda x: jimage.resize(
                x, (5, 5), method="linear", antialias=True
            ),
            "input_shapes": [(8, 8)],
            "expected_output_shapes": [(5, 5)],
            "opset_version": 17,
            "post_check_onnx_graph": EG(
                ["MatMul:5x8 -> MatMul:5x5"],
                must_absent=["Resize"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_linear_precision_highest",
            "callable": lambda x: jimage.resize(
                x, (4, 4, 3), method="linear", precision=jax.lax.Precision.HIGHEST
            ),
            "input_shapes": [(8, 8, 3)],
            "expected_output_shapes": [(4, 4, 3)],
            "post_check_onnx_graph": EG(
                [
                    (
                        "Transpose:3x8x8 -> Reshape:1x3x8x8 -> Resize:1x3x4x4 -> "
                        "Reshape:3x4x4 -> Transpose:4x4x3",
                        {"attrs": {"Resize": _LINEAR_ANTIALIAS_ATTRS}},
                    )
                ],
                must_absent=["MatMul"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_lanczos3",
            "callable": lambda x: jimage.resize(x, (5, 12), method="lanczos3"),
            "input_shapes": [(8, 8)],
            "expected_output_shapes": [(5, 12)],
            "post_check_onnx_graph": EG(
                ["MatMul:5x8 -> MatMul:5x12"],
                must_absent=["Resize"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_lanczos5_hwc",
            "callable": lambda x: jimage.resize(
                x, (16, 16, 3), method="lanczos5", antialias=False
            ),
            "input_shapes": [(9, 9, 3)],
            "expected_output_shapes": [(16, 16, 3)],
            "post_check_onnx_graph": EG(
                ["Reshape:9x27 -> MatMul:16x27 -> Reshape:16x9x3 -> MatMul:16x16x3"],
                must_absent=["Resize"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_linear_empty_result",
            "callable": lambda x: jimage.resize(x, (0, 8, 8), method="linear"),
            "input_shapes": [(0, 4, 4)],
            "expected_output_shapes": [(0, 8, 8)],
            "post_check_onnx_graph": EG([], must_absent=["Resize", "Reshape"]),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_linear_unknown_size",
            "callable": lambda x: jimage.resize(
                x, (8, 8, 3), method="linear", antialias=False
            ),
            "input_shapes": [("H", "W", 3)],
            "expected_output_shapes": [(8, 8, 3)],
            "post_check_onnx_graph": EG(
                [
                    "Transpose:3xHxW -> Reshape:1x3xHxW -> Resize:1x3x8x8 -> "
                    "Reshape:3x8x8 -> Transpose:8x8x3"
                ],
                symbols={"H": None, "W": None},
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_cubic_antialias_unknown_size",
            "callable": lambda x: jimage.resize(x, (8, 8, 3), method="cubic"),
            "input_shapes": [("H", "W", 3)],
            "expected_output_shapes": [(8, 8, 3)],
            "post_check_onnx_graph": EG(
                [
                    (
                        "Transpose:3xHxW -> Reshape:1x3xHxW -> Resize:1x3x8x8 -> "
                        "Reshape:3x8x8 -> Transpose:8x8x3",
                        {"attrs": {"Resize": {**_CUBIC_ATTRS, "antialias": 1}}},
                    )
                ],
                symbols={"H": None, "W": None},
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_nearest_unknown_size",
            "callable": lambda x: jimage.resize(x, (8, 8, 3), method="nearest"),
            "input_shapes": [("H", "W", 3)],
            "expected_output_shapes": [(8, 8, 3)],
            "post_check_onnx_graph": EG(
                ["Mul:8 -> Div:8 -> Floor:8 -> Cast:8 -> Gather:8x8x3"],
                must_absent=["Resize"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_linear_batch",
            "callable": lambda x: jimage.resize(
                x, (x.shape[0], 8, 8, 3), method="linear"
            ),
            "input_shapes": [("B", 4, 4, 3)],
            "expected_output_shapes": [("B", 8, 8, 3)],
            "post_check_onnx_graph": EG(
                [
                    "Transpose:Bx3x4x4 -> Reshape -> Resize -> Reshape:Bx3x8x8 -> "
                    "Transpose:Bx8x8x3"
                ],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_area_batch",
            "callable": lambda x: jimage.resize(
                x, (x.shape[0], 2, 2, 3), method="area"
            ),
            "input_shapes": [("B", 4, 4, 3)],
            "expected_output_shapes": [("B", 2, 2, 3)],
            "run_only_dynamic": True,
            "post_check_onnx_graph": EG(
                [
                    "Transpose:Bx3x4x4 -> MatMul:Bx3x4x2 -> Transpose:Bx2x4x3 -> "
                    "MatMul:Bx2x2x3"
                ],
                symbols={"B": None},
                must_absent=["Reshape"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_linear_folded_unknown_axes",
            "callable": lambda x: jimage.resize(
                x, (x.shape[0], x.shape[1], 8, 8, 3), method="linear"
            ),
            "input_shapes": [("B", "T", 4, 4, 3)],
            "expected_output_shapes": [("B", "T", 8, 8, 3)],
            "run_only_dynamic": True,
            "post_check_onnx_graph": EG(
                [
                    "Transpose:BxTx3x4x4 -> Reshape -> Resize -> "
                    "Reshape:BxTx3x8x8 -> Transpose:BxTx8x8x3"
                ],
                symbols={"B": None, "T": None},
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_linear_doubled_unknown_size",
            "callable": lambda x: jimage.resize(
                x, (x.shape[0], 2 * x.shape[1], 2 * x.shape[2], 4), method="linear"
            ),
            "input_shapes": [("B", "H", "W", 4)],
            "run_only_dynamic": True,
            "post_check_onnx_graph": EG(
                [
                    (
                        "Transpose:Bx4xHxW -> Reshape -> Resize -> Reshape -> "
                        "Transpose",
                        {"attrs": {"Resize": {"mode": "linear"}}},
                    )
                ],
                symbols={"B": None, "H": None, "W": None},
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "resize_nearest_doubled_unknown_size",
            "callable": lambda x: jimage.resize(
                x, (x.shape[0], 2 * x.shape[1], 2 * x.shape[2], 4), method="nearest"
            ),
            "input_shapes": [("B", "H", "W", 4)],
            "run_only_dynamic": True,
            "post_check_onnx_graph": EG(
                [
                    (
                        "Range -> Cast -> Add -> Mul -> Div -> Floor -> Cast -> Gather",
                        {"counts": {"Range": 2, "Gather": 6}},
                    )
                ],
                must_absent=["Resize"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
    ],
)
class ImageResizePlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _RESIZE_PRIM
    _FUNC_NAME: ClassVar[str] = "resize"

    _SUPPORTED_METHODS: ClassVar[frozenset[str]] = frozenset(
        {"nearest", "linear", "cubic", "cubic_pytorch", "area", "lanczos3", "lanczos5"}
    )
    # The kernels ONNX Resize implements. The other methods need JAX's weights.
    _RESIZE_NODE_METHODS: ClassVar[frozenset[str]] = frozenset(
        {"linear", "cubic", "cubic_pytorch"}
    )

    @staticmethod
    def abstract_eval(
        image: AbstractValue,
        *,
        shape: Sequence[int | np.integer],
        method: str | jimage.ResizeMethod = "linear",
        antialias: bool = True,
        precision: object = None,
    ) -> ShapedArray:
        if shape is None:
            raise TypeError("resize requires a target shape")
        out_shape = _export_sizes(shape)
        # JAX returns a floating dtype for integer and boolean images, except
        # with nearest, and the width depends on the input and x64 setting.
        jax_resize_impl = _jax_resize_impl()
        return abstract_eval_via_jax(
            lambda x: jax_resize_impl(x, out_shape, method, antialias, precision),
            image,
        )

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        image_var = eqn.invars[0]
        out_var = eqn.outvars[0]

        params = dict(eqn.params)
        shape = _export_sizes(params["shape"])
        method = _canonical_method(_normalize_method(params.get("method", "linear")))
        antialias = bool(params.get("antialias", False))
        precision = params.get("precision", None)

        if method not in self._SUPPORTED_METHODS:
            raise NotImplementedError(f"resize method '{method}' is not supported")

        image_val = ctx.get_value_for_var(
            image_var, name_hint=ctx.fresh_name("resize_input")
        )
        opset = int(getattr(ctx.builder, "opset", 21))
        input_shape = _export_sizes(image_var.aval.shape)
        if len(input_shape) != len(shape):
            raise ValueError(
                f"resize shape {shape} does not match the input rank of {input_shape}"
            )
        # Both rules mirror jax.image.resize: cubic_pytorch with antialias is
        # cubic, and antialias only widens the kernel on downsampled axes.
        if method == "cubic_pytorch" and antialias:
            method = "cubic"
        resized_axes = [
            axis
            for axis, (size_in, size_out) in enumerate(zip(input_shape, shape))
            if not _same_size(size_in, size_out)
        ]
        antialias = antialias and any(
            _may_shrink(input_shape[axis], shape[axis]) for axis in resized_axes
        )
        sizes_known = all(
            isinstance(input_shape[axis], int) and isinstance(shape[axis], int)
            for axis in resized_axes
        )

        result_dtype = np.dtype(out_var.aval.dtype)
        result_ir_dtype = numpy_dtype_to_ir(result_dtype)
        # An empty result has no value to compute, only a shape to produce.
        empty = any(isinstance(size, int) and size == 0 for size in shape)
        if empty and _all_known(shape):
            ctx.bind_const_for_var(out_var, np.zeros(shape, dtype=result_dtype))
            return
        if not resized_axes:
            if image_val.dtype == result_ir_dtype:
                result = ctx.builder.op(
                    "Identity",
                    [image_val],
                    output=_new_value(ctx, "resize_identity", result_ir_dtype, shape),
                )
            else:
                result = cast_value_to_dtype(
                    ctx, image_val, result_ir_dtype, name_hint="resize_promoted"
                )
        elif method == "nearest" or empty:
            # Selecting indices also yields the shape of an empty result, whose
            # other sizes are unknown at export, for every method.
            if opset < 11 and not _all_known([shape[axis] for axis in resized_axes]):
                kind = "A nearest resize" if method == "nearest" else "An empty resize"
                raise NotImplementedError(
                    f"{kind} to a size unknown at export needs opset 11 for the "
                    "Range operator."
                )
            result = cast_value_to_dtype(
                ctx,
                _emit_nearest_gather(
                    ctx,
                    image_val,
                    input_shape=input_shape,
                    output_shape=shape,
                    resized_axes=resized_axes,
                ),
                result_ir_dtype,
                name_hint="resize_promoted",
            )
        elif (
            method in self._RESIZE_NODE_METHODS
            and len(resized_axes) <= 2
            # ONNX Runtime has no float64 Resize kernel.
            and result_ir_dtype != ir.DataType.DOUBLE
            and opset >= (18 if antialias else 11)
        ):
            result = _emit_canonical_resize(
                ctx,
                cast_value_to_dtype(
                    ctx, image_val, result_ir_dtype, name_hint="resize_promoted"
                ),
                input_shape=input_shape,
                output_shape=shape,
                resized_axes=resized_axes,
                method=method,
                antialias=antialias,
            )
        elif sizes_known:
            result = _emit_separable_resize(
                ctx,
                image_val,
                input_shape=input_shape,
                output_shape=shape,
                resized_axes=resized_axes,
                method=method,
                antialias=antialias,
                precision=precision,
                result_dtype=result_dtype,
            )
        else:
            if method not in self._RESIZE_NODE_METHODS:
                reason = f"the method '{method}'"
            elif len(resized_axes) > 2:
                reason = "more than two resized axes"
            elif result_ir_dtype == ir.DataType.DOUBLE:
                reason = "a float64 result"
            elif antialias:
                reason = "antialias below opset 18"
            else:
                reason = "opsets below 11"
            raise NotImplementedError(
                "jax.image.resize along an axis whose size is unknown at export "
                f"needs an ONNX Resize node, which does not cover {reason}. "
                "Give the resized axes static sizes."
            )
        ctx.bind_value_for_var(out_var, result)

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        # get_orig_impl reads "<store_attr>_<func_name>".
        storage_slot = f"__orig_impl___{cls._FUNC_NAME}"

        def _make_value(
            orig: Callable[..., jax.Array] | None,
        ) -> Callable[..., jax.Array]:
            if orig is None:
                raise RuntimeError("Original jax.image.resize not found")
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(
                image: ArrayLike,
                shape: Sequence[int | np.integer],
                method: str | jimage.ResizeMethod = "linear",
                antialias: bool = True,
                precision: object = None,
            ) -> jax.Array:
                return cls._PRIM.bind(
                    image,
                    shape=tuple(shape),
                    method=method,
                    antialias=antialias,
                    precision=precision,
                )

            return _patched

        return [
            AssignSpec(
                "jax.image",
                f"{cls._FUNC_NAME}_p",
                cls._PRIM,
                delete_if_missing=True,
            ),
            MonkeyPatchSpec(
                target="jax.image",
                attr=cls._FUNC_NAME,
                make_value=_make_value,
                delete_if_missing=False,
            ),
        ]


@ImageResizePlugin._PRIM.def_impl
def _resize_impl(
    image: ArrayLike,
    *,
    shape: Sequence[int | np.integer],
    method: str | jimage.ResizeMethod = "linear",
    antialias: bool = True,
    precision: object = None,
) -> jax.Array:
    orig = get_orig_impl(ImageResizePlugin._PRIM, ImageResizePlugin._FUNC_NAME)
    return orig(image, shape, method=method, antialias=antialias, precision=precision)


ImageResizePlugin._PRIM.def_abstract_eval(ImageResizePlugin.abstract_eval)
