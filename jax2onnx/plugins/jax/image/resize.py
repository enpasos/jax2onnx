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
from jax2onnx.plugins.jax.lax._index_utils import _const_i64
from jax2onnx.plugins.jax.numpy._common import abstract_eval_via_jax
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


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


def _emit(
    ctx: LoweringContextProtocol,
    op_type: str,
    inputs: Sequence[ir.Value],
    attributes: dict[str, Any] | None = None,
    *,
    name_hint: str,
    dtype: ir.DataType,
    shape: Sequence[int],
) -> ir.Value:
    output = ir.Value(name=ctx.fresh_name(name_hint), type=ir.TensorType(dtype))
    _stamp_type_and_shape(output, tuple(shape))
    return ctx.builder.op(op_type, list(inputs), attributes, output=output)


def _emit_reshape(
    ctx: LoweringContextProtocol,
    value: ir.Value,
    shape: Sequence[int],
    *,
    name_hint: str,
) -> ir.Value:
    target = _const_i64(ctx, np.asarray(shape, dtype=np.int64), f"{name_hint}_shape")
    dtype = value.dtype
    if dtype is None:
        raise TypeError("resize reshape operand is missing its dtype")
    return _emit(
        ctx, "Reshape", [value, target], name_hint=name_hint, dtype=dtype, shape=shape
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
    input_shape: Sequence[int],
    output_shape: Sequence[int],
    resized_axes: Sequence[int],
    method: str,
    antialias: bool,
) -> ir.Value:
    """Resize through ``(1, C, H, W)`` with only ``H`` and ``W`` resized.

    ONNX Runtime implements cubic Resize, and linear Resize for several layouts,
    only for 2-D inputs or this layout.
    """
    dtype = image.dtype
    if dtype is None:
        raise TypeError("resize operand is missing its dtype")
    rank = len(input_shape)
    kept_axes = [axis for axis in range(rank) if axis not in resized_axes]
    perm = [*kept_axes, *resized_axes]
    spatial_in = [input_shape[axis] for axis in resized_axes]
    spatial_out = [output_shape[axis] for axis in resized_axes]
    if len(resized_axes) == 1:
        spatial_in, spatial_out = [1, *spatial_in], [1, *spatial_out]
    folded = int(np.prod([input_shape[axis] for axis in kept_axes], dtype=np.int64))
    transposed_in = [input_shape[axis] for axis in perm]
    transposed_out = [output_shape[axis] for axis in perm]
    canonical_in = [1, folded, *spatial_in]
    canonical_out = [1, folded, *spatial_out]

    value = image
    if perm != list(range(rank)):
        value = _emit(
            ctx,
            "Transpose",
            [value],
            {"perm": perm},
            name_hint="resize_spatial_last",
            dtype=dtype,
            shape=transposed_in,
        )
    if transposed_in != canonical_in:
        value = _emit_reshape(ctx, value, canonical_in, name_hint="resize_nchw")

    empty_f32: npt.NDArray[np.float32] = np.asarray([], dtype=np.float32)
    roi = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name("resize_roi"), array=empty_f32
    )
    scales = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name("resize_scales"), array=empty_f32
    )
    sizes = _const_i64(ctx, np.asarray(canonical_out, dtype=np.int64), "resize_sizes")
    value = _emit(
        ctx,
        "Resize",
        [value, roi, scales, sizes],
        _resize_attributes(method, antialias),
        name_hint="resize_out",
        dtype=dtype,
        shape=canonical_out,
    )

    if transposed_out != canonical_out:
        value = _emit_reshape(ctx, value, transposed_out, name_hint="resize_unfolded")
    if perm != list(range(rank)):
        value = _emit(
            ctx,
            "Transpose",
            [value],
            {"perm": [int(axis) for axis in np.argsort(perm)]},
            name_hint="resize_restored",
            dtype=dtype,
            shape=output_shape,
        )
    return value


def _emit_nearest_gather(
    ctx: LoweringContextProtocol,
    image: ir.Value,
    *,
    input_shape: Sequence[int],
    output_shape: Sequence[int],
    resized_axes: Sequence[int],
) -> ir.Value:
    """Select JAX's nearest source index along each resized axis.

    Resize and Upsample round the sample position themselves and disagree with
    JAX's float32 ``floor((i + 0.5) * in / out)`` on some sizes, so the indices
    are taken from JAX instead.
    """
    dtype = image.dtype
    if dtype is None:
        raise TypeError("resize operand is missing its dtype")
    jax_resize_impl = _jax_resize_impl()
    current = [int(dim) for dim in input_shape]
    value = image
    for axis in resized_axes:
        size_in, size_out = current[axis], output_shape[axis]
        positions: npt.NDArray[np.float32] = np.arange(size_in, dtype=np.float32)
        indices = np.asarray(
            jax_resize_impl(positions, (size_out,), "nearest", False, None)
        ).astype(np.int64)
        current[axis] = size_out
        value = _emit(
            ctx,
            "Gather",
            [value, _const_i64(ctx, indices, "resize_nearest_indices")],
            {"axis": axis},
            name_hint="resize_nearest",
            dtype=dtype,
            shape=current,
        )
    return value


def _emit_separable_resize(
    ctx: LoweringContextProtocol,
    image: ir.Value,
    *,
    input_shape: Sequence[int],
    output_shape: Sequence[int],
    resized_axes: Sequence[int],
    method: str,
    antialias: bool,
    precision: object,
    result_dtype: np.dtype[Any],
) -> ir.Value:
    """Apply JAX's per-axis weight matrices with one MatMul per resized axis."""
    work_dtype = numpy_dtype_to_ir(result_dtype)
    value = cast_value_to_dtype(ctx, image, work_dtype, name_hint="resize_work")
    current = [int(dim) for dim in input_shape]
    value_shape = list(current)
    # Shrinking axes first keeps the intermediate tensors small.
    for axis in sorted(
        resized_axes, key=lambda axis: output_shape[axis] / input_shape[axis]
    ):
        size_in, size_out = current[axis], output_shape[axis]
        before = int(np.prod(current[:axis], dtype=np.int64))
        after = int(np.prod(current[axis + 1 :], dtype=np.int64))
        weights = _compute_axis_resize_weights(
            input_size=size_in,
            output_size=size_out,
            method=method,
            antialias=antialias,
            dtype=result_dtype,
            precision=precision,
        )
        if after == 1:
            operand_shape = [before, size_in]
            result_shape = [before, size_out]
        else:
            # (out, in) @ (before, in, after) broadcasts over ``before``, so the
            # axis is contracted in place without a Transpose.
            weights = weights.T
            outer = [] if before == 1 else [before]
            operand_shape = [*outer, size_in, after]
            result_shape = [*outer, size_out, after]
        if value_shape != operand_shape:
            value = _emit_reshape(
                ctx, value, operand_shape, name_hint="resize_axis_view"
            )
        weights_value = ctx.builder.add_initializer_from_array(
            name=ctx.fresh_name("resize_weights"), array=weights
        )
        operands = [value, weights_value] if after == 1 else [weights_value, value]
        value = _emit(
            ctx,
            "MatMul",
            operands,
            name_hint="resize_axis_out",
            dtype=work_dtype,
            shape=result_shape,
        )
        current[axis] = size_out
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
    ],
)
class ImageResizePlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _RESIZE_PRIM
    _FUNC_NAME: ClassVar[str] = "resize"

    _SUPPORTED_METHODS: ClassVar[frozenset[str]] = frozenset(
        {"nearest", "linear", "cubic", "cubic_pytorch", "area"}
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
        try:
            out_shape = tuple(int(dim) for dim in shape)
        except TypeError as exc:  # pragma: no cover - defensive
            raise TypeError("resize shape must be a sequence of integers") from exc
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
        shape = tuple(int(dim) for dim in params["shape"])
        method = _canonical_method(_normalize_method(params.get("method", "linear")))
        antialias = bool(params.get("antialias", False))
        precision = params.get("precision", None)

        if method not in self._SUPPORTED_METHODS:
            raise NotImplementedError(f"resize method '{method}' is not supported")

        image_val = ctx.get_value_for_var(
            image_var, name_hint=ctx.fresh_name("resize_input")
        )
        opset = int(getattr(ctx.builder, "opset", 21))
        input_shape = tuple(int(dim) for dim in image_var.aval.shape)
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
            if size_in != size_out
        ]
        if all(shape[axis] >= input_shape[axis] for axis in resized_axes):
            antialias = False

        result_dtype = np.dtype(out_var.aval.dtype)
        result_ir_dtype = numpy_dtype_to_ir(result_dtype)
        if not resized_axes:
            if image_val.dtype == result_ir_dtype:
                result = _emit(
                    ctx,
                    "Identity",
                    [image_val],
                    name_hint="resize_identity",
                    dtype=result_ir_dtype,
                    shape=shape,
                )
            else:
                result = cast_value_to_dtype(
                    ctx, image_val, result_ir_dtype, name_hint="resize_promoted"
                )
        elif method == "nearest":
            result = _emit_nearest_gather(
                ctx,
                image_val,
                input_shape=input_shape,
                output_shape=shape,
                resized_axes=resized_axes,
            )
        elif (
            method != "area"
            and len(resized_axes) <= 2
            # ONNX Runtime has no float64 Resize kernel.
            and result_ir_dtype != ir.DataType.DOUBLE
            and opset >= (18 if antialias else 11)
            and precision in (None, jax.lax.Precision.DEFAULT)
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
        else:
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
