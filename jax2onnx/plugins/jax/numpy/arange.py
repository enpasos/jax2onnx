# jax2onnx/plugins/jax/numpy/arange.py

from __future__ import annotations

from typing import Any, Callable, ClassVar, Final, Sequence, cast

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    Literal,
    ShapedArray,
    Tracer,
    dim_constant,
)

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins.jax.numpy._common import get_orig_impl, make_jnp_primitive
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)
from jax2onnx.utils.shape_poly import is_dim_expr


_DYNAMIC_DIM_LABEL: Final[str] = "JAX2ONNX_DYNAMIC_DIM_SENTINEL"
_JNP_ARANGE_ORIG: Final = jnp.arange
_OPSET27_NATIVE_RANGE_DTYPES: Final[frozenset[np.dtype[Any]]] = frozenset(
    {
        np.dtype(np.float16),
        np.dtype(jnp.bfloat16),
    }
)


# Integer dtypes accepted by ONNX ``Range``. Other integer results, and results
# with a bound that does not fit the dtype, are computed in int64 and cast,
# which wraps like JAX's integer arithmetic.
_NATIVE_RANGE_INT_DTYPES: Final[frozenset[np.dtype[Any]]] = frozenset(
    {
        np.dtype(np.int16),
        np.dtype(np.int32),
        np.dtype(np.int64),
    }
)
# Largest float64 below 2**63; a larger value has no defined Cast to int64.
_INT64_CAST_MAX: Final[float] = float(np.nextafter(np.float64(2.0**63), 0.0))


def _resolve_symbolic_dynamic_dim() -> Any | None:
    try:
        return jax.export.symbolic_shape(_DYNAMIC_DIM_LABEL)[0]
    except Exception:  # pragma: no cover - best effort for older JAX builds
        return None


_SYMBOLIC_DYNAMIC_DIM: Any | None = _resolve_symbolic_dynamic_dim()


class _DynamicDimSentinel:
    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - simple helper
        return _DYNAMIC_DIM_LABEL

    __str__ = __repr__

    def __hash__(self) -> int:
        return hash(_DYNAMIC_DIM_LABEL)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _DynamicDimSentinel)

    # Comparison hooks keep JAX shape checks from erroring on symbolic dims.
    def __ge__(self, other: object) -> bool:
        if isinstance(other, (int, np.integer)):
            return True
        return NotImplemented

    def __gt__(self, other: object) -> bool:
        if isinstance(other, (int, np.integer)):
            return True
        return NotImplemented

    def __le__(self, other: object) -> bool:
        if isinstance(other, (int, np.integer)):
            return False
        return NotImplemented

    def __lt__(self, other: object) -> bool:
        if isinstance(other, (int, np.integer)):
            return False
        return NotImplemented

    # Arithmetic hooks keep symbolic dims flowing through shape math.
    def __mul__(self, other: object) -> "_DynamicDimSentinel":
        if isinstance(other, (int, np.integer)):
            return self
        return NotImplemented

    def __rmul__(self, other: object) -> "_DynamicDimSentinel":
        if isinstance(other, (int, np.integer)):
            return self
        return NotImplemented

    def __add__(self, other: object) -> "_DynamicDimSentinel":
        if isinstance(other, (int, np.integer)):
            return self
        return NotImplemented

    def __radd__(self, other: object) -> "_DynamicDimSentinel":
        if isinstance(other, (int, np.integer)):
            return self
        return NotImplemented

    def __sub__(self, other: object) -> "_DynamicDimSentinel":
        if isinstance(other, (int, np.integer)):
            return self
        return NotImplemented

    def __rsub__(self, other: object) -> "_DynamicDimSentinel":
        if isinstance(other, (int, np.integer)):
            return self
        return NotImplemented

    def __floordiv__(self, other: object) -> "_DynamicDimSentinel":
        if isinstance(other, (int, np.integer)):
            return self
        return NotImplemented

    def __rfloordiv__(self, other: object) -> "_DynamicDimSentinel":
        if isinstance(other, (int, np.integer)):
            return self
        return NotImplemented

    def dimension_as_value(self) -> Any:  # pragma: no cover - compatibility helper
        if _SYMBOLIC_DYNAMIC_DIM is not None:
            return _SYMBOLIC_DYNAMIC_DIM.dimension_as_value()
        return dim_constant(1)


DATA_DEPENDENT_DYNAMIC_DIM: Final[_DynamicDimSentinel] = _DynamicDimSentinel()


_ARANGE_PRIM: Final = make_jnp_primitive("jax.numpy.arange")


def _as_scalar(aval: AbstractValue | Literal | None) -> float | int | None:
    """Best-effort extraction of a scalar literal from an abstract value."""
    if aval is None:
        return None
    val = getattr(aval, "val", None)
    if val is None:
        return None
    arr = np.asarray(val)
    if arr.shape:
        return None
    scalar = arr.item()
    if isinstance(scalar, (bool, np.bool_, int, np.integer)):
        return int(scalar)
    if isinstance(scalar, (float, np.floating)):
        return float(scalar)
    return None


def _static_scalar(value: object) -> float | int | None:
    if isinstance(value, (Tracer, jax.Array)):
        return None
    try:
        arr = np.asarray(value)
    except Exception:
        return None
    if arr.shape:
        return None
    scalar = arr.item()
    if isinstance(scalar, (bool, np.bool_, int, np.integer)):
        return int(scalar)
    if isinstance(scalar, (float, np.floating)):
        return float(scalar)
    return None


def _symbolic_length(values: Sequence[object]) -> Any | None:
    """Return the length of a sequence between symbolic dimensions.

    ``jnp.arange(x.shape[0])`` has as many elements as ``x`` has rows. Keeping
    that size lets the result combine with other arrays of the same batch.
    """
    start, stop, *rest = values
    step = rest[0] if rest else 1
    if not (is_dim_expr(start) or is_dim_expr(stop)):
        return None
    if not all(
        is_dim_expr(bound) or type(bound) is int or isinstance(bound, np.integer)
        for bound in (start, stop)
    ):
        return None
    if not (type(step) is int or isinstance(step, np.integer)) or step == 0:
        return None
    stride = int(cast(int, step))
    first, last = cast(Any, start), cast(Any, stop)
    distance = last - first if stride > 0 else first - last
    return jax.core.max_dim(0, distance + abs(stride) - 1) // abs(stride)


def _all_scalars(
    avals: Sequence[AbstractValue | Literal | None],
) -> list[float | int] | None:
    scalars: list[float | int] = []
    for aval in avals:
        if isinstance(aval, Literal):
            arr = np.asarray(aval.val)
            if arr.shape:
                return None
            scalars.append(arr.item())
            continue
        scalar = _as_scalar(aval)
        if scalar is None:
            return None
        scalars.append(scalar)
    return scalars


def _normalize_args(values: Sequence[float | int]) -> tuple[float, float, float]:
    if len(values) == 1:
        return 0.0, float(values[0]), 1.0
    if len(values) == 2:
        return float(values[0]), float(values[1]), 1.0
    if len(values) == 3:
        start, stop, step = values
        return float(start), float(stop), float(step)
    raise TypeError(
        f"jnp.arange expects 1 to 3 positional arguments, got {len(values)}"
    )


def _determine_length(values: Sequence[float | int]) -> int | None:
    start, stop, step = _normalize_args(values)
    if step == 0:
        return None
    try:
        if len(values) == 1:
            arr = np.arange(stop)
        elif len(values) == 2:
            arr = np.arange(start, stop)
        else:
            arr = np.arange(start, stop, step)
    except Exception:
        return None
    return int(arr.size)


def _static_bounds(
    invars: Sequence[Any],
    static_args: Sequence[float | int | None] | None,
) -> tuple[float | int | None, ...]:
    """Return the bounds known at export time, ``None`` for traced ones.

    A scalar passed to ``jnp.arange`` comes back as passed and takes precedence
    over its traced literal, which is float32 under default JAX settings.
    """
    declared: Sequence[float | int | None] = (None,) * len(invars)
    if static_args is not None and len(static_args) == len(invars):
        declared = static_args
    return tuple(
        (
            static
            if static is not None
            else _as_scalar(var) if isinstance(var, Literal) else None
        )
        for var, static in zip(invars, declared)
    )


def _fits_integer_dtype(
    var: Any, static: float | int | None, dtype: np.dtype[Any]
) -> bool:
    """Whether converting this integer bound to ``dtype`` keeps its value."""
    if static is not None:
        info = np.iinfo(dtype)
        return bool(info.min <= static <= info.max)
    return bool(np.can_cast(np.dtype(var.aval.dtype), dtype, casting="safe"))


def _wrapped_int64(value: float | int) -> int:
    """Wrap a Python integer into the int64 range, like an ONNX ``Cast``."""
    return (int(value) + 2**63) % 2**64 - 2**63


def _maybe_cast_value(
    ctx: LoweringContextProtocol,
    value: ir.Value,
    target_enum: ir.DataType,
    name_hint: str,
) -> ir.Value:
    current_type = getattr(value, "type", None)
    current_dtype = getattr(current_type, "dtype", None)
    if current_dtype == target_enum:
        return value
    builder = getattr(ctx, "builder", None)
    if builder is None:
        raise AttributeError("IR build context missing builder for arange lowering")
    cast_val = cast(
        ir.Value,
        builder.Cast(
            value,
            _outputs=[ctx.fresh_name(name_hint)],
            to=int(target_enum.value),
        ),
    )
    cast_val.type = ir.TensorType(target_enum)
    shape_obj = getattr(value, "shape", None)
    dims = None
    if shape_obj is not None:
        dims = getattr(shape_obj, "dims", None)
        if dims is None:
            try:
                dims = tuple(shape_obj)
            except TypeError:
                dims = None
    _stamp_type_and_shape(cast_val, tuple(dims) if dims is not None else ())
    _ensure_value_metadata(ctx, cast_val)
    return cast_val


def _emit_typed(
    ctx: LoweringContextProtocol,
    value: ir.Value,
    dtype_enum: ir.DataType,
    shape: tuple[int | ir.SymbolicDim | None | str, ...],
) -> ir.Value:
    value.type = ir.TensorType(dtype_enum)
    _stamp_type_and_shape(value, shape)
    _ensure_value_metadata(ctx, value)
    return value


def _integer_sequence_from_float_bounds(
    ctx: LoweringContextProtocol,
    start: ir.Value,
    limit: ir.Value,
    delta: ir.Value,
    start_integer: ir.Value | None,
    delta_integer: ir.Value | None,
    result_dtype: np.dtype[Any],
    output_name: str,
    final_shape: tuple[int | ir.SymbolicDim | None | str, ...],
) -> ir.Value:
    """Build ``start + delta * iota(n)`` in int64 from float64 bounds.

    Mirrors ``jnp.arange`` for an integer dtype with non-integer bounds: the
    length ``ceil((limit - start) / delta)`` comes from the original bounds, and
    ``start`` and ``delta`` are converted to the result dtype before the
    arithmetic. Casting the bounds before ``Range`` would instead truncate
    ``limit`` and shorten the sequence.

    JAX converts each bound by its own type. A float bound saturates and is
    truncated toward zero. An integer bound wraps; ``start_integer`` and
    ``delta_integer`` carry such a bound in its integer dtype and are ``None``
    for a float bound. A float bound at or beyond 2**63 is clipped just below
    it, where JAX saturates at the largest value of a 64-bit dtype.
    """
    builder = ctx.builder
    f64 = ir.DataType.DOUBLE
    i64 = ir.DataType.INT64
    scalar: tuple[int | ir.SymbolicDim | None | str, ...] = ()

    span = _emit_typed(
        ctx,
        builder.Sub(limit, start, _outputs=[ctx.fresh_name("arange_span")]),
        f64,
        scalar,
    )
    ratio = _emit_typed(
        ctx,
        builder.Div(span, delta, _outputs=[ctx.fresh_name("arange_ratio")]),
        f64,
        scalar,
    )
    count_f = _emit_typed(
        ctx,
        builder.Ceil(ratio, _outputs=[ctx.fresh_name("arange_count_f")]),
        f64,
        scalar,
    )
    count = _emit_typed(
        ctx,
        builder.Cast(
            count_f,
            _outputs=[ctx.fresh_name("arange_count")],
            to=int(i64.value),
        ),
        i64,
        scalar,
    )

    def _to_int64(
        value: ir.Value, integer_value: ir.Value | None, tag: str
    ) -> ir.Value:
        if integer_value is not None:
            # The final Cast to the result dtype wraps this bound.
            return _maybe_cast_value(ctx, integer_value, i64, f"arange_{tag}_i64")
        info = np.iinfo(result_dtype)
        lo = ctx.bind_const_for_var(object(), np.asarray(info.min, np.float64))
        hi = ctx.bind_const_for_var(
            object(), np.asarray(min(float(info.max), _INT64_CAST_MAX), np.float64)
        )
        value = _emit_typed(
            ctx,
            builder.Clip(
                value, lo, hi, _outputs=[ctx.fresh_name(f"arange_{tag}_clip")]
            ),
            f64,
            scalar,
        )
        return _emit_typed(
            ctx,
            builder.Cast(
                value,
                _outputs=[ctx.fresh_name(f"arange_{tag}_i64")],
                to=int(i64.value),
            ),
            i64,
            scalar,
        )

    start_i = _to_int64(start, start_integer, "start")
    delta_i = _to_int64(delta, delta_integer, "delta")
    zero = ctx.bind_const_for_var(object(), np.asarray(0, np.int64))
    one = ctx.bind_const_for_var(object(), np.asarray(1, np.int64))
    iota = _emit_typed(
        ctx,
        builder.Range(zero, count, one, _outputs=[ctx.fresh_name("arange_iota")]),
        i64,
        final_shape,
    )
    scaled = _emit_typed(
        ctx,
        builder.Mul(iota, delta_i, _outputs=[ctx.fresh_name("arange_scaled")]),
        i64,
        final_shape,
    )
    return _emit_typed(
        ctx,
        builder.Add(start_i, scaled, _outputs=[output_name]),
        i64,
        final_shape,
    )


def _with_ir_shape_dims(shape: Sequence[object]) -> tuple[object, ...]:
    return tuple(
        _DYNAMIC_DIM_LABEL if dim is DATA_DEPENDENT_DYNAMIC_DIM else dim
        for dim in shape
    )


@register_native_primitive(
    jaxpr_primitive=_ARANGE_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.arange.html",
    onnx=[
        {
            "component": "Range",
            "doc": "https://onnx.ai/onnx/operators/onnx__Range.html",
        },
        {"component": "Cast", "doc": "https://onnx.ai/onnx/operators/onnx__Cast.html"},
        {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
        {"component": "Ceil", "doc": "https://onnx.ai/onnx/operators/onnx__Ceil.html"},
        {"component": "Clip", "doc": "https://onnx.ai/onnx/operators/onnx__Clip.html"},
        {"component": "Div", "doc": "https://onnx.ai/onnx/operators/onnx__Div.html"},
        {"component": "Mul", "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html"},
        {"component": "Sub", "doc": "https://onnx.ai/onnx/operators/onnx__Sub.html"},
    ],
    since="0.5.2",
    context="primitives.jnp",
    component="arange",
    testcases=[
        {
            "testcase": "arange_data_dependent_indices",
            "callable": lambda x: jnp.arange(x.shape[1]),
            "input_shapes": [(3, 10)],
            "input_dtypes": [jnp.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 0.0},
                            1: {"const": 10.0},
                            2: {"const": 1.0},
                        },
                        "path": "Range:10",
                    }
                ]
            ),
        },
        {
            "testcase": "arange_stop_only_concrete_input_val",
            "callable": lambda stop: jnp.arange(stop, dtype=jnp.float32),
            "input_values": [np.array(5.0, dtype=np.float32)],
            "expected_output_shapes": [(_DYNAMIC_DIM_LABEL,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 0.0},
                            2: {"const": 1.0},
                        },
                        "path": "Range:B",
                    }
                ],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_start_stop_concrete_input_val",
            "callable": lambda start, stop: jnp.arange(start, stop, dtype=jnp.float32),
            "input_values": [
                np.array(2.0, dtype=np.float32),
                np.array(7.0, dtype=np.float32),
            ],
            "expected_output_shapes": [(_DYNAMIC_DIM_LABEL,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            2: {"const": 1.0},
                        },
                        "path": "Range:B",
                    }
                ],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_start_stop_step_concrete_input_val",
            "callable": lambda start, stop, step: jnp.arange(
                start, stop, step, dtype=jnp.float32
            ),
            "input_values": [
                np.array(1.0, dtype=np.float32),
                np.array(7.0, dtype=np.float32),
                np.array(2.0, dtype=np.float32),
            ],
            "expected_output_shapes": [(_DYNAMIC_DIM_LABEL,)],
            "post_check_onnx_graph": EG(
                ["Range:B"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_float_concrete_input_val",
            "callable": lambda start, stop, step: jnp.arange(
                start, stop, step, dtype=jnp.float32
            ),
            "input_values": [
                np.array(1.0, dtype=np.float32),
                np.array(4.5, dtype=np.float32),
                np.array(0.5, dtype=np.float32),
            ],
            "expected_output_shapes": [(_DYNAMIC_DIM_LABEL,)],
            "post_check_onnx_graph": EG(
                ["Range:B"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_stop_only_int",
            "callable": lambda: jnp.arange(5),
            "input_values": [],
            "x64_expected_output_shapes": [(5,)],
            "x32_expected_output_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 0.0},
                            1: {"const": 5.0},
                            2: {"const": 1.0},
                        },
                        "path": "Range:5",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_stop_only_float",
            "callable": lambda: jnp.arange(5.0),
            "input_values": [],
            "expected_output_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 0.0},
                            1: {"const": 5.0},
                            2: {"const": 1.0},
                        },
                        "path": "Range:5",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_start_stop_int",
            "callable": lambda: jnp.arange(2, 7),
            "input_values": [],
            "x64_expected_output_shapes": [(5,)],
            "x32_expected_output_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 2.0},
                            1: {"const": 7.0},
                            2: {"const": 1.0},
                        },
                        "path": "Range:5",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_start_stop_step_int",
            "callable": lambda: jnp.arange(1, 10, 2),
            "input_values": [],
            "x64_expected_output_shapes": [(5,)],
            "x32_expected_output_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 1.0},
                            1: {"const": 10.0},
                            2: {"const": 2.0},
                        },
                        "path": "Range:5",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_empty_result_pos_step",
            "callable": lambda: jnp.arange(5, 2, 1),
            "input_values": [],
            "x64_expected_output_shapes": [(0,)],
            "x32_expected_output_shapes": [(0,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 5.0},
                            1: {"const": 2.0},
                            2: {"const": 1.0},
                        },
                        "path": "Range:0",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_empty_result_neg_step",
            "callable": lambda: jnp.arange(2, 5, -1),
            "input_values": [],
            "x64_expected_output_shapes": [(0,)],
            "x32_expected_output_shapes": [(0,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 2.0},
                            1: {"const": 5.0},
                            2: {"const": -1.0},
                        },
                        "path": "Range:0",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_negative_step",
            "callable": lambda: jnp.arange(5, 0, -1),
            "input_values": [],
            "x64_expected_output_shapes": [(5,)],
            "x32_expected_output_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 5.0},
                            1: {"const": 0.0},
                            2: {"const": -1.0},
                        },
                        "path": "Range:5",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_float_step_explicit_dtype",
            "callable": lambda: jnp.arange(1.0, 2.0, 0.25, dtype=jnp.float32),
            "input_values": [],
            "expected_output_shapes": [(4,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 1.0},
                            1: {"const": 2.0},
                            2: {"const": 0.25},
                        },
                        "path": "Range:4",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_float_step_inferred_dtype",
            "callable": lambda: jnp.arange(0.0, 1.0, 0.3),
            "input_values": [],
            "expected_output_shapes": [(4,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 0.0},
                            1: {"const": 1.0},
                            2: {"const": 0.3},
                        },
                        "path": "Range:4",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_stop_zero",
            "callable": lambda: jnp.arange(0),
            "input_values": [],
            "x64_expected_output_shapes": [(0,)],
            "x32_expected_output_shapes": [(0,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 0.0},
                            1: {"const": 0.0},
                            2: {"const": 1.0},
                        },
                        "path": "Range:0",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_start_equals_stop",
            "callable": lambda: jnp.arange(5, 5, 1),
            "input_values": [],
            "x64_expected_output_shapes": [(0,)],
            "x32_expected_output_shapes": [(0,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 5.0},
                            1: {"const": 5.0},
                            2: {"const": 1.0},
                        },
                        "path": "Range:0",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_large_numbers_int",
            "callable": lambda: jnp.arange(1000, 1010, 1, dtype=jnp.int32),
            "input_values": [],
            "x64_expected_output_shapes": [(10,)],
            "x32_expected_output_shapes": [(10,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            0: {"const": 1000.0},
                            1: {"const": 1010.0},
                            2: {"const": 1.0},
                        },
                        "path": "Range:10",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_stop_only_uint8",
            "callable": lambda: jnp.arange(4, dtype=jnp.uint8),
            "input_values": [],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.uint8],
            "post_check_onnx_graph": EG(
                ["Range:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_dynamic_stop_uint8_wraps",
            "callable": lambda stop: jnp.arange(stop, dtype=jnp.uint8),
            "input_values": [np.array(258, dtype=np.int32)],
            "expected_output_shapes": [(_DYNAMIC_DIM_LABEL,)],
            "expected_output_dtypes": [np.uint8],
            "post_check_onnx_graph": EG(
                ["Range:B -> Cast:B"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_dynamic_stop_int16_wraps",
            "callable": lambda stop: jnp.arange(stop, dtype=jnp.int16),
            "input_values": [np.array(40000, dtype=np.int32)],
            "expected_output_shapes": [(_DYNAMIC_DIM_LABEL,)],
            "expected_output_dtypes": [np.int16],
            "post_check_onnx_graph": EG(
                ["Range:B -> Cast:B"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_static_float_stop_int32_keeps_length",
            "callable": lambda: jnp.arange(3.5, dtype=jnp.int32),
            "input_values": [],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Range:4 -> Mul:4 -> Add:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "arange_dynamic_float_stop_uint8_keeps_length",
            "callable": lambda stop: jnp.arange(stop, dtype=jnp.uint8),
            "input_values": [np.array(3.5, dtype=np.float32)],
            "expected_output_shapes": [(_DYNAMIC_DIM_LABEL,)],
            "expected_output_dtypes": [np.uint8],
            "post_check_onnx_graph": EG(
                ["Range:B -> Mul:B -> Add:B -> Cast:B"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
    ],
)
class JnpArangePlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _ARANGE_PRIM
    _FUNC_NAME: ClassVar[str] = "arange"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        *in_avals: AbstractValue,
        dtype: np.dtype[Any] | type,
        static_args: tuple[float | int | None, ...] | None = None,
        length: Any | None = None,
    ) -> ShapedArray:
        result_dtype = np.dtype(dtype)
        if length is not None:
            return ShapedArray((length,), result_dtype)
        scalars = None
        if static_args is not None and len(static_args) == len(in_avals):
            if all(val is not None for val in static_args):
                scalars = list(cast(Sequence[float | int], static_args))
        if scalars is None:
            scalars = _all_scalars(in_avals)
        if scalars is None:
            shape: tuple[int | _DynamicDimSentinel, ...] = (DATA_DEPENDENT_DYNAMIC_DIM,)
        else:
            static_length = _determine_length(scalars)
            length_dim: int | _DynamicDimSentinel = (
                DATA_DEPENDENT_DYNAMIC_DIM
                if static_length is None
                else int(static_length)
            )
            shape = (length_dim,)
        return ShapedArray(shape, result_dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        params = getattr(eqn, "params", {})
        out_var = eqn.outvars[0]
        result_dtype: np.dtype[Any] = np.dtype(out_var.aval.dtype)
        target_enum: ir.DataType = numpy_dtype_to_ir(result_dtype)
        builder = getattr(ctx, "builder", None)
        if builder is None:
            raise AttributeError("IR build context missing builder for arange lowering")
        use_native_range_dtype = (
            int(getattr(builder, "opset", 0) or 0) >= 27
            and result_dtype in _OPSET27_NATIVE_RANGE_DTYPES
        )
        integer_result = jnp.issubdtype(result_dtype, np.integer)
        statics = _static_bounds(eqn.invars, params.get("static_args"))
        bound_is_float = tuple(
            jnp.issubdtype(np.dtype(var.aval.dtype), np.inexact) for var in eqn.invars
        )
        float_bounds = integer_result and any(bound_is_float)
        if float_bounds:
            # Keep the bounds in float64 so the length follows the original
            # (non-integer) bounds; see _integer_sequence_from_float_bounds.
            range_dtype: np.dtype[Any] = np.dtype(np.float64)
        elif integer_result and not (
            result_dtype in _NATIVE_RANGE_INT_DTYPES
            and all(
                _fits_integer_dtype(var, static, result_dtype)
                for var, static in zip(eqn.invars, statics)
            )
        ):
            # Casting a bound that does not fit would change the length:
            # jnp.arange(40000, dtype=int16) has 40000 elements that wrap.
            range_dtype = np.dtype(np.int64)
        elif result_dtype not in _OPSET27_NATIVE_RANGE_DTYPES or use_native_range_dtype:
            range_dtype = result_dtype
        else:
            range_dtype = np.dtype(np.float32)
        range_enum: ir.DataType = numpy_dtype_to_ir(range_dtype)

        def _const(value: float | int, tag: str) -> ir.Value:
            arr = np.asarray(value, dtype=range_dtype)
            const_value: ir.Value = ctx.bind_const_for_var(object(), arr)
            return const_value

        def _int64_const(value: float | int) -> ir.Value:
            const_value: ir.Value = ctx.bind_const_for_var(
                object(), np.asarray(_wrapped_int64(value), dtype=np.int64)
            )
            return const_value

        literal_args: list[float | int] | None = []
        input_vals: list[ir.Value] = []
        # With float_bounds: each integer bound in its own dtype, else None.
        integer_vals: list[ir.Value | None] = []
        for idx, var in enumerate(eqn.invars):
            static = statics[idx] if float_bounds else None
            if static is not None:
                # JAX sizes the sequence from the scalars it was given, so
                # these replace the traced literals.
                input_vals.append(_const(static, f"arg{idx}"))
                integer_vals.append(
                    None if bound_is_float[idx] else _int64_const(static)
                )
            else:
                val = ctx.get_value_for_var(
                    var,
                    name_hint=ctx.fresh_name("arange_arg"),
                )
                input_vals.append(
                    _maybe_cast_value(ctx, val, range_enum, f"arange_cast_{idx}")
                )
                integer_vals.append(None if bound_is_float[idx] else val)
            if literal_args is not None and isinstance(var, Literal):
                literal_value = cast(float | int, np.asarray(var.val).item())
                literal_args.append(literal_value)
            else:
                literal_args = None

        if len(input_vals) == 1:
            start_val = _const(0, "start")
            limit_val = input_vals[0]
            delta_val = _const(1, "delta")
        elif len(input_vals) == 2:
            start_val, limit_val = input_vals
            delta_val = _const(1, "delta")
        elif len(input_vals) == 3:
            start_val, limit_val, delta_val = input_vals
        else:
            raise TypeError(
                f"jnp.arange lowering expects 1 to 3 inputs, got {len(input_vals)}"
            )

        start_integer: ir.Value | None = None
        delta_integer: ir.Value | None = None
        if float_bounds:
            start_integer = integer_vals[0] if len(input_vals) >= 2 else _int64_const(0)
            delta_integer = integer_vals[2] if len(input_vals) == 3 else _int64_const(1)

        start_val = _maybe_cast_value(ctx, start_val, range_enum, "arange_start")
        limit_val = _maybe_cast_value(ctx, limit_val, range_enum, "arange_limit")
        delta_val = _maybe_cast_value(ctx, delta_val, range_enum, "arange_delta")

        out_spec = ctx.get_value_for_var(
            out_var,
            name_hint=ctx.fresh_name("arange_out"),
        )
        out_name = getattr(out_spec, "name", None) or ctx.fresh_name("arange_out")
        length_hint: int | None = None
        if literal_args is not None:
            try:
                length_hint = _determine_length(literal_args)
            except Exception:
                length_hint = None
        if length_hint is None:
            static_args = params.get("static_args")
            if static_args is not None and all(val is not None for val in static_args):
                try:
                    length_hint = _determine_length(static_args)
                except Exception:
                    length_hint = None

        if length_hint is not None:
            final_shape: tuple[int | ir.SymbolicDim | None | str, ...] = (
                int(length_hint),
            )
        else:
            out_shape = tuple(getattr(out_var.aval, "shape", ()))
            final_shape = cast(
                tuple[int | ir.SymbolicDim | None | str, ...],
                _with_ir_shape_dims(out_shape),
            )

        if float_bounds:
            range_enum = ir.DataType.INT64
        range_output_name = (
            out_name if range_enum == target_enum else ctx.fresh_name("arange_range")
        )
        if float_bounds:
            result = _integer_sequence_from_float_bounds(
                ctx,
                start_val,
                limit_val,
                delta_val,
                start_integer,
                delta_integer,
                result_dtype,
                range_output_name,
                final_shape,
            )
        else:
            result = builder.Range(
                start_val,
                limit_val,
                delta_val,
                _outputs=[range_output_name],
            )
            result.type = ir.TensorType(range_enum)

        _stamp_type_and_shape(result, final_shape)
        _ensure_value_metadata(ctx, result)

        final_result = result
        if range_enum != target_enum:
            final_result = cast(
                ir.Value,
                builder.Cast(
                    result,
                    _outputs=[out_name],
                    to=int(target_enum.value),
                ),
            )
            final_result.type = ir.TensorType(target_enum)
            _stamp_type_and_shape(final_result, final_shape)
            _ensure_value_metadata(ctx, final_result)

        bind_value = getattr(ctx, "bind_value_for_var", None)
        if not callable(bind_value):
            raise AttributeError("IR build context missing bind_value_for_var")
        bind_value(out_var, final_result)

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        storage_slot = f"__orig_impl__{cls._FUNC_NAME}"

        def _make_value(
            orig: Callable[..., jax.Array] | None,
        ) -> Callable[..., jax.Array]:
            if orig is None:
                raise RuntimeError("Original jnp.arange not found")
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(*args: Any, **kwargs: Any) -> jax.Array:
                dtype_param: np.dtype[Any] | type | None = kwargs.pop("dtype", None)

                start_kw = kwargs.pop("start", None)
                stop_kw = kwargs.pop("stop", None)
                step_kw = kwargs.pop("step", None)
                if kwargs:
                    raise TypeError(
                        f"Unsupported keyword arguments for jnp.arange: {tuple(kwargs.keys())}"
                    )

                num_args = len(args)
                if num_args > 3:
                    return orig(
                        *args,
                        dtype=dtype_param,
                        start=start_kw,
                        stop=stop_kw,
                        step=step_kw,
                    )

                if num_args == 0:
                    if stop_kw is None:
                        raise TypeError(
                            "jnp.arange requires 'stop' when using keyword arguments."
                        )
                    start = 0 if start_kw is None else start_kw
                    stop = stop_kw
                    step = 1 if step_kw is None else step_kw
                elif num_args == 1:
                    if start_kw is not None or stop_kw is not None:
                        return orig(
                            *args,
                            dtype=dtype_param,
                            start=start_kw,
                            stop=stop_kw,
                            step=step_kw,
                        )
                    start = 0
                    stop = args[0]
                    step = 1 if step_kw is None else step_kw
                elif num_args == 2:
                    if start_kw is not None or stop_kw is not None:
                        return orig(
                            *args,
                            dtype=dtype_param,
                            start=start_kw,
                            stop=stop_kw,
                            step=step_kw,
                        )
                    start, stop = args
                    step = 1 if step_kw is None else step_kw
                else:  # num_args == 3
                    if any(v is not None for v in (start_kw, stop_kw, step_kw)):
                        return orig(
                            *args,
                            dtype=dtype_param,
                            start=start_kw,
                            stop=stop_kw,
                            step=step_kw,
                        )
                    start, stop, step = args

                values: list[Any] = [start, stop]
                if step_kw is not None or num_args == 3 or step != 1:
                    values.append(step)
                static_args = tuple(_static_scalar(v) for v in values)
                if dtype_param is None:
                    prepared_dtype = jnp.result_type(*values)
                else:
                    prepared_dtype = jax.eval_shape(
                        lambda: jnp.asarray(0, dtype=dtype_param)
                    ).dtype
                return cls._PRIM.bind(
                    *values,
                    dtype=np.dtype(prepared_dtype),
                    static_args=static_args,
                    length=_symbolic_length(values),
                )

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


@JnpArangePlugin._PRIM.def_impl
def _arange_impl(
    *args: Any,
    dtype: np.dtype[Any] | type | None = None,
    static_args: tuple[float | int | None, ...] | None = None,
    length: Any | None = None,
) -> jax.Array:
    try:
        orig = get_orig_impl(JnpArangePlugin._PRIM, JnpArangePlugin._FUNC_NAME)
    except RuntimeError:
        orig = _JNP_ARANGE_ORIG
    return orig(*args, dtype=dtype)


JnpArangePlugin._PRIM.def_abstract_eval(JnpArangePlugin.abstract_eval)
