# jax2onnx/plugins/jax/lax/broadcast_in_dim.py

import itertools
from typing import Any, Callable, Optional, Set, cast
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import fresh_var_like, new_jaxpr_eqn

from jax2onnx.converter.typing_support import (
    LoweringContextProtocol,
    NativeLoweringContext,
)
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._loop_extent_meta import (
    propagate_axis0_override,
    set_axis0_override,
)
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx.plugins._complex_utils import (
    _base_dtype_for_complex,
    ensure_packed_real_pair,
)
from jax2onnx.plugins.jax.lax._index_utils import (
    _builder_op,
    _const_i64,
    _lower_i64_vector,
    _shape_of,
)
from jax2onnx.ir_utils import (
    const_value_to_numpy,
    ir_dtype_to_numpy,
    numpy_dtype_to_ir,
    tensor_to_numpy,
)
from jax2onnx.converter.ir_optimizations import _get_attr as _iro_get_attr
from jax2onnx.converter.ir_optimizations import _node_inputs as _iro_node_inputs


def _dynamic_or_constant(
    specs: Any, *, symbols: Any | None = None
) -> Callable[[Any], bool]:
    dynamic_checker = EG(specs, symbols=symbols, no_unused_inputs=True)
    constant_checker = EG([])

    def _check(model: Any) -> bool:
        return bool(dynamic_checker(model) or constant_checker(model))

    return _check


def _value_to_numpy(val: object | None) -> np.ndarray[Any, Any] | None:
    if val is None:
        return None
    arr = const_value_to_numpy(val)
    if arr is not None:
        return cast(np.ndarray[Any, Any], arr)
    if isinstance(val, ir.Attr) and val.type == ir.AttributeType.TENSOR:
        try:
            tensor_arr = tensor_to_numpy(val.as_tensor())
        except Exception:
            return None
        if tensor_arr is not None:
            return cast(np.ndarray[Any, Any], tensor_arr)
    return None


def _static_shape_tuple(shape_tuple: Any) -> tuple[int, ...] | None:
    dims = []
    for dim in shape_tuple:
        if isinstance(dim, (int, np.integer)):
            dims.append(int(dim))
        else:
            return None
    return tuple(dims)


def _node_constant_array(
    ctx: Any,
    node: Any,
    target_value: Any,
    seen: Set[object],
) -> np.ndarray[Any, Any] | None:
    op_type = getattr(node, "op_type", "")
    inputs = _iro_node_inputs(node)
    if op_type == "Cast" and inputs:
        arr = _materialize_constant_array(ctx, inputs[0], seen)
        if arr is None:
            return None
        target_enum = getattr(getattr(target_value, "type", None), "dtype", None)
        dtype = ir_dtype_to_numpy(target_enum, default=None)
        if dtype is not None:
            return cast(np.ndarray[Any, Any], np.asarray(arr, dtype=dtype))
        return arr
    if op_type == "CastLike" and len(inputs) >= 2:
        arr = _materialize_constant_array(ctx, inputs[0], seen)
        like_arr = _materialize_constant_array(ctx, inputs[1], seen)
        if arr is None or like_arr is None:
            return None
        return cast(np.ndarray[Any, Any], np.asarray(arr, dtype=like_arr.dtype))
    if op_type == "Reshape" and len(inputs) >= 2:
        data_arr = _materialize_constant_array(ctx, inputs[0], seen)
        shape_arr = _materialize_constant_array(ctx, inputs[1], seen)
        if data_arr is None or shape_arr is None:
            return None
        try:
            target_shape = tuple(int(x) for x in np.asarray(shape_arr).reshape(-1))
        except Exception:
            return None
        try:
            return cast(np.ndarray[Any, Any], np.reshape(data_arr, target_shape))
        except Exception:
            return None
    return None


def _materialize_constant_array(
    ctx: Any,
    value: Any,
    seen: Optional[Set[object]] = None,
) -> np.ndarray[Any, Any] | None:
    arr = _value_to_numpy(value)
    if arr is not None:
        return arr
    name = getattr(value, "name", None)
    if name:
        inits = []
        for attr in ("initializers", "_initializers"):
            seq = getattr(ctx.builder, attr, None)
            if seq is None:
                continue
            try:
                inits.extend(list(seq))
            except Exception:
                try:
                    inits.extend(iter(seq))
                except Exception:
                    pass
        for init in inits:
            if getattr(init, "name", None) == name:
                arr = _value_to_numpy(init)
                if arr is not None:
                    return arr

    producer_fn = getattr(value, "producer", None)
    node = None
    if callable(producer_fn):
        try:
            node = producer_fn()
        except Exception:
            node = None
    if node is None:
        return None
    if seen is None:
        seen = set()
    if node in seen:
        return None
    seen.add(node)
    arr = _node_constant_array(ctx, node, value, seen)
    if arr is not None:
        return arr
    # Fallback: Constant node attributes
    if getattr(node, "op_type", "") == "Constant":
        const_attr = _iro_get_attr(node, "value")
        if const_attr is not None:
            return _value_to_numpy(const_attr)
    return None


def _maybe_inline_constant_broadcast(
    ctx: Any,
    out_var: Any,
    x_val: ir.Value,
    shape: tuple[Any, ...],
    bdims: tuple[int, ...],
    op_shape: tuple[Any, ...],
) -> bool:
    const_arr = _materialize_constant_array(ctx, x_val)
    if const_arr is None:
        return False

    static_shape = _static_shape_tuple(shape)
    if static_shape is None:
        return False

    reshape_tuple = None
    if len(op_shape) != len(shape):
        dims = [1] * len(shape)
        ok = True
        for src_axis, out_axis in enumerate(bdims):
            if src_axis >= len(op_shape):
                ok = False
                break
            dim_size = op_shape[src_axis]
            if not isinstance(dim_size, (int, np.integer)):
                ok = False
                break
            dims[out_axis] = int(dim_size)
        if not ok:
            return False
        reshape_tuple = tuple(dims)

    arr = np.asarray(const_arr)
    try:
        if reshape_tuple is not None and tuple(arr.shape) != reshape_tuple:
            arr = np.reshape(arr, reshape_tuple)
        broadcasted = np.broadcast_to(arr, static_shape)
    except Exception:
        return False

    target_dtype = None
    aval = getattr(out_var, "aval", None)
    if aval is not None:
        try:
            target_dtype = np.dtype(getattr(aval, "dtype", arr.dtype))
        except TypeError:
            target_dtype = None
    if target_dtype is not None and broadcasted.dtype != target_dtype:
        broadcasted = np.asarray(broadcasted, dtype=target_dtype)

    name = ctx.derived_name(x_val, "const", "expanded")
    ctx.bind_const_for_var(out_var, np.asarray(broadcasted), name=name)
    return True


def _maybe_unsqueeze_constant(
    ctx: NativeLoweringContext,
    out_var: Any,
    x_val: ir.Value,
    shape: tuple[Any, ...],
    bdims: tuple[int, ...],
    op_shape: tuple[Any, ...],
) -> bool:
    """Keep a stored constant shared when broadcasting only inserts unit axes."""
    tensor = x_val.const_value
    if ctx.opset < 13 or tensor is None or x_val.is_graph_input():
        return False
    # Keep integer indices and other types available to constant-folding users.
    if tensor.dtype not in (
        ir.DataType.FLOAT16,
        ir.DataType.FLOAT,
        ir.DataType.DOUBLE,
        ir.DataType.BFLOAT16,
    ):
        return False
    producer = x_val.producer()
    if producer is None:
        if x_val.graph is not ctx.builder.graph or not x_val.is_initializer():
            return False
    else:
        if (
            producer.graph is not ctx.builder.graph
            or producer.op_type != "Constant"
            or producer.domain != ""
            or producer.overload
            or producer.inputs
        ):
            return False
        value_attr = producer.attributes.get("value")
        if (
            value_attr is None
            or value_attr.is_ref()
            or value_attr.type != ir.AttributeType.TENSOR
            or value_attr.as_tensor() is not tensor
        ):
            return False

    source_shape = _static_shape_tuple(op_shape)
    target_shape = _static_shape_tuple(shape)
    if source_shape is None or target_shape is None:
        return False
    if any(dim < 0 for dim in source_shape + target_shape):
        return False
    if tuple(tensor.shape) != source_shape:
        return False
    if tensor.dtype != x_val.dtype:
        return False
    if len(bdims) != len(source_shape) or bdims != tuple(sorted(set(bdims))):
        return False
    if any(axis < 0 or axis >= len(target_shape) for axis in bdims):
        return False
    axes = tuple(axis for axis in range(len(target_shape)) if axis not in bdims)
    if any(target_shape[axis] != source_shape[i] for i, axis in enumerate(bdims)):
        return False
    if any(target_shape[axis] != 1 for axis in axes):
        return False
    if x_val.dtype != numpy_dtype_to_ir(out_var.aval.dtype):
        return False

    output = ctx.allocate_value_for_var(out_var, name_hint=ctx.fresh_name("bcast_out"))
    if axes:
        axes_val = ctx.builder.add_initializer_from_array(
            name=ctx.fresh_name("bcast_axes"), array=np.asarray(axes, dtype=np.int64)
        )
        result = ctx.builder.op("Unsqueeze", [x_val, axes_val], output=output)
    else:
        # A distinct output value keeps graph and Function output names intact.
        result = ctx.builder.op("Identity", [x_val], output=output)
    ctx.bind_value_for_var(out_var, result)
    return True


def _broadcast_shape(
    ctx: NativeLoweringContext, dims: tuple[Any, ...], *, reshape: bool
) -> ir.Value:
    """Materialize broadcast dimensions from their origins in the current graph."""
    name = "bcast_reshape_shape" if reshape else "bcast_target_shape"
    parts: list[ir.Value] = []
    for is_static, group in itertools.groupby(
        dims, lambda dim: isinstance(dim, (int, np.integer))
    ):
        if is_static:
            sizes = list(group)
            if len(sizes) == len(dims):
                return _const_i64(ctx, sizes, name)
            hint = "bcast_reshape_dim" if reshape else "bcast_dim_c"
            parts.append(_const_i64(ctx, sizes, hint))
            continue
        for dim in group:
            origin = ctx.get_symbolic_dim_origin(dim)
            if origin is None:
                # A size such as 2*B is computed from the symbols it is built from.
                parts.append(_lower_i64_vector(ctx, [dim], "bcast_dim_expr"))
                continue
            source = _shape_of(
                ctx,
                origin.value,
                "bcast_reshape_sym_shape" if reshape else "bcast_src_shape",
            )
            index = _const_i64(ctx, [origin.axis], "bcast_idx")
            parts.append(
                _builder_op(
                    ctx,
                    "Gather",
                    [source, index],
                    name_hint="bcast_reshape_sym_dim" if reshape else "bcast_dim_dyn",
                    dtype=ir.DataType.INT64,
                    shape=(1,),
                    attributes={"axis": 0},
                )
            )
    if not parts:
        return _const_i64(ctx, [], name)
    if len(parts) == 1:
        return parts[0]
    return _builder_op(
        ctx,
        "Concat",
        parts,
        name_hint=name,
        dtype=ir.DataType.INT64,
        shape=(len(dims),),
        attributes={"axis": 0},
    )


def _constant_singleton_views() -> tuple[Any, ...]:
    weight: np.ndarray[Any, Any] = np.asarray([1.0, 2.0], dtype=np.float32)
    return (
        weight,
        lax.broadcast_in_dim(weight, (1, 2), (1,)),
        lax.broadcast_in_dim(weight, (2, 1), (0,)),
    )


@register_native_primitive(
    jaxpr_primitive=jax.lax.broadcast_in_dim_p.name,
    jax_doc="https://jax.readthedocs.io/en/latest/jax-primitives.html",
    onnx=[
        {
            "component": "Reshape",
            "doc": "https://onnx.ai/onnx/operators/onnx__Reshape.html",
        },
        {
            "component": "Expand",
            "doc": "https://onnx.ai/onnx/operators/onnx__Expand.html",
        },
        {
            "component": "Unsqueeze",
            "doc": "https://onnx.ai/onnx/operators/onnx__Unsqueeze.html",
        },
        {  # Added Identity for completeness
            "component": "Identity",
            "doc": "https://onnx.ai/onnx/operators/onnx__Identity.html",
        },
    ],
    since="0.2.0",
    context="primitives.lax",
    component="broadcast_in_dim",
    testcases=[
        {
            "testcase": "broadcast_in_dim",
            "callable": lambda x: jax.lax.broadcast_in_dim(
                x, (3,), broadcast_dimensions=(0,)
            ),
            "input_shapes": [(3,)],
            "post_check_onnx_graph": EG(
                [],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "broadcast_in_dim_2d_to_3d",
            "callable": lambda x: jax.lax.broadcast_in_dim(
                x, (2, 3, 4), broadcast_dimensions=(1, 2)
            ),
            "input_shapes": [(3, 4)],
            "post_check_onnx_graph": EG(
                ["Reshape:1x3x4 -> Expand:2x3x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "broadcast_in_dim_singleton_axis",
            "callable": lambda x: jax.lax.broadcast_in_dim(
                x, (x.shape[0], 1, 4), broadcast_dimensions=(0, 2)
            ),
            "input_shapes": [("B", 4)],
            "post_check_onnx_graph": EG(
                ["Reshape:Bx1x4"],
                symbols={"B": None},
                must_absent=["Expand"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "broadcast_in_dim_scalar",
            "callable": lambda x: jax.lax.broadcast_in_dim(
                x, (2, 3, 4), broadcast_dimensions=()
            ),
            "input_shapes": [()],
            # switch to value-based numeric testing
            "input_values": [0.5],
            "post_check_onnx_graph": EG(
                ["Expand:2x3x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "broadcast_in_dim_constant_singleton_views",
            "callable": _constant_singleton_views,
            "input_shapes": [],
            "expected_output_shapes": [(2,), (1, 2), (2, 1)],
            "expected_output_dtypes": [np.float32, np.float32, np.float32],
            "post_check_onnx_graph": EG(
                [
                    ("Unsqueeze:1x2", {"counts": {"Unsqueeze": 2}}),
                    "Unsqueeze:2x1",
                ],
                must_absent=["Reshape", "Expand"],
            ),
        },
        {
            # ------------------------------------------------------------------
            # Re‑creates the "broadcast (1,1,D) → (B,1,D)" pattern that broke
            # when `shape` contained the symbolic batch dimension  B.
            # ------------------------------------------------------------------
            "testcase": "broadcast_in_dim_batch",
            "callable": lambda x: jnp.broadcast_to(  # ⤵ uses lax.broadcast_in_dim
                jnp.zeros((1, 1, x.shape[-1]), dtype=x.dtype),  #   token (1,1,D)
                (x.shape[0], 1, x.shape[-1]),  # → (B,1,D)
            ),
            "input_shapes": [
                ("B", 49, 256)
            ],  # Use a concrete batch for non-dynamic test
            "expected_output_shapes": [("B", 1, 256)],
            "post_check_onnx_graph": _dynamic_or_constant(
                ["Shape -> Gather -> Concat -> Expand:Bx1x256"],
                symbols={"B": None},
            ),
        },
        # ------------------------------------------------------------------
        # dynamic-batch test: symbolic B
        {
            "testcase": "broadcast_in_dim_dynamic_B",
            "callable": lambda x: lax.broadcast_in_dim(
                0.5, shape=(x.shape[0], 3, 4), broadcast_dimensions=()
            ),
            "input_shapes": [("B",)],  # symbolic batch dim
            "post_check_onnx_graph": _dynamic_or_constant(
                [
                    {
                        "inputs": {0: {"const": 0.5}},
                        "path": "Shape -> Gather -> Concat -> Expand:Bx3x4",
                    }
                ],
                symbols={"B": None},
            ),
        },
        {
            # A target size computed from a symbol has no origin of its own.
            "testcase": "broadcast_in_dim_derived_size",
            "callable": lambda x: lax.broadcast_in_dim(
                x[0], shape=(2 * x.shape[0], 4), broadcast_dimensions=(1,)
            ),
            "input_shapes": [("B", 4)],
            "post_check_onnx_graph": EG(
                ["Slice:1x4 -> Squeeze:4 -> Reshape:1x4 -> Expand:Bx4"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
    ],
)
class BroadcastInDimPlugin(PrimitiveLeafPlugin):
    """
    Use Unsqueeze for stored constants that only gain singleton axes at opset 13+.
    Other broadcasts use constant folding, a Reshape that adds singleton axes, an
    Expand, or a Reshape followed by an Expand.
    """

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        source_var = eqn.invars[0]
        if np.issubdtype(np.dtype(source_var.aval.dtype), np.complexfloating):
            source_out = eqn.outvars[0]
            component_dtype = _base_dtype_for_complex(
                numpy_dtype_to_ir(source_var.aval.dtype)
            )
            physical_in = fresh_var_like(source_var)
            physical_in.aval = source_var.aval.update(
                shape=tuple(source_var.aval.shape) + (2,),
                dtype=np.dtype(component_dtype.numpy()),
            )
            physical_out = fresh_var_like(source_out)
            physical_out.aval = source_out.aval.update(
                shape=tuple(source_out.aval.shape) + (2,),
                dtype=np.dtype(component_dtype.numpy()),
            )
            packed, _ = ensure_packed_real_pair(
                ctx, ctx.require_value_for_var(source_var), name_hint="bcast_complex"
            )
            ctx.bind_value_for_var(physical_in, packed)
            physical_params = dict(eqn.params)
            physical_params["shape"] = tuple(eqn.params["shape"]) + (2,)
            physical_params["broadcast_dimensions"] = tuple(
                eqn.params["broadcast_dimensions"]
            ) + (len(source_out.aval.shape),)
            physical_eqn = new_jaxpr_eqn(
                [physical_in],
                [physical_out],
                eqn.primitive,
                physical_params,
                eqn.effects,
                source_info=eqn.source_info,
                ctx=eqn.ctx,
            )
            self.lower(ctx, physical_eqn)
            ctx.bind_value_for_var(source_out, ctx.require_value_for_var(physical_out))
            return

        out_var = eqn.outvars[0]
        shape = tuple(eqn.params["shape"])
        bdims = tuple(eqn.params["broadcast_dimensions"])
        x_val = ctx.require_value_for_var(source_var)
        op_shape = tuple(source_var.aval.shape)

        if _maybe_unsqueeze_constant(ctx, out_var, x_val, shape, bdims, op_shape):
            return
        if _maybe_inline_constant_broadcast(
            ctx, out_var, x_val, shape, bdims, op_shape
        ):
            return

        if 0 in shape and all(isinstance(dim, int) for dim in shape):
            # ONNX Runtime 1.32 removes an Expand to size zero and then fails.
            ctx.bind_const_for_var(out_var, np.zeros(shape, out_var.aval.dtype))
            return

        output = ctx.allocate_value_for_var(
            out_var, name_hint=ctx.fresh_name("bcast_out")
        )
        extent = shape[0] if shape else None
        if output.dtype is not None:
            x_val = cast_value_to_dtype(
                ctx, x_val, output.dtype, name_hint="bcast_in_cast"
            )
        only_adds_axes = False
        if op_shape and len(shape) != len(op_shape):
            # Reshape can only insert singleton axes. Expand supplies their sizes.
            dims = [1] * len(shape)
            for axis, dim in zip(bdims, op_shape, strict=True):
                dims[axis] = dim
            reshape = _broadcast_shape(ctx, tuple(dims), reshape=True)
            # An Expand to the same sizes would only separate a dequantized
            # operand from the operator that could run on its codes.
            only_adds_axes = tuple(dims) == shape
            reshaped = _builder_op(
                ctx,
                "Reshape",
                [x_val, reshape],
                name_hint="bcast_reshape_out",
                dtype=x_val.dtype,
                shape=dims,
                # Without allowzero, a size of 0 would copy the size of the input.
                attributes={"allowzero": 1} if 0 in op_shape else None,
                output=output if only_adds_axes else None,
            )
            # Keep stack metadata for a singleton view without changing its size.
            propagate_axis0_override(x_val, reshaped)
            x_val = reshaped

        result = x_val
        if not only_adds_axes:
            # A leading batch axis may have been inserted outside another vmap or
            # scan. Neither the operand's leading size nor a loop extent identifies it.
            target = _broadcast_shape(ctx, shape, reshape=False)
            result = ctx.builder.op("Expand", [x_val, target], output=output)
        if isinstance(extent, (int, np.integer)) and extent > 1:
            set_axis0_override(result, extent)
        ctx.bind_value_for_var(out_var, result)
