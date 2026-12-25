# jax2onnx/plugins/jax/lax/reshape.py

from __future__ import annotations
from typing import Any, Dict, Final, Iterable, List, Optional, Union, cast
from functools import reduce
import operator
import os

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

import onnx_ir as ir
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)
from jax2onnx.plugins._ir_shapes import (
    _stamp_type_and_shape,
    is_shape_all_unknown,
    _dim_label_from_value_or_aval,
    _ensure_value_metadata,
)
from jax2onnx.plugins.jax.lax._index_utils import (
    _const_i64,
    _shape_of,
)
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.utils.shape_poly import (
    dim_expr_constant_value,
    is_dim_expr,
    symbolic_dim_eq,
)


# --- helper for tests: forbid constant-only Concat as Reshape shape input ---
def _no_const_concat_shape(model: Any) -> bool:
    """
    Return True iff every Reshape node's second input is either
    a direct initializer or, if produced by Concat, that Concat is NOT
    composed purely of initializers (i.e., not a foldable const Concat).
    """
    g = model.graph
    init_names = {t.name for t in g.initializer}
    # fast map: tensor -> producer node
    produced_by = {}
    for n in g.node:
        for o in n.output:
            if o:
                produced_by[o] = n
    for n in g.node:
        if n.op_type != "Reshape":
            continue
        shape_in = n.input[1] if len(n.input) > 1 else ""
        if shape_in in init_names:
            continue
        prod = produced_by.get(shape_in)
        if (
            prod
            and prod.op_type == "Concat"
            and all(inp in init_names for inp in prod.input)
        ):
            return False  # foldable const Concat still present -> fail
    return True


# --- pattern helpers in the same style as nnx.linear ---
# A single Reshape is expected (the tiny graphs in these tests contain only one),
# and we do not want any dynamic shape ops for the all-static case.
EXPECT_SINGLE_RESHAPE_AND_NO_SHAPE_PLUMBING: Final = EG(
    [
        (
            "Reshape",
            {
                "counts": {
                    "Reshape": 1,
                    "Concat": 0,
                    "Gather": 0,
                    "Shape": 0,
                }
            },
        )
    ]
)
EXPECT_NO_DYNAMIC_SHAPE_NODES: Final = EG([], must_absent=["Concat", "Gather", "Shape"])


def _prod_dims(dims: Iterable[Any]) -> Any:
    prod: Any = 1
    for d in dims:
        if isinstance(d, (int, np.integer)):
            prod = prod * int(d)
        else:
            prod = prod * d
    return prod


def _reshape_flatten_leading(x: Any) -> Any:
    try:
        flat = reduce(operator.mul, x.shape[1:], 1)
        return lax.reshape(x, new_sizes=(x.shape[0], flat))
    except TypeError:
        return jax.numpy.reshape(x, (x.shape[0], -1))


def _reshape_flatten_trailing(x: Any) -> Any:
    try:
        lead = reduce(operator.mul, x.shape[:-1], 1)
        return lax.reshape(x, new_sizes=(lead, x.shape[-1]))
    except TypeError:
        return jax.numpy.reshape(x, (-1, x.shape[-1]))


@register_native_primitive(
    jaxpr_primitive=lax.reshape_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.reshape.html",
    onnx=[
        {
            "component": "Reshape",
            "doc": "https://onnx.ai/onnx/operators/onnx__Reshape.html",
        }
    ],
    since="0.2.0",
    context="primitives.lax",
    component="reshape",
    testcases=[
        {
            # CNN-like path: after a Transpose we reshape with (y.shape[0], -1)
            # for a fully-static leading axis. The shape vector must be a single
            # constant initializer; a constant-only Concat feeding Reshape is a bug.
            "testcase": "reshape_after_transpose_folds_const_shape",
            "callable": (
                lambda x: _reshape_flatten_leading(
                    jax.lax.transpose(x, permutation=(0, 3, 1, 2))
                )
            ),
            "input_shapes": [(3, 28, 28, 1)],
            "use_onnx_ir": True,
            "post_check_onnx_graph": lambda m, check=EG(
                ["Transpose:3x1x28x28 -> Reshape:3x784"],
                no_unused_inputs=True,
            ): _no_const_concat_shape(m)
            and check(m),
        },
        {
            # Catch regression: when the input’s leading axis is static, the shape fed to
            # Reshape must be folded to a single constant initializer (no Concat/Gather/Shape).
            "testcase": "reshape_flatten_trailing_folds_const_shape",
            "callable": _reshape_flatten_leading,
            "input_shapes": [(3, 4, 5)],
            "use_onnx_ir": True,
            "post_check_onnx_graph": lambda m, check=EG(
                ["Reshape:3x20"],
                no_unused_inputs=True,
            ): (
                EXPECT_SINGLE_RESHAPE_AND_NO_SHAPE_PLUMBING(m)
                and EXPECT_NO_DYNAMIC_SHAPE_NODES(m)
                # and the shape input to Reshape is a constant initializer:
                and any(
                    init.name
                    == next(n for n in m.graph.node if n.op_type == "Reshape").input[1]
                    for init in m.graph.initializer
                )
            )
            and check(m),
        },
        {
            "testcase": "reshape",
            "callable": lambda x: jax.lax.reshape(x, (9,)),
            "input_shapes": [(3, 3)],
            "use_onnx_ir": True,
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "Reshape:9",
                        "inputs": {1: {"const": 9.0}},
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reshape_valid_squeeze_middle_dim_from_problematic_source",
            "callable": lambda x: lax.reshape(
                x, new_sizes=(x.shape[0], x.shape[2]), dimensions=(0, 1, 2)
            ),
            "input_shapes": [(201, 1, 201)],
            "use_onnx_ir": True,
            "post_check_onnx_graph": EG(
                ["Reshape:201x201"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reshape_dimensions_permute_before_merge",
            "callable": lambda x: lax.reshape(x, (6, 5), dimensions=(1, 0, 2)),
            "input_shapes": [(2, 3, 5)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "Transpose:3x2x5 -> Reshape:6x5",
                        "attrs": {"Transpose": {"perm": [1, 0, 2]}},
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reshape_dimensions_fortran_ravel",
            "callable": lambda x: jnp.ravel(x, order="F"),
            "input_shapes": [(2, 3, 5)],
            "post_check_onnx_graph": EG(
                ["Transpose:5x3x2 -> Reshape:30"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reshape_dimensions_symbolic_batch",
            "callable": lambda x: lax.reshape(
                x, (x.shape[1] * 3, 5), dimensions=(1, 0, 2)
            ),
            "input_shapes": [(3, "B", 5)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "Transpose:Bx3x5 -> Reshape:Cx5",
                        "attrs": {"Transpose": {"perm": [1, 0, 2]}},
                    }
                ],
                symbols={"B": None, "C": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reshape_valid_flatten_trailing",
            "callable": _reshape_flatten_leading,
            "input_shapes": [(201, 1, 5)],
            "use_onnx_ir": True,
            "post_check_onnx_graph": EG(
                ["Reshape:201x5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reshape_with_target_shape_from_symbolic_dim_computation",
            "callable": _reshape_flatten_leading,
            "input_shapes": [("N", "M", "K")],
            "use_onnx_ir": True,
            "post_check_onnx_graph": EG(
                ["Reshape"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reshape_with_inferred_dimension_from_input_dynamic",
            "callable": _reshape_flatten_leading,
            "input_shapes": [("B", 10, 10)],
            "use_onnx_ir": True,
            "post_check_onnx_graph": EG(
                ["Reshape"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reshape_with_inferred_dimension_from_input",
            "callable": _reshape_flatten_leading,
            "input_shapes": [(3, 10, 10)],
            "use_onnx_ir": True,
            "post_check_onnx_graph": EG(
                ["Reshape"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reshape_merge_symbolic_with_static_and_check_name",
            "callable": _reshape_flatten_trailing,
            "input_shapes": [("B", 4, 16)],
            "run_only_f32_variant": True,
            "use_onnx_ir": True,
            "post_check_onnx_graph": lambda m, check=EG(
                ["Reshape:Bx16"],
                symbols={"B": None},
                no_unused_inputs=True,
            ): (
                m.graph.output[0].type.tensor_type.shape.dim[0].dim_param != "B"
                and m.graph.output[0].type.tensor_type.shape.dim[1].dim_value == 16
            )
            and check(m),
        },
    ],
)
class ReshapePlugin(PrimitiveLeafPlugin):
    """
    plugins IR converter for jax.lax.reshape → ONNX Reshape.
    Builds the shape tensor minimally (all-const when possible), and stamps the
    output with correct symbolic labels (reusing input symbols; fresh labels for
    derived dims like B*4).
    """

    # ---------------- lowering (IR) ----------------
    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        x_var = eqn.invars[0]
        y_var = eqn.outvars[0]
        new_sizes = tuple(eqn.params["new_sizes"])
        debug = bool(int(os.getenv("JAX2ONNX_DEBUG_RESHAPE", "0")))
        if debug:
            print("[reshape] new_sizes:", new_sizes)
        # Note: eqn.invars[1:] may carry runtime integer dims supplied as inputs
        runtime_dim_vars = list(eqn.invars[1:])

        # Inputs
        x_val = ctx.get_value_for_var(x_var, name_hint=ctx.fresh_name("x"))
        x_shape = tuple(getattr(getattr(x_var, "aval", None), "shape", ()))

        # Preserve original input meta if binder left it unknown
        if is_shape_all_unknown(getattr(x_val, "shape", None)):
            if any(d is not None for d in x_shape):
                _stamp_type_and_shape(x_val, x_shape)

        # ``dimensions`` names the order in which the input axes are read. JAX
        # uses it for Fortran-order reshapes and in its batching rules, for
        # example to merge a mapped kernel axis into the feature axis of a
        # convolution. ONNX Reshape always reads in the stored order.
        dimensions = eqn.params.get("dimensions")
        if dimensions is not None:
            permutation = tuple(int(axis) for axis in dimensions)
            if permutation != tuple(range(len(x_shape))):
                permuted = ctx.builder.op(
                    "Transpose",
                    [x_val],
                    {"perm": ir.AttrInt64s("perm", permutation)},
                )
                permuted.type = x_val.type
                x_shape = tuple(x_shape[axis] for axis in permutation)
                _stamp_type_and_shape(permuted, x_shape)
                _ensure_value_metadata(ctx, permuted)
                x_val = permuted

        # Helpers to make INT64 constants
        def const_i64_vec(vals: np.ndarray) -> ir.Value:
            arr: np.ndarray[Any, Any] = vals.astype(np.int64, copy=False)
            value = _const_i64(ctx, arr, ctx.fresh_name("shape_const"))
            # Ensure downstream ops see accurate metadata even when the builder
            # returns a bare initializer handle.
            vec_shape = arr.shape if arr.ndim > 0 else ()
            _stamp_type_and_shape(value, vec_shape)
            _ensure_value_metadata(ctx, value)
            return value

        def unsqueeze_to_len1(src: ir.Value) -> ir.Value:
            if ctx.opset >= 13:
                axes = const_i64_vec(np.array([0], dtype=np.int64))
                unsqueezed = ctx.builder.op("Unsqueeze", [src, axes])
            else:
                unsqueezed = ctx.builder.op(
                    "Unsqueeze", [src], {"axes": ir.AttrInt64s("axes", [0])}
                )
            _stamp_type_and_shape(unsqueezed, (1,))
            _ensure_value_metadata(ctx, unsqueezed)
            return unsqueezed

        # Build pieces of the shape tensor.
        # We keep two views:
        #  - shape_parts: IR Values (may be const or dynamic pieces)
        #  - const_accum: plain Python ints if (and only if) we can prove every piece is constant
        shape_parts: List[ir.Value] = []
        all_const = True
        const_accum: list[int] = []

        # Create 'Shape' result lazily when needed
        shape_of_x: ir.Value | None = None

        # Iterator over runtime scalar dim inputs (if any)
        runtime_iter = iter(runtime_dim_vars)

        # ---- small helpers for DimExpr handling --------------------------------
        def _dimexpr_const_value(dim: object) -> Optional[int]:
            """If a symbolic dim prints like an integer (e.g. '3' or '-1'), return that int."""
            const_val = dim_expr_constant_value(dim)
            if const_val is None:
                return None
            return int(const_val)

        def _same_symbol(dim_expr: object, axis_dim: object) -> bool:
            """Robust 'same symbol' test between a DimExpr and an input axis dim."""
            if isinstance(axis_dim, (int, np.integer)):
                cv = _dimexpr_const_value(dim_expr)
                return cv is not None and int(axis_dim) == cv
            return bool(symbolic_dim_eq(dim_expr, axis_dim))

        # Track whether we already inserted an inferred dim (-1)
        inserted_neg1 = any(
            isinstance(d, (int, np.integer)) and int(d) == -1 for d in new_sizes
        )
        for dim in new_sizes:
            if debug:
                print("  dim:", dim, "type:", type(dim))
            if isinstance(dim, (int, np.integer)):
                # include -1 as a literal: let ONNX infer that dim
                part = const_i64_vec(np.array([int(dim)], dtype=np.int64))
                shape_parts.append(part)
                const_accum.append(int(dim))
            elif is_dim_expr(dim):
                # Try first to fold to constant if the referenced axis is static.
                axis_idx = next(
                    (i for i, d in enumerate(x_shape) if _same_symbol(dim, d)), None
                )
                if debug:
                    print("    matched axis:", axis_idx)
                if axis_idx is not None:
                    axis_dim_val = x_shape[axis_idx]
                    # Fold if the matched axis is a Python int ...
                    if isinstance(axis_dim_val, (int, np.integer)):
                        v = int(axis_dim_val)
                        shape_parts.append(const_i64_vec(np.array([v], dtype=np.int64)))
                        const_accum.append(v)
                        continue
                    # ... or a constant DimExpr like '3'
                    if is_dim_expr(axis_dim_val):
                        cv_axis = _dimexpr_const_value(axis_dim_val)
                        if cv_axis is not None:
                            shape_parts.append(
                                const_i64_vec(np.array([cv_axis], dtype=np.int64))
                            )
                            const_accum.append(int(cv_axis))
                            continue

                # If the DimExpr itself is constant (e.g., '3'), also fold to const.
                cv = _dimexpr_const_value(dim)
                if cv is not None:
                    part = const_i64_vec(np.array([int(cv)], dtype=np.int64))
                    shape_parts.append(part)
                    const_accum.append(int(cv))
                    continue

                # Truly symbolic: we may either copy an input axis dynamically
                # or, if this is a derived symbol (e.g. 4*B), lower it to runtime
                # shape arithmetic via the dim-expr lowerer.
                # We only mark 'all_const=False' when we really introduce dynamic nodes.
                if axis_idx is None:
                    # Derived symbolic (e.g., 4*B). Lower it to a runtime INT64 vector.
                    # This avoids producing multiple -1 dims, which is invalid in ONNX.
                    all_const = False
                    try:
                        dim_expr_lowerer = getattr(ctx, "dim_expr_lowerer", None)
                        if not callable(dim_expr_lowerer):
                            raise AttributeError(
                                "reshape lowering requires ctx.dim_expr_lowerer"
                            )
                        dim_val = cast(ir.Value, dim_expr_lowerer([dim]))
                    except Exception:
                        # Fallback to a single inferred dim only if we haven't used -1 yet.
                        if not inserted_neg1:
                            shape_parts.append(
                                const_i64_vec(np.array([-1], dtype=np.int64))
                            )
                            inserted_neg1 = True
                            const_accum.append(-1)
                            continue
                        raise
                    dim_shape = getattr(dim_val, "shape", None)
                    if dim_shape is not None:
                        try:
                            dims = (
                                dim_shape.dims
                                if hasattr(dim_shape, "dims")
                                else tuple(dim_shape)
                            )
                        except TypeError:
                            dims = None
                        if dims is not None and len(dims) == 0:
                            dim_val = unsqueeze_to_len1(dim_val)
                    shape_parts.append(dim_val)
                    continue
                # Copy that input axis dynamically
                all_const = False
                if shape_of_x is None:
                    shape_of_x = _shape_of(ctx, x_val, "reshape_shape_of_x")
                    if len(x_shape):
                        _stamp_type_and_shape(shape_of_x, (len(x_shape),))
                    _ensure_value_metadata(ctx, shape_of_x)
                axis = const_i64_vec(np.array([axis_idx], dtype=np.int64))
                gathered = ctx.builder.op("Gather", [shape_of_x, axis], {"axis": 0})
                gathered.type = ir.TensorType(ir.DataType.INT64)
                _stamp_type_and_shape(gathered, (1,))
                _ensure_value_metadata(ctx, gathered)
                shape_parts.append(gathered)
                if debug:
                    print("    dynamic gather from input axis", axis_idx)
            elif hasattr(dim, "dtype") and jnp.issubdtype(
                getattr(dim, "dtype", None), np.integer
            ):
                # runtime scalar integer
                dyn_var = next(runtime_iter)
                dyn_val = ctx.get_value_for_var(
                    dyn_var, name_hint=ctx.fresh_name("dyn")
                )
                shape_parts.append(unsqueeze_to_len1(dyn_val))
                all_const = False
            else:
                raise TypeError(f"Unsupported reshape size element: {type(dim)}")
        # If we proved every element is constant, emit a *single* initializer tensor.
        # (Do NOT rely on new_sizes here; it may contain DimExpr objects.)
        if all_const:
            shape_tensor = const_i64_vec(np.array(const_accum, dtype=np.int64))
        else:
            if len(shape_parts) == 0:
                shape_tensor = const_i64_vec(np.array([], dtype=np.int64))
            elif len(shape_parts) == 1:
                shape_tensor = shape_parts[0]
            else:
                shape_tensor = ctx.builder.Concat(
                    *shape_parts,
                    axis=0,
                    _outputs=[ctx.fresh_name("reshape_shape_tensor")],
                )
                shape_tensor.type = ir.TensorType(ir.DataType.INT64)
                _stamp_type_and_shape(shape_tensor, (len(shape_parts),))
                _ensure_value_metadata(ctx, shape_tensor)

        # --------- emit the single Reshape node ----------
        if ctx.opset < 14 and any(
            dim_expr_constant_value(dim) == 0
            and (i >= len(x_shape) or dim_expr_constant_value(x_shape[i]) != 0)
            for i, dim in enumerate(new_sizes)
        ):
            raise NotImplementedError(
                "Reshape with literal zero dimensions at different input axes "
                "requires opset >= 14."
            )
        # JAX sizes are literal dimensions. Before opset 14, zero instead means
        # copy the corresponding input axis. A fallback -1 must keep that mode:
        # ONNX forbids combining literal zeros with an inferred dimension.
        attributes = {"allowzero": int(not inserted_neg1)} if ctx.opset >= 14 else {}
        out_spec = ctx.allocate_value_for_var(
            y_var, name_hint=ctx.fresh_name("reshape_out")
        )
        reshape_val = ctx.builder.op(
            "Reshape", [x_val, shape_tensor], attributes, output=out_spec
        )
        output_dtype = getattr(getattr(out_spec, "type", None), "dtype", None)
        if output_dtype is None:
            output_dtype = getattr(getattr(x_val, "type", None), "dtype", None)
        if output_dtype is not None:
            reshape_val.type = ir.TensorType(output_dtype)
        ctx.bind_value_for_var(y_var, reshape_val)

        # ---- Stamp symbolic output dims (reuse input labels; fresh for derived) ----
        y_aval_shape = tuple(getattr(getattr(y_var, "aval", None), "shape", ()))

        # precompute labels for input symbolic dims (DimExpr → label string)
        sym_label_map: Dict[object, str] = {}
        for i, d in enumerate(x_shape):
            if not isinstance(d, (int, np.integer)):
                label = _dim_label_from_value_or_aval(x_val, x_shape, i)
                sym_label_map[d] = (
                    label if isinstance(label, str) else ctx.fresh_name("dynamic")
                )

        final_dims: List[Union[int, str]] = []
        for d in y_aval_shape:
            if isinstance(d, (int, np.integer)):
                final_dims.append(int(d))
            elif d in sym_label_map:
                final_dims.append(sym_label_map[d])
            else:
                # derived symbolic (e.g., B*4): give it a fresh name
                final_dims.append(ctx.fresh_name("dynamic"))

        _stamp_type_and_shape(reshape_val, tuple(final_dims))
        _ensure_value_metadata(ctx, reshape_val)
