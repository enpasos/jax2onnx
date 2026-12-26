# jax2onnx/plugins/jax/numpy/einsum.py

from __future__ import annotations

import string
from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Final

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir
from jax import lax
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    ShapedArray,
    batching,
)
from numpy.typing import ArrayLike
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.numpy._common import (
    get_orig_impl,
    make_jnp_primitive,
    promote_for_matmul,
)
from jax2onnx.plugins.jax.lax._index_utils import _const_i64
from jax2onnx.plugins.jax.lax.dot_general import lower_batched_matmul
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_EINSUM_PRIM: Final = make_jnp_primitive("jax.numpy.einsum")
_JNP_EINSUM_ORIG: Final = jnp.einsum
# ONNX Runtime implements MatMul for these floating-point types only.
_MATMUL_DTYPES: Final = frozenset({ir.DataType.FLOAT, ir.DataType.DOUBLE})


def _einsum_shape(
    avals: Sequence[AbstractValue], equation: str
) -> tuple[tuple[Any, ...], np.dtype[Any]]:
    equation = _normalize_equation(equation)
    specs = [jax.ShapeDtypeStruct(a.shape, a.dtype) for a in avals]
    orig = getattr(_EINSUM_PRIM, "__orig_impl__einsum", jnp.einsum)
    result = jax.eval_shape(lambda *args: orig(equation, *args), *specs)
    return result.shape, result.dtype


def _normalize_equation(equation: object) -> str:
    if not isinstance(equation, str):
        return str(equation)
    return "".join(equation.split())


def _explicit_equation(equation: str) -> str:
    """Add the result to an equation without ``->``, as NumPy and JAX define it.

    The result has the axes of the ellipsis and then, in alphabetical order, the
    labels that occur once.
    """
    equation = _normalize_equation(equation)
    if "->" in equation:
        return equation
    labels = equation.replace("...", "").replace(",", "")
    result = "".join(sorted(c for c in set(labels) if labels.count(c) == 1))
    return f"{equation}->{'...' if '...' in equation else ''}{result}"


def _static_int_dim(dim: object) -> int | None:
    if isinstance(dim, (int, np.integer)):
        return int(dim)
    return None


def _axis_labels_for_spec(spec: str, ellipsis_rank: int) -> list[str]:
    if "..." not in spec:
        return list(spec)
    prefix, suffix = spec.split("...", 1)
    return (
        list(prefix)
        + [f"__ellipsis_{idx}" for idx in range(ellipsis_rank)]
        + list(suffix)
    )


def _matmul_axes(
    lhs: list[str], rhs: list[str], out: list[str]
) -> tuple[tuple[int, ...], tuple[int, ...], int, int, list[int]] | None:
    """Read a two-operand equation as a batched matrix product.

    Returns the batch axes and the contracted axis of each operand, then the
    permutation from the ``dot_general`` result order (batch, free lhs, free
    rhs) to the requested one. Returns None for any other kind of equation.
    """
    if any(len(set(labels)) != len(labels) for labels in (lhs, rhs, out)):
        return None
    batch = [label for label in lhs if label in rhs and label in out]
    contracted = [label for label in lhs if label in rhs and label not in out]
    lhs_free = [label for label in lhs if label not in rhs]
    rhs_free = [label for label in rhs if label not in lhs]
    result = batch + lhs_free + rhs_free
    if len(contracted) != 1 or set(result) != set(out):
        return None
    return (
        tuple(lhs.index(label) for label in batch),
        tuple(rhs.index(label) for label in batch),
        lhs.index(contracted[0]),
        rhs.index(contracted[0]),
        [result.index(label) for label in out],
    )


def _broadcast_target_dim(dims: Sequence[object]) -> int | None:
    static_dims = [_static_int_dim(dim) for dim in dims]
    if any(dim is None for dim in static_dims):
        return None
    non_one = {dim for dim in static_dims if dim is not None and dim != 1}
    if len(non_one) > 1:
        return None
    if non_one:
        return non_one.pop()
    return 1


def _expand_broadcasted_einsum_inputs(
    ctx: LoweringContextProtocol,
    inputs: Sequence[ir.Value],
    specs: Sequence[str],
    shapes: Sequence[tuple[Any, ...]],
    *,
    ellipsis_rank: int,
) -> tuple[list[ir.Value], list[tuple[Any, ...]]]:
    labels_by_input = [
        _axis_labels_for_spec(spec, ellipsis_rank if "..." in spec else 0)
        for spec in specs
    ]
    label_dims: dict[str, list[object]] = {}
    for labels, shape in zip(labels_by_input, shapes):
        if len(labels) != len(shape):
            continue
        for label, dim in zip(labels, shape):
            label_dims.setdefault(label, []).append(dim)

    target_by_label = {
        label: target
        for label, dims in label_dims.items()
        if len(dims) > 1 and (target := _broadcast_target_dim(dims)) is not None
    }

    adjusted_inputs: list[ir.Value] = []
    adjusted_shapes: list[tuple[Any, ...]] = []
    for val, labels, shape in zip(inputs, labels_by_input, shapes):
        if len(labels) != len(shape):
            adjusted_inputs.append(val)
            adjusted_shapes.append(shape)
            continue

        target_shape: list[int] = []
        needs_expand = False
        for label, dim in zip(labels, shape):
            target = target_by_label.get(label)
            current = _static_int_dim(dim)
            if target is not None:
                target_shape.append(target)
                if current == 1 and target != 1:
                    needs_expand = True
            elif current is not None:
                target_shape.append(current)
            else:
                break
        else:
            if needs_expand:
                shape_const = _const_i64(
                    ctx,
                    np.asarray(target_shape, dtype=np.int64),
                    ctx.fresh_name("einsum_broadcast_shape"),
                )
                _stamp_type_and_shape(shape_const, (len(target_shape),))
                _ensure_value_metadata(ctx, shape_const)
                expanded = ctx.builder.Expand(
                    val,
                    shape_const,
                    _outputs=[ctx.fresh_name("einsum_broadcast")],
                )
                val_dtype = getattr(getattr(val, "type", None), "dtype", None)
                if val_dtype is not None:
                    expanded.type = ir.TensorType(val_dtype)
                expanded_shape = tuple(target_shape)
                _stamp_type_and_shape(expanded, expanded_shape)
                _ensure_value_metadata(ctx, expanded)
                adjusted_inputs.append(expanded)
                adjusted_shapes.append(expanded_shape)
                continue

        adjusted_inputs.append(val)
        adjusted_shapes.append(shape)

    return adjusted_inputs, adjusted_shapes


@register_native_primitive(
    jaxpr_primitive=_EINSUM_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.einsum.html",
    onnx=[
        {
            "component": "Einsum",
            "doc": "https://onnx.ai/onnx/operators/onnx__Einsum.html",
        },
        {
            "component": "MatMul",
            "doc": "https://onnx.ai/onnx/operators/onnx__MatMul.html",
        },
    ],
    since="0.1.0",
    context="primitives.jnp",
    component="einsum",
    testcases=[
        {
            "testcase": "einsum_vector_dot",
            "callable": lambda x, y: jnp.einsum("i,i->", x, y),
            "input_shapes": [(5,), (5,)],
            "post_check_onnx_graph": EG(
                ["Einsum"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_matrix_vector",
            "callable": lambda x, y: jnp.einsum("ij,j->i", x, y),
            "input_shapes": [(3, 5), (5,)],
            "post_check_onnx_graph": EG(
                ["Einsum:3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_matrix_matrix",
            "callable": lambda x, y: jnp.einsum("ij,jk->ik", x, y),
            "input_shapes": [("B", 5), (5, 2)],
            "post_check_onnx_graph": EG(
                ["MatMul:Bx2"],
                symbols={"B": None},
                must_absent=["Einsum"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_transpose",
            "callable": lambda x: jnp.einsum("ij->ji", x),
            "input_shapes": [(3, 5)],
            "post_check_onnx_graph": EG(
                ["Einsum:5x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_batch_transpose",
            "callable": lambda x: jnp.einsum("...ij->...ji", x),
            "input_shapes": [("B", 3, 5)],
            "post_check_onnx_graph": EG(
                ["Einsum:Bx5x3"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_diag",
            "callable": lambda x: jnp.einsum("ii->i", x),
            "input_shapes": [(5, 5)],
            "post_check_onnx_graph": EG(
                ["Einsum:5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_sum_reduce",
            "callable": lambda x: jnp.einsum("ij->", x),
            "input_shapes": [(3, 5)],
            "post_check_onnx_graph": EG(
                ["Einsum"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_multi_operand",
            "callable": lambda a, b, c: jnp.einsum("ij,jk,kl->il", a, b, c),
            "input_shapes": [(2, 3), (3, 4), (4, 5)],
            "post_check_onnx_graph": EG(
                ["Einsum:2x5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_attention_logits_orig",
            "callable": lambda q, k: jnp.einsum("BTNH,BSNH->BNTS", q, k),
            "input_shapes": [("B", 4, 8, 32), ("B", 4, 8, 32)],
            "post_check_onnx_graph": EG(
                ["Transpose:Bx8x4x32 -> MatMul:Bx8x4x4"],
                symbols={"B": None},
                must_absent=["Einsum"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_attention_output_orig",
            "callable": lambda attn, v: jnp.einsum("BNTS,BSNH->BTNH", attn, v),
            "input_shapes": [("B", 8, 4, 4), ("B", 4, 8, 32)],
            "post_check_onnx_graph": EG(
                ["MatMul:Bx8x4x32 -> Transpose:Bx4x8x32"],
                symbols={"B": None},
                must_absent=["Einsum"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_attention_output_grouped",
            "callable": lambda attn, v: jnp.einsum("bhgqk,bhkd->bhgqd", attn, v),
            "input_shapes": [("B", 2, 3, 4, 5), ("B", 2, 5, 8)],
            "post_check_onnx_graph": EG(
                ["Unsqueeze:Bx2x1x5x8 -> MatMul:Bx2x3x4x8"],
                symbols={"B": None},
                must_absent=["Einsum"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_dense_on_last_axis",
            "callable": lambda x, kernel: jnp.einsum("...i,oi->...o", x, kernel),
            "input_shapes": [("B", 3, 5), (4, 5)],
            "post_check_onnx_graph": EG(
                ["Transpose:5x4 -> MatMul:Bx3x4"],
                symbols={"B": None},
                must_absent=["Einsum"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_vmap_relative_position_logits",
            "callable": lambda q, rel: jax.vmap(
                lambda blocks: jnp.einsum("hncd,phd->hncp", blocks, rel)
            )(q),
            "input_shapes": [("B", 2, 3, 6, 4), (5, 2, 4)],
            "post_check_onnx_graph": EG(
                ["Transpose:2xBx3x6x4 -> MatMul:2xBx3x6x5 -> Transpose:Bx2x3x6x5"],
                symbols={"B": None},
                must_absent=["Einsum", "Expand"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_vmap_unbatched_queries",
            "callable": lambda q, k: jax.vmap(
                lambda rows: jnp.einsum("hmd,hnd->hmn", q, rows)
            )(k),
            "input_shapes": [(2, 3, 4), ("B", 2, 5, 4)],
            "post_check_onnx_graph": EG(
                ["Transpose:2xBx5x4 -> MatMul:2xBx5x3 -> Transpose:Bx2x3x5"],
                symbols={"B": None},
                must_absent=["Einsum", "Expand"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_vmap_unbatched_queries_two_mapped_axes",
            "callable": lambda q, k: jax.vmap(
                jax.vmap(lambda rows: jnp.einsum("hqd,hkd->hqk", q, rows))
            )(k),
            "input_shapes": [(2, 3, 4), ("B", 6, 2, 5, 4)],
            "post_check_onnx_graph": EG(
                ["Transpose:2xBx6x5x4 -> MatMul:2xBx6x5x3 -> Transpose:Bx6x2x3x5"],
                symbols={"B": None},
                must_absent=["Einsum", "Expand"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_accumulates_int8_in_int32",
            "callable": lambda q, k: jnp.einsum(
                "ij,jk->ik", q, k, preferred_element_type=np.int32
            ),
            "input_values": [
                np.array([[-128, 127], [1, -1]], dtype=np.int8),
                np.array([[127, -128], [-1, 1]], dtype=np.int8),
            ],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(["MatMulInteger:2x2"], no_unused_inputs=True),
        },
        {
            "testcase": "einsum_float16_operands_in_float32",
            "callable": lambda q, k: jnp.einsum(
                "bij,bjk->bik", q, k, preferred_element_type=np.float32
            ),
            "input_values": [
                np.linspace(-2.0, 2.0, 24, dtype=np.float16).reshape(2, 3, 4),
                np.linspace(-1.0, 3.0, 40, dtype=np.float16).reshape(2, 4, 5),
            ],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(["MatMul:2x3x5"], no_unused_inputs=True),
        },
        {
            "testcase": "einsum_requested_type_of_its_operands_stays_einsum",
            "callable": lambda a, b, c: jnp.einsum(
                "ij,jk,kl->il", a, b, c, preferred_element_type=np.float32
            ),
            "input_values": [
                np.linspace(-1.0, 1.0, 6, dtype=np.float32).reshape(2, 3),
                np.linspace(-2.0, 2.0, 12, dtype=np.float32).reshape(3, 4),
                np.linspace(0.5, 3.0, 20, dtype=np.float32).reshape(4, 5),
            ],
            "expected_output_dtypes": [np.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(["Einsum:2x5"], no_unused_inputs=True),
        },
        {
            "testcase": "einsum_vmap_accumulates_int8_in_int32",
            "callable": lambda q, k: jax.vmap(
                lambda rows: jnp.einsum(
                    "ij,jk->ik", rows, k, preferred_element_type=np.int32
                )
            )(q),
            "input_values": [
                np.array([[[-128, 127], [1, -1]]] * 3, dtype=np.int8),
                np.array([[127, -128], [-1, 1]], dtype=np.int8),
            ],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Reshape:6x2 -> MatMulInteger:6x2 -> Reshape:3x2x2"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_vmap_unbatched_keys",
            "callable": lambda q, k: jax.vmap(
                lambda rows: jnp.einsum("hmd,hnd->hmn", rows, k)
            )(q),
            "input_shapes": [("B", 2, 3, 4), (2, 5, 4)],
            "post_check_onnx_graph": EG(
                ["Transpose:2xBx3x4 -> MatMul:2xBx3x5 -> Transpose:Bx2x3x5"],
                symbols={"B": None},
                must_absent=["Einsum", "Expand"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_attention_logits_batched",
            "callable": lambda q, k: jnp.einsum("...BTNH,BSNH->...BNTS", q, k),
            "input_shapes": [("B", 1, 4, 8, 32), ("B", 4, 8, 32)],
            "post_check_onnx_graph": EG(
                ["Einsum:BxBx8x4x4"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_attention_output_batched",
            "callable": lambda attn, v: jnp.einsum("...BNTS,BSNH->...BTNH", attn, v),
            "input_shapes": [("B", 1, 8, 4, 4), ("B", 4, 8, 32)],
            "post_check_onnx_graph": EG(
                ["Einsum:BxBx4x8x32"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_ellipsis_rank_mismatch",
            "callable": lambda q, k: jnp.einsum("...BTNH,...BSNH->...BNTS", q, k),
            "input_shapes": [(2, 1, 4, 8, 32), (2, 5, 8, 32)],
            "expected_output_shapes": [(2, 2, 8, 4, 5)],
            "post_check_onnx_graph": EG(
                ["Einsum:2x2x8x4x5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_ellipsis_rank_mismatch_after_label",
            "callable": lambda x, y: jnp.einsum("a...ij,a...jk->a...ik", x, y),
            "input_shapes": [(2, 3, 4, 5), (2, 5, 6)],
            "expected_output_shapes": [(2, 3, 4, 6)],
            "post_check_onnx_graph": EG(
                ["Einsum:2x3x4x6"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_attention_logits_batched_rank_mismatch",
            "callable": lambda q, k: jnp.einsum("...BTNH,BSNH->...BNTS", q, k),
            "input_shapes": [(2, 1, 4, 8, 16), (2, 5, 8, 16)],
            "expected_output_shapes": [(2, 2, 8, 4, 5)],
            "post_check_onnx_graph": EG(
                ["Einsum:2x2x8x4x5"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "einsum_grad_issue_batch_diff_rules",
            "callable": lambda x: jax.grad(lambda y: jnp.einsum("ij,ij->", y, y))(x),
            "input_shapes": [(2, 3)],
            "run_only_f32_variant": True,
        },
    ],
)
class JnpEinsumPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _EINSUM_PRIM
    _FUNC_NAME: ClassVar[str] = "einsum"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        *avals: AbstractValue,
        equation: str,
        precision: Any | None = None,
        preferred_element_type: Any | None = None,
        _dot_general: Any | None = None,
    ) -> ShapedArray:
        del _dot_general
        equation = _normalize_equation(equation)
        shape, dtype = _einsum_shape(avals, equation)
        return ShapedArray(shape, dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        if any(0 in var.aval.shape for var in eqn.invars):
            # The Einsum kernel can end the process for an empty operand.
            lower_decomposition(ctx, eqn, _einsum_impl, **eqn.params)
            return
        params = getattr(eqn, "params", {})
        equation = _normalize_equation(params["equation"])

        input_vals = []
        for var in eqn.invars:
            val = ctx.get_value_for_var(var, name_hint=ctx.fresh_name("einsum_in"))
            input_vals.append(val)
        out_var = eqn.outvars[0]
        out_spec = ctx.get_value_for_var(
            out_var, name_hint=ctx.fresh_name("einsum_out")
        )

        lhs, rhs = equation.split("->")
        in_specs = lhs.split(",")

        var_shapes = [tuple(getattr(var.aval, "shape", ())) for var in eqn.invars]

        ellipsis_ranks: list[int] = []
        for spec, shape in zip(in_specs, var_shapes):
            core_spec = spec.replace("...", "")
            core_rank = len(core_spec)
            ellipsis_rank = len(shape) - core_rank
            if ellipsis_rank < 0:
                raise ValueError(
                    f"Einsum spec '{spec}' expects rank >= {core_rank} but got shape {shape}"
                )
            ellipsis_ranks.append(ellipsis_rank if "..." in spec else 0)

        max_ellipsis_rank = max(ellipsis_ranks) if ellipsis_ranks else 0

        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name("einsum_out")
        producer = getattr(out_spec, "producer", None)
        if callable(producer) and producer() is not None:
            desired_name = ctx.fresh_name("einsum_out")

        if self._lower_as_matmul(
            ctx,
            eqn,
            input_vals,
            in_specs,
            rhs,
            var_shapes,
            max_ellipsis_rank,
            desired_name,
        ):
            return

        adjusted_specs: list[str] = []
        for spec, er in zip(in_specs, ellipsis_ranks):
            if "..." not in spec and er < max_ellipsis_rank:
                adjusted_specs.append("..." + spec)
            else:
                adjusted_specs.append(spec)

        adjusted_inputs: list[ir.Value] = []
        adjusted_shapes: list[tuple[Any, ...]] = []
        for spec, val, shape, er in zip(
            in_specs, input_vals, var_shapes, ellipsis_ranks
        ):
            if er < max_ellipsis_rank:
                pad = max_ellipsis_rank - er
                if pad > 0:
                    # The missing axes belong where the ellipsis stands, which
                    # follows the batch label under jax.vmap.
                    start = spec.index("...") if "..." in spec else 0
                    axes: np.ndarray[Any, np.dtype[np.int64]] = np.arange(
                        start, start + pad, dtype=np.int64
                    )
                    axes_const = _const_i64(
                        ctx, axes, ctx.fresh_name("einsum_pad_axes")
                    )
                    _stamp_type_and_shape(axes_const, tuple(axes.shape))
                    _ensure_value_metadata(ctx, axes_const)
                    padded_shape = (*shape[:start], *([1] * pad), *shape[start:])
                    padded_val = ctx.builder.Unsqueeze(
                        val,
                        axes_const,
                        _outputs=[ctx.fresh_name("einsum_pad")],
                    )
                    val_dtype = getattr(getattr(val, "type", None), "dtype", None)
                    if val_dtype is not None:
                        padded_val.type = ir.TensorType(val_dtype)
                    _stamp_type_and_shape(padded_val, padded_shape)
                    _ensure_value_metadata(ctx, padded_val)
                    adjusted_inputs.append(padded_val)
                    adjusted_shapes.append(padded_shape)
                    continue
            adjusted_inputs.append(val)
            adjusted_shapes.append(shape)

        adjusted_equation = ",".join(adjusted_specs) + "->" + rhs
        adjusted_inputs, adjusted_shapes = _expand_broadcasted_einsum_inputs(
            ctx,
            adjusted_inputs,
            adjusted_specs,
            adjusted_shapes,
            ellipsis_rank=max_ellipsis_rank,
        )

        result = ctx.builder.Einsum(
            *adjusted_inputs,
            equation=adjusted_equation,
            _outputs=[desired_name],
        )
        spec_type = getattr(out_spec, "type", None)
        if spec_type is not None:
            result.type = spec_type
        else:
            inferred_dtype = next(
                (
                    getattr(getattr(v, "type", None), "dtype", None)
                    for v in adjusted_inputs
                    if getattr(getattr(v, "type", None), "dtype", None) is not None
                ),
                None,
            )
            if inferred_dtype is not None:
                result.type = ir.TensorType(inferred_dtype)
        out_shape = tuple(getattr(out_var.aval, "shape", ()))
        _stamp_type_and_shape(result, out_shape)
        _ensure_value_metadata(ctx, result)
        ctx.bind_value_for_var(out_var, result)

    @staticmethod
    def _lower_as_matmul(
        ctx: LoweringContextProtocol,
        eqn: JaxprEqn,
        input_vals: list[ir.Value],
        in_specs: list[str],
        out_spec: str,
        var_shapes: list[tuple[Any, ...]],
        ellipsis_rank: int,
        output_name: str,
    ) -> bool:
        """Lower a batched matrix product to ``MatMul``, which engines can quantize."""
        out_var = eqn.outvars[0]
        out_shape = tuple(out_var.aval.shape)
        dtype = ctx.get_value_for_var(out_var).dtype
        if (
            len(input_vals) != 2
            or dtype not in _MATMUL_DTYPES
            or any(value.dtype != dtype for value in input_vals)
        ):
            return False
        lhs_val, rhs_val = input_vals
        lhs_shape, rhs_shape = var_shapes
        lhs_labels, rhs_labels = (
            _axis_labels_for_spec(spec, ellipsis_rank) for spec in in_specs
        )
        # Operands whose ellipses differ in rank broadcast; Einsum handles them.
        if len(lhs_labels) != len(lhs_shape) or len(rhs_labels) != len(rhs_shape):
            return False
        # The MatMul lowering takes extra free axes on its left operand only. With
        # one free axis on the left and several on the right, the same product
        # read with its operands exchanged has that form.
        if (
            sum(label not in rhs_labels for label in lhs_labels) == 1
            and sum(label not in lhs_labels for label in rhs_labels) > 1
        ):
            lhs_val, rhs_val = rhs_val, lhs_val
            lhs_shape, rhs_shape = rhs_shape, lhs_shape
            lhs_labels, rhs_labels = rhs_labels, lhs_labels
        axes = _matmul_axes(
            lhs_labels, rhs_labels, _axis_labels_for_spec(out_spec, ellipsis_rank)
        )
        if axes is None:
            return False
        lhs_batch, rhs_batch, lhs_contract_axis, rhs_contract_axis, out_perm = axes
        # A size-1 axis that broadcasts against its label keeps Einsum as well.
        if any(
            lhs_shape[lhs_axis] != rhs_shape[rhs_axis]
            for lhs_axis, rhs_axis in zip(
                (*lhs_batch, lhs_contract_axis), (*rhs_batch, rhs_contract_axis)
            )
        ):
            return False
        is_ordered = out_perm == list(range(len(out_perm)))
        product = lower_batched_matmul(
            ctx,
            lhs_val,
            rhs_val,
            lhs_shape,
            rhs_shape,
            tuple(out_shape[out_perm.index(axis)] for axis in range(len(out_perm))),
            lhs_batch=lhs_batch,
            rhs_batch=rhs_batch,
            lhs_contract_axis=lhs_contract_axis,
            rhs_contract_axis=rhs_contract_axis,
            dtype=dtype,
            output_name=output_name if is_ordered else ctx.fresh_name("einsum_matmul"),
        )
        if product is None:
            return False
        if not is_ordered:
            product = ctx.builder.Transpose(
                product, _outputs=[output_name], perm=out_perm
            )
            product.type = ir.TensorType(dtype)
            _stamp_type_and_shape(product, out_shape)
            _ensure_value_metadata(ctx, product)
        ctx.bind_value_for_var(out_var, product)
        return True

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        storage_slot = f"__orig_impl__{cls._FUNC_NAME}"

        allowed_kwargs = {
            "precision",
            "optimize",
            "preferred_element_type",
            "_dot_general",
            "out_sharding",
        }
        # ``optimize`` only chooses the order of the contractions, and sharding has no
        # meaning in a model.
        bindable_kwargs = {"precision"}

        def _make_value(
            orig: Callable[..., jax.Array] | None,
        ) -> Callable[..., jax.Array]:
            if orig is None:
                raise RuntimeError("Original jnp.einsum not found")
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(
                equation: Any,
                *operands: ArrayLike,
                **kwargs: Any,
            ) -> jax.Array:
                unknown = set(kwargs) - allowed_kwargs
                if unknown:
                    raise NotImplementedError(
                        f"Unsupported kwargs for jnp.einsum: {tuple(sorted(unknown))}"
                    )

                if not isinstance(equation, str):
                    return orig(equation, *operands, **kwargs)
                if kwargs.get("_dot_general", lax.dot_general) is not lax.dot_general:
                    raise NotImplementedError("The caller replaces dot_general")
                given = {
                    key: kwargs[key]
                    for key in bindable_kwargs
                    if kwargs.get(key) is not None
                }
                requested = kwargs.get("preferred_element_type")
                if requested is not None and jnp.result_type(
                    requested
                ) != jnp.result_type(*operands):
                    # The Einsum lowering computes in the type of its operands.
                    # JAX's decomposition reaches dot_general, which
                    # accumulates in the requested type.
                    return orig(equation, *operands, **kwargs)
                arrays = promote_for_matmul(*operands)
                if jnp.issubdtype(arrays[0].dtype, jnp.unsignedinteger):
                    # ONNX Runtime has no unsigned kernel for Einsum, but for MatMul.
                    raise NotImplementedError("Unsigned Einsum")
                return cls._PRIM.bind(
                    *arrays, equation=_explicit_equation(equation), **given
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


@JnpEinsumPlugin._PRIM.def_impl
def _einsum_impl(
    *operands: ArrayLike,
    equation: str,
    precision: Any | None = None,
    preferred_element_type: Any | None = None,
    _dot_general: Any | None = None,
) -> jax.Array:
    try:
        orig = get_orig_impl(JnpEinsumPlugin._PRIM, JnpEinsumPlugin._FUNC_NAME)
    except RuntimeError:
        orig = _JNP_EINSUM_ORIG
    kwargs = {}
    if precision is not None:
        kwargs["precision"] = precision
    if preferred_element_type is not None:
        kwargs["preferred_element_type"] = preferred_element_type
    if _dot_general is not None:
        kwargs["_dot_general"] = _dot_general
    return orig(equation, *operands, **kwargs)


def _einsum_jvp_impl(
    *operands: ArrayLike,
    equation: str,
    precision: Any | None = None,
    preferred_element_type: Any | None = None,
    _dot_general: Any | None = None,
) -> jax.Array:
    return _einsum_impl(
        *operands,
        equation=equation,
        precision=precision,
        preferred_element_type=preferred_element_type,
        _dot_general=_dot_general,
    )


JnpEinsumPlugin._PRIM.def_abstract_eval(JnpEinsumPlugin.abstract_eval)


def _batched_equation(equation: str, batch_dims: Sequence[int | None]) -> str | None:
    """Give the batched operands and the result of ``equation`` a leading label.

    Returns None for an equation without an explicit result, or without a
    letter to spare.
    """
    equation = _normalize_equation(equation)
    if "->" not in equation:
        return None
    operands, result = equation.split("->")
    specs = operands.split(",")
    label = next((c for c in string.ascii_letters if c not in equation), None)
    if label is None or len(specs) != len(batch_dims):
        return None
    batched = [
        spec if batch_dim is None else label + spec
        for spec, batch_dim in zip(specs, batch_dims)
    ]
    return ",".join(batched) + "->" + label + result


def _einsum_batch_rule(
    batched_args: tuple[jax.Array, ...],
    batch_dims: tuple[int | None, ...],
    *,
    equation: str,
    precision: Any | None = None,
    preferred_element_type: Any | None = None,
) -> tuple[jax.Array, int | None]:
    kwargs: dict[str, Any] = {}
    if precision is not None:
        kwargs["precision"] = precision
    if preferred_element_type is not None:
        kwargs["preferred_element_type"] = preferred_element_type

    try:
        orig = get_orig_impl(JnpEinsumPlugin._PRIM, JnpEinsumPlugin._FUNC_NAME)
    except RuntimeError:
        orig = _JNP_EINSUM_ORIG

    processed_args = []
    batch_size = None
    for arg, bdim in zip(batched_args, batch_dims):
        if bdim is None:
            processed_args.append(arg)
            continue
        if bdim != 0:
            arg = jnp.moveaxis(arg, bdim, 0)
        if batch_size is None:
            batch_size = arg.shape[0]
        processed_args.append(arg)

    if batch_size is None:
        # No batched operands; fall back to primitive bind.
        result = JnpEinsumPlugin._PRIM.bind(
            *batched_args,
            equation=equation,
            precision=precision,
            preferred_element_type=preferred_element_type,
        )
        return result, None

    # An operand without the batch axis keeps its shape: the equation states
    # which operands have it, and the lowering can still find a matrix product.
    batched_equation = _batched_equation(equation, batch_dims)
    if batched_equation is not None:
        result = JnpEinsumPlugin._PRIM.bind(
            *processed_args, equation=batched_equation, **kwargs
        )
        return result, 0

    broadcasted_args = []
    for arg, bdim in zip(processed_args, batch_dims):
        if bdim is None:
            expanded = jnp.expand_dims(arg, 0)
            broadcasted = jnp.broadcast_to(expanded, (batch_size,) + arg.shape)
            broadcasted_args.append(broadcasted)
        else:
            broadcasted_args.append(arg)

    def _einsum_no_batch(*xs: jax.Array) -> jax.Array:
        return orig(equation, *xs, **kwargs)

    result = jax.vmap(_einsum_no_batch)(*broadcasted_args)
    return result, 0


batching.primitive_batchers[JnpEinsumPlugin._PRIM] = _einsum_batch_rule
