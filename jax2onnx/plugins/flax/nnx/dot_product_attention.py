# jax2onnx/plugins/flax/nnx/dot_product_attention.py

from __future__ import annotations

from typing import Any, Callable, ClassVar, Final, Tuple, Union, cast

import numpy as np
from flax import nnx
from flax.nnx.nn import dtypes as nnx_dtypes
import jax.numpy as jnp
import onnx_ir as ir

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx._compat.jax import AbstractValue, JaxprEqn, Primitive, ShapedArray
from jax2onnx.plugins._ir_shapes import (
    _ensure_value_metadata,
    _stamp_type_and_shape,
)
from jax2onnx.plugins._attention_utils import expand_grouped_kv_heads
from jax2onnx.plugins._dropout import shared_mask_dropout
from jax2onnx.plugins._runtime_flags import is_runtime_flag, runtime_flags
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._utils import cast_param_like, cast_value_to_dtype
from jax2onnx.plugins.jax.lax._index_utils import _builder_op
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    _DynamicParamWrapper,
    register_native_primitive,
)


DimLike = Union[int, str]


def _coerce_dim(dim: object, name: str) -> Tuple[DimLike, bool]:
    if isinstance(dim, (int, np.integer)):
        return int(dim), True
    # JAX symbolic dims may still encode a constant value; prefer the concrete int when available.
    is_constant = getattr(dim, "_is_constant", None)
    to_constant = getattr(dim, "_to_constant", None)
    if callable(is_constant) and callable(to_constant):
        try:
            if bool(is_constant()):
                const = to_constant()
                if isinstance(const, (int, np.integer)):
                    return int(const), True
        except Exception:
            pass
    return str(dim), False


def _dtype_enum_from_value(val: ir.Value) -> ir.DataType:
    dtype = getattr(getattr(val, "type", None), "dtype", None)
    if dtype is None:
        raise TypeError("Missing dtype on value; ensure inputs are typed.")
    return cast(ir.DataType, dtype)


def _builder_opset(builder: object) -> int:
    opset = getattr(builder, "opset", None)
    if opset is None:
        opset = getattr(builder, "opset_version", None)
    if opset is None:
        opset_imports = getattr(builder, "opset_imports", None)
        if isinstance(opset_imports, dict):
            opset = opset_imports.get("", None)
    if opset is None:
        return 0
    return int(opset)


def _bind_attended(
    ctx: LoweringContextProtocol, out_var: Any, heads_first: ir.Value
) -> None:
    """Move the heads behind the sequence and return to the type of the inputs."""
    batch, heads, length, width = heads_first.shape or (None,) * 4
    attended = _builder_op(
        ctx,
        "Transpose",
        [heads_first],
        name_hint="dpa_out",
        dtype=_dtype_enum_from_value(heads_first),
        shape=(batch, length, heads, width),
        attributes={"perm": (0, 2, 1, 3)},
    )
    result = cast_value_to_dtype(
        ctx, attended, numpy_dtype_to_ir(out_var.aval.dtype), name_hint="dpa_narrow"
    )
    ctx.bind_value_for_var(out_var, result)


DPA_PRIM: Final[Primitive] = Primitive("nnx.dot_product_attention")
DPA_PRIM.multiple_results = False


EXPECT_DPA_BASE: Final = EG(
    [
        (
            "Transpose -> MatMul -> Mul -> Softmax -> MatMul -> Transpose",
            {
                "counts": {
                    "Transpose": 4,
                    "MatMul": 2,
                    "Mul": 1,
                    "Softmax": 1,
                }
            },
        )
    ]
)


EXPECT_DPA_WITH_MASK: Final = EG([("Where", {"counts": {"Where": 1}})])
EXPECT_DPA_WITH_BIAS: Final = EG([("Add", {"counts": {"Add": 1}})])
EXPECT_DPA_GQA_FALLBACK: Final = EG(
    [
        (
            "Tile -> Transpose -> MatMul",
            {
                "counts": {
                    "Tile": 2,
                    "MatMul": 2,
                    "Mul": 1,
                    "Softmax": 1,
                    "Transpose": 4,
                }
            },
        ),
        "Mul -> Softmax -> MatMul",
    ]
)
EXPECT_DPA_GQA_NATIVE: Final = EG(
    [
        (
            "Attention",
            {
                "counts": {
                    "Attention": 1,
                },
                "must_absent": ["MatMul", "Softmax", "Tile"],
            },
        )
    ]
)


@register_native_primitive(
    jaxpr_primitive=DPA_PRIM.name,
    jax_doc="https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/attention.html#flax.nnx.dot_product_attention",
    onnx=[
        {
            "component": "Transpose",
            "doc": "https://onnx.ai/onnx/operators/onnx__Transpose.html",
        },
        {
            "component": "MatMul",
            "doc": "https://onnx.ai/onnx/operators/onnx__MatMul.html",
        },
        {"component": "Mul", "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html"},
        {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
        {
            "component": "Softmax",
            "doc": "https://onnx.ai/onnx/operators/onnx__Softmax.html",
        },
        {
            "component": "Attention",
            "doc": "https://onnx.ai/onnx/operators/onnx__Attention.html",
        },
    ],
    since="0.1.0",
    context="primitives.nnx",
    component="dot_product_attention",
    testcases=[
        {
            "testcase": "dpa_basic",
            "callable": lambda q, k, v: nnx.dot_product_attention(q, k, v),
            "input_shapes": [(2, 8, 4, 16), (2, 8, 4, 16), (2, 8, 4, 16)],
            "opset_version": 21,
            "rtol_f64": 1e-6,
            "atol_f64": 1e-6,
            "post_check_onnx_graph": EXPECT_DPA_BASE,
        },
        {
            "testcase": "dpa_with_tensor_mask",
            "callable": lambda q, k, v, mask: nnx.dot_product_attention(
                q, k, v, mask=mask
            ),
            "input_shapes": [(2, 8, 4, 16), (2, 8, 4, 16), (2, 8, 4, 16), (2, 4, 8, 8)],
            "input_dtypes": [np.float32, np.float32, np.float32, np.bool_],
            "opset_version": 21,
            "run_only_f32_variant": True,
            "post_check_onnx_graph": lambda m: EXPECT_DPA_BASE(m)
            and EXPECT_DPA_WITH_MASK(m),
        },
        {
            "testcase": "dpa_with_bias",
            "callable": lambda q, k, v, bias: nnx.dot_product_attention(
                q, k, v, bias=bias
            ),
            "input_shapes": [(2, 8, 4, 16), (2, 8, 4, 16), (2, 8, 4, 16), (2, 4, 8, 8)],
            "opset_version": 21,
            "run_only_f32_variant": True,
            "post_check_onnx_graph": lambda m: EXPECT_DPA_BASE(m)
            and EXPECT_DPA_WITH_BIAS(m),
        },
        {
            "testcase": "dpa_with_causal_mask",
            "callable": lambda q, k, v, mask: nnx.dot_product_attention(
                q, k, v, mask=mask
            ),
            "input_values": [
                np.random.randn(1, 8, 4, 16).astype(np.float32),
                np.random.randn(1, 8, 4, 16).astype(np.float32),
                np.random.randn(1, 8, 4, 16).astype(np.float32),
                np.tril(np.ones((1, 4, 8, 8), dtype=bool)),
            ],
            "opset_version": 21,
            "rtol_f64": 1e-6,
            "atol_f64": 1e-6,
            "post_check_onnx_graph": lambda m: EXPECT_DPA_BASE(m)
            and EXPECT_DPA_WITH_MASK(m),
        },
        {
            "testcase": "dpa_with_mask_and_bias",
            "callable": lambda q, k, v, mask, bias: nnx.dot_product_attention(
                q, k, v, mask=mask, bias=bias
            ),
            "input_values": [
                *(
                    lambda rng: (
                        rng.randn(2, 8, 4, 16).astype(np.float64),
                        rng.randn(2, 8, 4, 16).astype(np.float64),
                        rng.randn(2, 8, 4, 16).astype(np.float64),
                        np.where(
                            np.eye(8, dtype=bool)[None, None],
                            False,
                            True,
                        )
                        .repeat(2, axis=0)
                        .repeat(4, axis=1),
                        np.zeros((2, 4, 8, 8), dtype=np.float64),
                    )
                )(np.random.RandomState(0))
            ],
            "expected_output_shapes": [(2, 8, 4, 16)],
            "expected_output_dtypes": [np.float64],
            "opset_version": 21,
            "rtol_f64": 1e-6,
            "atol_f64": 1e-6,
            "run_only_f64_variant": True,
            "post_check_onnx_graph": lambda m: EXPECT_DPA_BASE(m)
            and EXPECT_DPA_WITH_MASK(m)
            and EXPECT_DPA_WITH_BIAS(m),
        },
        {
            "testcase": "dpa_gqa_basic",
            "callable": lambda q, k, v: nnx.dot_product_attention(q, k, v),
            "input_shapes": [(2, 8, 4, 16), (2, 8, 2, 16), (2, 8, 2, 16)],
            "opset_version": 21,
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_DPA_GQA_FALLBACK,
        },
        {
            "testcase": "dpa_gqa_basic_opset23",
            "callable": lambda q, k, v: nnx.dot_product_attention(q, k, v),
            "input_shapes": [(2, 8, 4, 16), (2, 8, 2, 16), (2, 8, 2, 16)],
            "opset_version": 23,
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_DPA_GQA_NATIVE,
        },
    ],
)
class DotProductAttentionPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar[Primitive] = DPA_PRIM
    _ORIG_CALL: ClassVar[Callable[..., Any] | None] = None
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        q: AbstractValue,
        k: AbstractValue,
        v: AbstractValue,
        *_: Any,
        **__: Any,
    ) -> ShapedArray:
        del k
        return ShapedArray((*q.shape[:-1], v.shape[-1]), q.dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        params_raw = dict(getattr(eqn, "params", {}) or {})
        params = {
            key: (val.value if isinstance(val, _DynamicParamWrapper) else val)
            for key, val in params_raw.items()
        }
        has_mask = bool(params.get("has_mask", False))
        has_bias = bool(params.get("has_bias", False))

        invars = list(eqn.invars)
        q_var, k_var, v_var = invars[:3]
        idx = 3
        mask_var = invars[idx] if has_mask else None
        idx += 1 if has_mask else 0
        bias_var = invars[idx] if has_bias else None

        q_val = ctx.get_value_for_var(q_var, name_hint=ctx.fresh_name("dpa_q"))
        k_val = ctx.get_value_for_var(k_var, name_hint=ctx.fresh_name("dpa_k"))
        v_val = ctx.get_value_for_var(v_var, name_hint=ctx.fresh_name("dpa_v"))
        out_var = eqn.outvars[0]

        builder = ctx.builder

        q_shape = tuple(getattr(getattr(q_var, "aval", None), "shape", ()))
        k_shape = tuple(getattr(getattr(k_var, "aval", None), "shape", ()))
        v_shape = tuple(getattr(getattr(v_var, "aval", None), "shape", ()))
        # Flax computes the logits and their softmax in at least float32, because
        # the products of queries and keys can exceed the range of float16.
        np_dtype = np.dtype(jnp.promote_types(q_var.aval.dtype, np.float32))
        q_val, k_val, v_val = (
            cast_value_to_dtype(
                ctx, value, numpy_dtype_to_ir(np_dtype), name_hint=f"dpa_{name}_wide"
            )
            for name, value in (("q", q_val), ("k", k_val), ("v", v_val))
        )

        batch_dim, q_len, q_num_heads, head_dim = q_shape
        k_len = k_shape[1]
        k_num_heads = k_shape[2]
        v_num_heads = v_shape[2] if len(v_shape) >= 4 else k_num_heads
        v_head_dim = v_shape[3] if len(v_shape) >= 4 else head_dim

        batch_dim_v, _ = _coerce_dim(batch_dim, "batch")
        q_len_v, _ = _coerce_dim(q_len, "query length")
        q_num_heads_v, q_num_heads_static = _coerce_dim(q_num_heads, "q_num_heads")
        k_num_heads_v, k_num_heads_static = _coerce_dim(k_num_heads, "kv_num_heads")
        v_num_heads_v, v_num_heads_static = _coerce_dim(v_num_heads, "value_num_heads")
        head_dim_v, head_static = _coerce_dim(head_dim, "head")
        if not head_static:
            raise NotImplementedError(
                "nnx.dot_product_attention requires static head dimension"
            )
        if not (q_num_heads_static and k_num_heads_static and v_num_heads_static):
            raise NotImplementedError(
                "nnx.dot_product_attention requires static query/key/value head counts"
            )
        k_len_v, _ = _coerce_dim(k_len, "key length")
        v_head_dim_v, _ = _coerce_dim(v_head_dim, "value head")

        head_dim_i = cast(int, head_dim_v)
        q_num_heads_i = cast(int, q_num_heads_v)
        k_num_heads_i = cast(int, k_num_heads_v)
        v_num_heads_i = cast(int, v_num_heads_v)
        if k_num_heads_i != v_num_heads_i:
            raise NotImplementedError(
                "nnx.dot_product_attention requires matching key/value head counts"
            )
        if q_num_heads_i % k_num_heads_i != 0:
            raise NotImplementedError(
                "nnx.dot_product_attention requires q_num_heads to be divisible by kv_num_heads"
            )
        batch_dim_i: DimLike = batch_dim_v
        q_len_i: DimLike = q_len_v
        k_len_i: DimLike = k_len_v
        v_head_dim_i: DimLike = v_head_dim_v

        dropout_rate = float(params.get("dropout_rate", 0.0) or 0.0)
        det_input = (
            ctx.ensure_external_flag("deterministic", None)
            if dropout_rate and "deterministic" in runtime_flags()
            else None
        )

        use_native_attention = (
            _builder_opset(builder) >= 23
            and hasattr(builder, "Attention")
            and det_input is None
        )

        if use_native_attention:
            q_attn = builder.Transpose(
                q_val,
                _outputs=[ctx.fresh_name("dpa_q4")],
                perm=[0, 2, 1, 3],
            )
            q_attn.type = ir.TensorType(_dtype_enum_from_value(q_val))
            _stamp_type_and_shape(
                q_attn, (batch_dim_i, q_num_heads_i, q_len_i, head_dim_i)
            )
            _ensure_value_metadata(ctx, q_attn)

            k_attn = builder.Transpose(
                k_val,
                _outputs=[ctx.fresh_name("dpa_k4")],
                perm=[0, 2, 1, 3],
            )
            k_attn.type = ir.TensorType(_dtype_enum_from_value(k_val))
            _stamp_type_and_shape(
                k_attn, (batch_dim_i, k_num_heads_i, k_len_i, head_dim_i)
            )
            _ensure_value_metadata(ctx, k_attn)

            v_attn = builder.Transpose(
                v_val,
                _outputs=[ctx.fresh_name("dpa_v4")],
                perm=[0, 2, 1, 3],
            )
            v_attn.type = ir.TensorType(_dtype_enum_from_value(v_val))
            _stamp_type_and_shape(
                v_attn, (batch_dim_i, v_num_heads_i, k_len_i, v_head_dim_i)
            )
            _ensure_value_metadata(ctx, v_attn)

            attn_mask: ir.Value | None = None
            mask_dims_tuple: tuple[DimLike, ...] = ()

            if has_mask and mask_var is not None:
                mask_val = ctx.get_value_for_var(
                    mask_var, name_hint=ctx.fresh_name("dpa_mask")
                )
                mask_shape = tuple(
                    getattr(getattr(mask_var, "aval", None), "shape", ())
                )
                native_mask_dims = []
                for idx, dim in enumerate(mask_shape):
                    dim_val, _ = _coerce_dim(dim, f"mask_dim_{idx}")
                    native_mask_dims.append(dim_val)
                mask_dims_tuple = tuple(native_mask_dims)
                mask_dtype = np.dtype(
                    getattr(getattr(mask_var, "aval", None), "dtype", np.bool_)
                )
                if mask_dtype != np.bool_:
                    mask_val = builder.Cast(
                        mask_val,
                        _outputs=[ctx.fresh_name("dpa_mask_bool")],
                        to=int(ir.DataType.BOOL.value),
                    )
                mask_val.type = ir.TensorType(ir.DataType.BOOL)
                _stamp_type_and_shape(mask_val, mask_dims_tuple)
                _ensure_value_metadata(ctx, mask_val)
                attn_mask = mask_val

            bias_val: ir.Value | None = None
            bias_dims: tuple[DimLike, ...] = ()
            if has_bias and bias_var is not None:
                native_bias_raw: ir.Value = ctx.get_value_for_var(
                    bias_var, name_hint=ctx.fresh_name("dpa_bias")
                )
                bias_val = cast_param_like(
                    ctx, native_bias_raw, q_attn, name_hint="dpa_bias_cast"
                )
                bias_shape = tuple(
                    getattr(getattr(bias_var, "aval", None), "shape", ())
                )
                bias_dims = tuple(
                    _coerce_dim(dim, f"bias_dim_{idx}")[0]
                    for idx, dim in enumerate(bias_shape)
                )
                _stamp_type_and_shape(bias_val, bias_dims)
                _ensure_value_metadata(ctx, bias_val)

            if attn_mask is not None and bias_val is not None:
                zeros = ctx.builder.add_initializer_from_scalar(
                    name=ctx.fresh_name("dpa_mask_zero"),
                    value=np.asarray(0.0, dtype=np_dtype),
                )
                neg_inf = ctx.builder.add_initializer_from_scalar(
                    name=ctx.fresh_name("dpa_mask_fill"),
                    value=np.asarray(np.finfo(np_dtype).min, dtype=np_dtype),
                )
                additive_mask = builder.Where(
                    attn_mask,
                    zeros,
                    neg_inf,
                    _outputs=[ctx.fresh_name("dpa_mask_additive")],
                )
                additive_mask.type = ir.TensorType(_dtype_enum_from_value(q_attn))
                _stamp_type_and_shape(additive_mask, mask_dims_tuple)
                _ensure_value_metadata(ctx, additive_mask)

                combined_mask = builder.Add(
                    additive_mask,
                    bias_val,
                    _outputs=[ctx.fresh_name("dpa_mask_with_bias")],
                )
                combined_mask.type = ir.TensorType(_dtype_enum_from_value(q_attn))
                combined_dims = (
                    mask_dims_tuple
                    if len(mask_dims_tuple) >= len(bias_dims)
                    else bias_dims
                )
                _stamp_type_and_shape(combined_mask, combined_dims)
                _ensure_value_metadata(ctx, combined_mask)
                attn_mask = combined_mask
            elif attn_mask is None and bias_val is not None:
                attn_mask = bias_val

            attn_output_name = ctx.fresh_name("dpa_attn_out")
            if attn_mask is None:
                attn_out = builder.Attention(
                    q_attn,
                    k_attn,
                    v_attn,
                    _outputs=[attn_output_name],
                )
            else:
                attn_out = builder.Attention(
                    q_attn,
                    k_attn,
                    v_attn,
                    attn_mask,
                    _outputs=[attn_output_name],
                )
            attn_out.type = ir.TensorType(_dtype_enum_from_value(v_attn))
            _stamp_type_and_shape(
                attn_out, (batch_dim_i, q_num_heads_i, q_len_i, v_head_dim_i)
            )
            _ensure_value_metadata(ctx, attn_out)

            _bind_attended(ctx, out_var, attn_out)
            return

        q_t = builder.Transpose(
            q_val,
            _outputs=[ctx.fresh_name("dpa_qT")],
            perm=[0, 2, 1, 3],
        )
        q_t.type = ir.TensorType(_dtype_enum_from_value(q_val))
        _stamp_type_and_shape(q_t, (batch_dim_i, q_num_heads_i, q_len_i, head_dim_i))
        _ensure_value_metadata(ctx, q_t)

        k_expanded = expand_grouped_kv_heads(
            ctx,
            k_val,
            q_num_heads=q_num_heads_i,
            kv_num_heads=k_num_heads_i,
            batch_dim=batch_dim_i,
            seq_dim=k_len_i,
            head_dim=head_dim_i,
            prefix="dpa_k_gqa",
            op_name="nnx.dot_product_attention",
        )

        k_t = builder.Transpose(
            k_expanded,
            _outputs=[ctx.fresh_name("dpa_kT")],
            perm=[0, 2, 3, 1],
        )
        k_t.type = ir.TensorType(_dtype_enum_from_value(k_expanded))
        _stamp_type_and_shape(k_t, (batch_dim_i, q_num_heads_i, head_dim_i, k_len_i))
        _ensure_value_metadata(ctx, k_t)

        logits = builder.MatMul(
            q_t,
            k_t,
            _outputs=[ctx.fresh_name("dpa_logits")],
        )
        logits.type = ir.TensorType(_dtype_enum_from_value(q_val))
        _stamp_type_and_shape(logits, (batch_dim_i, q_num_heads_i, q_len_i, k_len_i))
        _ensure_value_metadata(ctx, logits)

        scale = ctx.builder.add_initializer_from_scalar(
            name=ctx.fresh_name("dpa_scale"),
            value=np.asarray(1.0 / np.sqrt(float(head_dim_i)), dtype=np_dtype),
        )

        scaled = builder.Mul(
            logits,
            scale,
            _outputs=[ctx.fresh_name("dpa_scaled")],
        )
        scaled.type = ir.TensorType(_dtype_enum_from_value(logits))
        _stamp_type_and_shape(scaled, (batch_dim_i, q_num_heads_i, q_len_i, k_len_i))
        _ensure_value_metadata(ctx, scaled)

        current_logits: ir.Value = scaled

        if has_bias and bias_var is not None:
            fallback_bias_raw: ir.Value = ctx.get_value_for_var(
                bias_var, name_hint=ctx.fresh_name("dpa_bias")
            )
            bias_val = cast_param_like(
                ctx, fallback_bias_raw, current_logits, name_hint="dpa_bias_cast"
            )
            bias_shape = tuple(getattr(getattr(bias_var, "aval", None), "shape", ()))
            bias_dims = tuple(
                _coerce_dim(dim, f"bias_dim_{idx}")[0]
                for idx, dim in enumerate(bias_shape)
            )
            _stamp_type_and_shape(bias_val, bias_dims)
            biased = builder.Add(
                current_logits,
                bias_val,
                _outputs=[ctx.fresh_name("dpa_bias_add")],
            )
            biased.type = ir.TensorType(_dtype_enum_from_value(current_logits))
            _stamp_type_and_shape(
                biased, (batch_dim_i, q_num_heads_i, q_len_i, k_len_i)
            )
            _ensure_value_metadata(ctx, biased)
            current_logits = biased

        if has_mask and mask_var is not None:
            mask_val = ctx.get_value_for_var(
                mask_var, name_hint=ctx.fresh_name("dpa_mask")
            )
            mask_shape = tuple(getattr(getattr(mask_var, "aval", None), "shape", ()))
            mask_dims: list[DimLike] = []
            for idx, dim in enumerate(mask_shape):
                dim_val, _ = _coerce_dim(dim, f"mask_dim_{idx}")
                mask_dims.append(dim_val)
            mask_dims_tuple = tuple(mask_dims)
            mask_dtype = np.dtype(
                getattr(getattr(mask_var, "aval", None), "dtype", np.bool_)
            )
            if mask_dtype != np.bool_:
                mask_bool = builder.Cast(
                    mask_val,
                    _outputs=[ctx.fresh_name("dpa_mask_bool")],
                    to=int(ir.DataType.BOOL.value),
                )
                mask_val = mask_bool
                _stamp_type_and_shape(mask_val, mask_dims_tuple)
                _ensure_value_metadata(ctx, mask_val)
            else:
                _stamp_type_and_shape(mask_val, mask_dims_tuple)
                _ensure_value_metadata(ctx, mask_val)

            fill_value = ctx.builder.add_initializer_from_scalar(
                name=ctx.fresh_name("dpa_mask_fill"),
                value=np.asarray(np.finfo(np_dtype).min, dtype=np_dtype),
            )

            masked_logits = builder.Where(
                mask_val,
                current_logits,
                fill_value,
                _outputs=[ctx.fresh_name("dpa_masked")],
            )
            masked_logits.type = ir.TensorType(_dtype_enum_from_value(current_logits))
            _stamp_type_and_shape(
                masked_logits, (batch_dim_i, q_num_heads_i, q_len_i, k_len_i)
            )
            _ensure_value_metadata(ctx, masked_logits)
            current_logits = masked_logits

        weights = builder.Softmax(
            current_logits,
            _outputs=[ctx.fresh_name("dpa_weights")],
            axis=3,
        )
        weights.type = ir.TensorType(_dtype_enum_from_value(current_logits))
        _stamp_type_and_shape(weights, (batch_dim_i, q_num_heads_i, q_len_i, k_len_i))
        _ensure_value_metadata(ctx, weights)

        if det_input is not None:
            training_mode = builder.Not(
                det_input,
                _outputs=[ctx.fresh_name("dpa_training_mode")],
            )
            training_mode.type = ir.TensorType(ir.DataType.BOOL)
            _stamp_type_and_shape(training_mode, ())
            _ensure_value_metadata(ctx, training_mode)
            ratio_val = ctx.builder.add_initializer_from_scalar(
                name=ctx.fresh_name("dpa_dropout_ratio"),
                value=np.asarray(dropout_rate, dtype=np.float32),
            )
            weights_shape = (batch_dim_i, q_num_heads_i, q_len_i, k_len_i)
            weights_dtype = _dtype_enum_from_value(weights)
            if params.get("broadcast_dropout", True):
                # Flax shares one mask among the batch and the heads.
                weights = shared_mask_dropout(
                    ctx,
                    weights,
                    (batch_dim, q_num_heads_i, q_len, k_len),
                    broadcast_dims=(0, 1),
                    ratio=ratio_val,
                    training=training_mode,
                )
            else:
                weights = _builder_op(
                    ctx,
                    "Dropout",
                    [weights, ratio_val, training_mode],
                    name_hint="dpa_dropout_weights",
                    dtype=weights_dtype,
                    shape=weights_shape,
                )

        v_expanded = expand_grouped_kv_heads(
            ctx,
            v_val,
            q_num_heads=q_num_heads_i,
            kv_num_heads=v_num_heads_i,
            batch_dim=batch_dim_i,
            seq_dim=k_len_i,
            head_dim=v_head_dim_i,
            prefix="dpa_v_gqa",
            op_name="nnx.dot_product_attention",
        )

        v_t = builder.Transpose(
            v_expanded,
            _outputs=[ctx.fresh_name("dpa_vT")],
            perm=[0, 2, 1, 3],
        )
        v_t.type = ir.TensorType(_dtype_enum_from_value(v_expanded))
        _stamp_type_and_shape(v_t, (batch_dim_i, q_num_heads_i, k_len_i, v_head_dim_i))
        _ensure_value_metadata(ctx, v_t)

        out_t = builder.MatMul(
            weights,
            v_t,
            _outputs=[ctx.fresh_name("dpa_outT")],
        )
        out_t.type = ir.TensorType(_dtype_enum_from_value(v_expanded))
        _stamp_type_and_shape(
            out_t, (batch_dim_i, q_num_heads_i, q_len_i, v_head_dim_i)
        )
        _ensure_value_metadata(ctx, out_t)

        _bind_attended(ctx, out_var, out_t)

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        def _make_patch(
            orig: Callable[..., Any] | None,
        ) -> Callable[..., Any]:
            cls._ORIG_CALL = orig

            def patched(
                query: Any,
                key: Any,
                value: Any,
                bias: Any | None = None,
                mask: Any | None = None,
                *,
                broadcast_dropout: bool = True,
                dropout_rate: float = 0.0,
                deterministic: Any = False,
                dtype: Any | None = None,
                dropout_rng: Any | None = None,
            ) -> Any:
                # Arguments missing above (is_causal, precision, module, ...)
                # make the caller trace Flax's own implementation.
                active = is_runtime_flag("deterministic", deterministic) or (
                    not deterministic
                )
                if dropout_rate and active and "deterministic" not in runtime_flags():
                    raise NotImplementedError("Dropout follows the JAX key")
                if query.ndim != 4 or key.shape[-2] != value.shape[-2]:
                    raise NotImplementedError("Only one batch axis is fused")
                query, key, value = nnx_dtypes.promote_dtype(
                    (query, key, value), dtype=dtype
                )
                operands = [query, key, value]
                has_mask = mask is not None
                has_bias = bias is not None
                if has_mask:
                    operands.append(mask)
                if has_bias:
                    operands.append(bias)
                static_kwargs = {
                    "broadcast_dropout": broadcast_dropout,
                    "dropout_rate": dropout_rate,
                    "deterministic": deterministic,
                    "dropout_rng": dropout_rng,
                }
                return cls._PRIM.bind(
                    *operands,
                    has_mask=has_mask,
                    has_bias=has_bias,
                    **{
                        name: (
                            _DynamicParamWrapper(argument)
                            if hasattr(argument, "aval")
                            else argument
                        )
                        for name, argument in static_kwargs.items()
                        if argument is not None
                    },
                )

            return patched

        return [
            AssignSpec(
                "flax.nnx", "dot_product_attention_p", cls._PRIM, delete_if_missing=True
            ),
            MonkeyPatchSpec(
                target="flax.nnx",
                attr="dot_product_attention",
                make_value=_make_patch,
                delete_if_missing=False,
            ),
        ]

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if not cls._ABSTRACT_EVAL_BOUND:
            cls._PRIM.def_abstract_eval(cls.abstract_eval)
            cls._ABSTRACT_EVAL_BOUND = True


@DotProductAttentionPlugin._PRIM.def_impl
def _dpa_impl(q: Any, k: Any, v: Any, *extra: Any, **params: Any) -> Any:
    has_mask = bool(params.pop("has_mask", False))
    has_bias = bool(params.pop("has_bias", False))
    idx = 0
    mask = extra[idx] if has_mask else None
    idx += 1 if has_mask else 0
    bias = extra[idx] if has_bias else None

    if DotProductAttentionPlugin._ORIG_CALL is None:
        raise RuntimeError("Original nnx.dot_product_attention not captured")

    call_kwargs = dict(params)
    if mask is not None:
        call_kwargs["mask"] = mask
    if bias is not None:
        call_kwargs["bias"] = bias
    return DotProductAttentionPlugin._ORIG_CALL(q, k, v, **call_kwargs)


DotProductAttentionPlugin.ensure_abstract_eval_bound()
