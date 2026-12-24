# jax2onnx/plugins/equinox/eqx/nn/rms_norm.py

from __future__ import annotations

from typing import Any, Callable, ClassVar, cast

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import batching

from jax2onnx._compat.equinox import normalization_sentinel as _SENTINEL
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import (
    DimInput,
    _dim_label_from_value_or_aval,
    _ensure_value_metadata,
    _stamp_type_and_shape,
)
from jax2onnx.plugins._normalization_utils import RMS_NORM_ONNX_COMPONENTS
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph
from jax2onnx.plugins._utils import cast_param_like
from jax2onnx.plugins.jax.lax._index_utils import _const_i64
from jax2onnx.plugins.jax.lax._opset_utils import builder_reduce_with_axes
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    construct_and_call,
    register_native_primitive,
    with_requested_dtype,
)


def _axes_for_tail(x_rank: int, tail_rank: int) -> tuple[int, ...]:
    axis_start = max(x_rank - tail_rank, 0)
    return tuple(range(axis_start, x_rank))


def _aval_shape(value: object) -> tuple[DimInput, ...]:
    aval = getattr(value, "aval", None)
    return tuple(cast(DimInput, dim) for dim in getattr(aval, "shape", ()))


def _batched_rms_norm(*, dtype: Any, in_axes: int = 0) -> Callable[..., jax.Array]:
    layer = eqx.nn.RMSNorm(16, eps=1e-5, dtype=dtype)
    batched: Callable[..., jax.Array] = jax.vmap(layer, in_axes=in_axes)
    return batched


@register_native_primitive(
    jaxpr_primitive="eqx.nn.rms_norm",
    jax_doc="https://docs.kidger.site/equinox/api/nn/normalisation/#equinox.nn.RMSNorm",
    onnx=RMS_NORM_ONNX_COMPONENTS,
    since="0.10.2",
    context="primitives.eqx",
    component="rms_norm",
    testcases=[
        {
            "testcase": "rms_norm_vector",
            "callable": construct_and_call(
                eqx.nn.RMSNorm, 16, eps=1e-5, dtype=with_requested_dtype()
            ),
            "input_shapes": [(16,)],
            "post_check_onnx_graph": expect_graph(
                ["Div:16 -> Mul:16 -> Add:16 -> Identity:16"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "rms_norm_no_affine",
            "callable": construct_and_call(
                eqx.nn.RMSNorm, 8, use_weight=False, use_bias=False
            ),
            "input_shapes": [(8,)],
            "post_check_onnx_graph": expect_graph(
                ["Div:8 -> Mul:8 -> Add:8 -> Identity:8"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "rms_norm_prefer_native",
            "callable": construct_and_call(
                eqx.nn.RMSNorm, 16, eps=1e-5, dtype=with_requested_dtype()
            ),
            "input_shapes": [(16,)],
            "normalization_mode": "prefer_native",
            "post_check_onnx_graph": expect_graph(
                ["RMSNormalization:16 -> Add:16 -> Identity:16"],
                must_absent=["ReduceMean"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "rms_norm_multiaxis_prefer_native",
            "callable": construct_and_call(
                eqx.nn.RMSNorm, (4, 8), dtype=with_requested_dtype()
            ),
            "input_shapes": [(4, 8)],
            "normalization_mode": "prefer_native",
            "post_check_onnx_graph": expect_graph(
                ["RMSNormalization:4x8 -> Add:4x8 -> Identity:4x8"],
                must_absent=["ReduceMean"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "batched_rms_norm_prefer_native",
            "callable": construct_and_call(
                _batched_rms_norm, dtype=with_requested_dtype()
            ),
            "input_shapes": [("B", 16)],
            "normalization_mode": "prefer_native",
            "post_check_onnx_graph": expect_graph(
                ["RMSNormalization:Bx16 -> Add:Bx16 -> Identity:Bx16"],
                symbols={"B": None},
                must_absent=["ReduceMean"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "rms_norm_vmap_last_axis",
            "callable": construct_and_call(
                _batched_rms_norm, in_axes=1, dtype=with_requested_dtype()
            ),
            "input_shapes": [(16, 16)],
            "normalization_mode": "prefer_native",
            "post_check_onnx_graph": expect_graph(
                [
                    {
                        "path": "Transpose:16x16 -> RMSNormalization:16x16 -> "
                        "Add:16x16 -> Identity:16x16",
                        "attrs": {"Transpose": {"perm": [1, 0]}},
                    }
                ],
                must_absent=["ReduceMean"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "rms_norm_prefer_native_opset22",
            "callable": construct_and_call(
                eqx.nn.RMSNorm, 16, eps=1e-5, dtype=with_requested_dtype()
            ),
            "input_shapes": [(16,)],
            "normalization_mode": "prefer_native",
            "opset_version": 22,
            "post_check_onnx_graph": expect_graph(
                ["Div:16 -> Mul:16 -> Add:16 -> Identity:16"],
                must_absent=["RMSNormalization"],
                no_unused_inputs=True,
            ),
        },
        {
            # ReduceMean takes its axes as an attribute before opset 18.
            "testcase": "rms_norm_opset17",
            "callable": construct_and_call(
                eqx.nn.RMSNorm, 16, eps=1e-5, dtype=with_requested_dtype()
            ),
            "input_shapes": [(16,)],
            "opset_version": 17,
            "post_check_onnx_graph": expect_graph(
                ["Div:16 -> Mul:16 -> Add:16 -> Identity:16"],
                must_absent=["RMSNormalization"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class RMSNormPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar[Primitive] = Primitive("eqx.nn.rms_norm")
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        x: jax_core.AbstractValue,
        scale: jax_core.AbstractValue,
        bias: jax_core.AbstractValue,
        *,
        epsilon: float,
        result_dtype: np.dtype[Any],
    ) -> ShapedArray:
        del scale, bias, epsilon
        return ShapedArray(x.shape, result_dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: jax_core.JaxprEqn) -> None:
        x_var, scale_var, bias_var = eqn.invars
        out_var = eqn.outvars[0]

        x_val = ctx.get_value_for_var(x_var, name_hint=ctx.fresh_name("rms_in"))
        scale_val = ctx.get_value_for_var(
            scale_var, name_hint=ctx.fresh_name("rms_scale")
        )
        bias_val = ctx.get_value_for_var(bias_var, name_hint=ctx.fresh_name("rms_bias"))

        scale_val = cast_param_like(ctx, scale_val, x_val, name_hint="rms_scale_cast")
        bias_val = cast_param_like(ctx, bias_val, x_val, name_hint="rms_bias_cast")

        out_spec = ctx.get_value_for_var(out_var, name_hint=ctx.fresh_name("rms_out"))

        x_shape = _aval_shape(x_var)
        scale_shape = _aval_shape(scale_var)

        axes = _axes_for_tail(len(x_shape), len(scale_shape))

        epsilon = float(eqn.params.get("epsilon", 1e-5))
        result_dtype = np.dtype(
            eqn.params.get("result_dtype", getattr(x_var.aval, "dtype", np.float32))
        )

        x_np_dtype = np.dtype(
            getattr(getattr(x_var, "aval", None), "dtype", np.float32)
        )
        builder = ctx.builder
        x_dtype = x_val.dtype

        if (
            ctx.normalization_mode == "prefer_native"
            and int(ctx.opset) >= 23
            and hasattr(builder, "RMSNormalization")
        ):
            # Equinox computes in at least float32 (the patch casts x), so the
            # statistics are stashed in x's dtype. ONNX RMSNormalization has no
            # bias; Equinox's optional bias is added below.
            scaled: ir.Value = builder.RMSNormalization(
                x_val,
                scale_val,
                axis=int(axes[0]) if axes else -1,
                epsilon=epsilon,
                stash_type=int(x_dtype if x_dtype is not None else ir.DataType.FLOAT),
                _outputs=[ctx.fresh_name("rms_native")],
            )
            if x_dtype is not None:
                scaled.type = ir.TensorType(x_dtype)
            _stamp_type_and_shape(scaled, x_shape)
        else:
            # ReduceMean takes its axes as an input from opset 18 and as an
            # attribute before that.
            axes_val = (
                _const_i64(ctx, np.asarray(axes, dtype=np.int64), "rms_axes")
                if int(ctx.opset) >= 18
                else None
            )
            eps_val = ctx.bind_const_for_var(
                object(), np.asarray(epsilon, dtype=x_np_dtype)
            )

            # Square with Mul rather than Pow: ONNX Runtime fuses the Pow form into
            # its own SimplifiedLayerNormalization kernel, bypassing this graph.
            squared: ir.Value = builder.Mul(
                x_val,
                x_val,
                _outputs=[ctx.fresh_name("rms_squared")],
            )
            if x_dtype is not None:
                squared.type = ir.TensorType(x_dtype)
            _stamp_type_and_shape(squared, x_shape)

            mean_dims = list(x_shape)
            for axis in axes:
                if axis < len(mean_dims):
                    mean_dims[axis] = 1
            mean_dims_tuple = tuple(mean_dims)

            mean_out: ir.Value = builder_reduce_with_axes(
                ctx,
                squared,
                op_type="ReduceMean",
                axes=tuple(int(axis) for axis in axes),
                axes_input=axes_val,
                keepdims=1,
                name_hint="rms_mean",
            )
            if x_dtype is not None:
                mean_out.type = ir.TensorType(x_dtype)
            _stamp_type_and_shape(mean_out, mean_dims_tuple)

            add_out: ir.Value = builder.Add(
                mean_out,
                eps_val,
                _outputs=[ctx.fresh_name("rms_add")],
            )
            if x_dtype is not None:
                add_out.type = ir.TensorType(x_dtype)
            _stamp_type_and_shape(add_out, mean_dims_tuple)

            sqrt_out: ir.Value = builder.Sqrt(
                add_out,
                _outputs=[ctx.fresh_name("rms_sqrt")],
            )
            if x_dtype is not None:
                sqrt_out.type = ir.TensorType(x_dtype)
            _stamp_type_and_shape(sqrt_out, mean_dims_tuple)

            div_out: ir.Value = builder.Div(
                x_val,
                sqrt_out,
                _outputs=[ctx.fresh_name("rms_div")],
            )
            if x_dtype is not None:
                div_out.type = ir.TensorType(x_dtype)
            _stamp_type_and_shape(div_out, x_shape)

            scaled = builder.Mul(
                div_out,
                scale_val,
                _outputs=[ctx.fresh_name("rms_scaled")],
            )
            if x_dtype is not None:
                scaled.type = ir.TensorType(x_dtype)
            _stamp_type_and_shape(scaled, x_shape)

        affine: ir.Value = builder.Add(
            scaled,
            bias_val,
            _outputs=[ctx.fresh_name("rms_affine")],
        )
        if x_dtype is not None:
            affine.type = ir.TensorType(x_dtype)
        _stamp_type_and_shape(affine, x_shape)

        if result_dtype != x_np_dtype:
            exemplar = ctx.bind_const_for_var(
                object(), np.zeros((), dtype=result_dtype)
            )
            result = cast_param_like(ctx, affine, exemplar, name_hint="rms_cast")
        else:
            result = affine

        stamped_dims: list[DimInput] = []
        for idx, dim in enumerate(x_shape):
            label = _dim_label_from_value_or_aval(x_val, x_shape, idx)
            stamped_dims.append(label if label is not None else dim)
        stamped_shape = tuple(stamped_dims)

        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name("RMSNorm")
        if getattr(result, "name", None) != desired_name:
            prior_type = getattr(result, "type", None)
            result = builder.Identity(result, _outputs=[desired_name])
            if prior_type is not None:
                result.type = prior_type

        _stamp_type_and_shape(result, stamped_shape)
        _ensure_value_metadata(ctx, result)
        ctx.bind_value_for_var(out_var, result)

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return [
            AssignSpec("equinox.nn", "rms_norm_p", cls._PRIM, delete_if_missing=True),
            MonkeyPatchSpec(
                target="equinox.nn.RMSNorm",
                attr="__call__",
                make_value=lambda orig: cls._patch_call(orig),
                delete_if_missing=False,
            ),
        ]

    @staticmethod
    def _patch_call(orig: Callable[..., Any] | None) -> Callable[..., Any]:
        del orig

        def wrapped(
            self: eqx.nn.RMSNorm,
            x: jax.Array,
            state: Any = _SENTINEL,
            *,
            key: jax.Array | None = None,
        ) -> Any:
            del key
            if x.shape != self.shape:
                raise ValueError(
                    "`RMSNorm(shape)(x)` requires `x.shape == shape`; consider jax.vmap."
                )

            orig_dtype = getattr(x, "dtype", None) or jnp.result_type(x)
            compute_dtype = jnp.result_type(orig_dtype, jnp.float32)
            x_cast = jnp.asarray(x, dtype=compute_dtype)

            if getattr(self, "use_weight", True):
                weight = jnp.asarray(self.weight, dtype=compute_dtype)
            else:
                weight = jnp.ones(self.shape, dtype=compute_dtype)

            if getattr(self, "use_bias", True):
                bias = jnp.asarray(self.bias, dtype=compute_dtype)
            else:
                bias = jnp.zeros(self.shape, dtype=compute_dtype)

            out = cast(
                jax.Array,
                RMSNormPlugin._PRIM.bind(
                    x_cast,
                    weight,
                    bias,
                    epsilon=float(self.eps),
                    result_dtype=np.dtype(orig_dtype),
                ),
            )

            if state is _SENTINEL:
                return out
            return out, state

        return wrapped

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if not cls._ABSTRACT_EVAL_BOUND:
            cls._PRIM.def_abstract_eval(cls.abstract_eval)
            cls._ABSTRACT_EVAL_BOUND = True


@RMSNormPlugin._PRIM.def_impl
def _rms_norm_impl(
    x: jax.Array,
    scale: jax.Array,
    bias: jax.Array,
    *,
    epsilon: float,
    result_dtype: np.dtype[Any],
) -> jax.Array:
    tail_rank = scale.ndim or 1
    axes = _axes_for_tail(x.ndim, tail_rank)
    sq_mean = jnp.mean(jnp.square(x), axis=axes, keepdims=True)
    inv_rms = jnp.reciprocal(jnp.sqrt(sq_mean + float(epsilon)))
    normed = x * inv_rms

    scale_arr = jnp.asarray(scale, dtype=normed.dtype)
    bias_arr = jnp.asarray(bias, dtype=normed.dtype)

    result = normed * scale_arr + bias_arr
    return cast(jax.Array, jnp.asarray(result, dtype=result_dtype))


def _rms_norm_batch_rule(
    batched_args: tuple[jax.Array, jax.Array, jax.Array],
    batch_dims: tuple[int | None, int | None, int | None],
    *,
    epsilon: float,
    result_dtype: np.dtype[Any],
) -> tuple[jax.Array, int]:
    x, scale, bias = batched_args
    x_bdim, scale_bdim, bias_bdim = batch_dims
    if x_bdim is None or scale_bdim is not None or bias_bdim is not None:
        raise NotImplementedError("Batching over RMSNorm parameters is not supported.")
    # The primitive normalizes the trailing axes that ``scale`` covers and
    # treats the leading ones as batch axes, so the mapped axis has to lead.
    if x_bdim != 0:
        x = jnp.moveaxis(x, x_bdim, 0)
    result = cast(
        jax.Array,
        RMSNormPlugin._PRIM.bind(
            x,
            scale,
            bias,
            epsilon=epsilon,
            result_dtype=result_dtype,
        ),
    )
    return result, 0


batching.primitive_batchers[RMSNormPlugin._PRIM] = _rms_norm_batch_rule
