# jax2onnx/plugins/flax/nnx/rms_norm.py

from __future__ import annotations
from typing import Any, Callable, ClassVar, Final, cast

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from flax.nnx.nn import dtypes as nnx_dtypes

import onnx_ir as ir
from jax2onnx.converter.typing_support import (
    IRBuilderProtocol,
    LoweringContextProtocol,
)
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx._compat.jax import JaxprEqn, Primitive, ShapedArray
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    construct_and_call,
    register_native_primitive,
    with_requested_dtype,
    with_rng_seed,
)
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins.flax._axes import is_last_axis
from jax2onnx.plugins._utils import cast_param_like
from jax2onnx.plugins._ir_shapes import (
    _stamp_type_and_shape,
    _dim_label_from_value_or_aval,
    _to_ir_dim_for_shape,
    _ensure_value_metadata,
)
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax._opset_utils import builder_reduce_with_axes

RMS_NORM_PRIM: Final[Primitive] = Primitive("nnx.rms_norm")
RMS_NORM_PRIM.multiple_results = False


EXPECT_RMS_NORM_NATIVE: Final = EG(
    [
        (
            "RMSNormalization",
            {
                "counts": {
                    "RMSNormalization": 1,
                    "ReduceMean": 0,
                }
            },
        )
    ]
)

EXPECT_RMS_NORM_EXPLICIT: Final = EG(
    [
        (
            "Mul -> ReduceMean -> Add -> Sqrt -> Div -> Mul",
            {
                "counts": {
                    "RMSNormalization": 0,
                    "Pow": 0,
                    "ReduceMean": 1,
                    "Add": 1,
                    "Sqrt": 1,
                    "Div": 1,
                    "Mul": 2,
                }
            },
        )
    ]
)

# Compatibility alias for framework adapters whose registered cases use auto mode,
# which emits the explicit graph.
EXPECT_RMS_NORM_GRAPH: Final = EXPECT_RMS_NORM_EXPLICIT

RMS_NORM_ONNX_COMPONENTS: Final = [
    {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
    {
        "component": "Cast",
        "doc": "https://onnx.ai/onnx/operators/onnx__Cast.html",
    },
    {"component": "Div", "doc": "https://onnx.ai/onnx/operators/onnx__Div.html"},
    {"component": "Mul", "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html"},
    {
        "component": "ReduceMean",
        "doc": "https://onnx.ai/onnx/operators/onnx__ReduceMean.html",
    },
    {
        "component": "RMSNormalization",
        "doc": "https://onnx.ai/onnx/operators/onnx__RMSNormalization.html",
    },
    {"component": "Sqrt", "doc": "https://onnx.ai/onnx/operators/onnx__Sqrt.html"},
]


def _require_builder(ctx: LoweringContextProtocol) -> IRBuilderProtocol:
    return ctx.builder


def _const_from_array(
    ctx: LoweringContextProtocol,
    name_hint: str,
    arr: np.ndarray[Any, np.dtype[Any]],
) -> ir.Value:
    builder = ctx.builder
    base_name = ctx.fresh_name(name_hint)
    np_arr = np.asarray(arr)

    inside_function = bool(
        getattr(ctx, "_inside_function_scope", False)
        or getattr(ctx, "_function_mode", False)
    )
    builder_mode = bool(getattr(builder, "_function_mode", False))

    if not inside_function and not builder_mode:
        initializer: ir.Value = builder.add_initializer_from_array(
            name=base_name, array=np_arr
        )
        return initializer

    value = ir.Value(
        name=base_name,
        type=ir.TensorType(numpy_dtype_to_ir(np_arr.dtype)),
        shape=ir.Shape(tuple(int(d) for d in np_arr.shape)),
        const_value=ir.tensor(np_arr),
    )

    handler = getattr(ctx, "_handle_initializer_append", None)
    if callable(handler):
        handler(value)
        return value

    init_list = getattr(ctx, "_initializers", None)
    if init_list is not None and hasattr(init_list, "append"):
        init_list.append(value)
        return value

    builder_inits = getattr(builder, "initializers", None)
    if isinstance(builder_inits, list):
        builder_inits.append(value)
    return value


@register_native_primitive(
    jaxpr_primitive=RMS_NORM_PRIM.name,
    jax_doc="https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/normalization.html#flax.nnx.RMSNorm",
    onnx=RMS_NORM_ONNX_COMPONENTS,
    since="0.2.0",
    context="primitives.nnx",
    component="rms_norm",
    testcases=[
        {
            "testcase": "rms_norm_basic",
            "callable": construct_and_call(
                nnx.RMSNorm,
                num_features=6,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(2, 6)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_RMS_NORM_GRAPH,
        },
        {
            "testcase": "rms_norm_opset22",
            "callable": construct_and_call(
                nnx.RMSNorm,
                num_features=6,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(2, 6)],
            "opset_version": 22,
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_RMS_NORM_EXPLICIT,
        },
        {
            # ReduceMean takes its axes as an attribute before opset 18.
            "testcase": "rms_norm_opset17",
            "callable": construct_and_call(
                nnx.RMSNorm,
                num_features=6,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(2, 6)],
            "opset_version": 17,
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_RMS_NORM_EXPLICIT,
        },
        {
            "testcase": "rms_norm_prefer_native",
            "callable": construct_and_call(
                nnx.RMSNorm,
                num_features=6,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(2, 6)],
            "normalization_mode": "prefer_native",
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_RMS_NORM_NATIVE,
        },
        {
            "testcase": "rms_norm_decomposed",
            "callable": construct_and_call(
                nnx.RMSNorm,
                num_features=6,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(2, 6)],
            "normalization_mode": "force_decomposed",
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_RMS_NORM_EXPLICIT,
        },
        {
            "testcase": "rms_norm_use_scale_false",
            "callable": construct_and_call(
                nnx.RMSNorm,
                num_features=6,
                use_scale=False,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(2, 6)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_RMS_NORM_GRAPH,
        },
        {
            "testcase": "rms_norm_4d_dynamic",
            "callable": construct_and_call(
                nnx.RMSNorm,
                num_features=3,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 4, 4, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_RMS_NORM_GRAPH,
        },
        {
            "testcase": "rms_norm_4d_dynamic_no_scale",
            "callable": construct_and_call(
                nnx.RMSNorm,
                num_features=3,
                use_scale=False,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 4, 4, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_RMS_NORM_GRAPH,
        },
    ],
)
class RMSNormPlugin(PrimitiveLeafPlugin):
    """IR-only plugin for flax.nnx.RMSNorm → ONNX RMSNormalization."""

    _PRIM: ClassVar[Primitive] = RMS_NORM_PRIM
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    # ---------------- abstract eval ----------------
    @staticmethod
    def abstract_eval(x: Any, scale: Any, *, epsilon: float, axis: int) -> ShapedArray:
        del scale, epsilon, axis
        return ShapedArray(x.shape, x.dtype)

    # ---------------- lowering ----------------
    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        x_var, scale_var = eqn.invars[:2]
        y_var = eqn.outvars[0]

        params = dict(getattr(eqn, "params", {}) or {})
        epsilon = float(params.get("epsilon", 1e-5))
        axis = int(params.get("axis", -1))

        x_val = ctx.get_value_for_var(x_var, name_hint=ctx.fresh_name("x"))
        scale_val = ctx.get_value_for_var(scale_var, name_hint=ctx.fresh_name("scale"))

        scale_val = cast_param_like(ctx, scale_val, x_val, name_hint="rms_scale_cast")

        x_shape: tuple[object, ...] = tuple(
            getattr(getattr(x_var, "aval", None), "shape", ())
        )
        rank = len(x_shape)
        if rank == 0:
            raise ValueError("RMSNorm requires tensor inputs")
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise ValueError("axis out of range for RMSNorm")

        builder = _require_builder(ctx)
        opset = int(builder.opset)

        dims: tuple[str | int | None, ...] = tuple(
            _dim_label_from_value_or_aval(x_val, x_shape, i) for i in range(rank)
        )

        x_np_dtype = np.dtype(
            getattr(getattr(x_var, "aval", None), "dtype", np.float32)
        )
        x_ir_dtype = getattr(getattr(x_val, "type", None), "dtype", ir.DataType.FLOAT)

        if (
            ctx.normalization_mode == "prefer_native"
            and opset >= 23
            and hasattr(builder, "RMSNormalization")
        ):
            y_val = cast(
                ir.Value,
                builder.RMSNormalization(
                    x_val,
                    scale_val,
                    axis=int(axis),
                    epsilon=float(epsilon),
                    stash_type=int(x_ir_dtype),
                    _outputs=[ctx.fresh_name("RMSNorm")],
                ),
            )
            x_dtype = getattr(getattr(x_val, "type", None), "dtype", None)
            if x_dtype is not None:
                y_val.type = ir.TensorType(x_dtype)
            _stamp_type_and_shape(y_val, dims)
            _ensure_value_metadata(ctx, y_val)
            ctx.bind_value_for_var(y_var, y_val)
            return

        eps_const = _const_from_array(ctx, "eps", np.asarray(epsilon, dtype=x_np_dtype))
        eps_const = ctx.cast_like(eps_const, x_val, name_hint="rms_eps_cast")
        # ReduceMean takes its axes as an input from opset 18 and as an
        # attribute before that.
        axes_const = (
            _const_from_array(ctx, "axes", np.asarray([int(axis)], dtype=np.int64))
            if opset >= 18
            else None
        )

        # Square with Mul rather than Pow: ONNX Runtime fuses the Pow form into
        # its own SimplifiedLayerNormalization kernel, bypassing this graph.
        squared = cast(
            ir.Value,
            builder.Mul(
                x_val,
                x_val,
                _outputs=[ctx.fresh_name("rms_squared")],
            ),
        )
        squared.type = ir.TensorType(x_ir_dtype)
        _stamp_type_and_shape(squared, dims)

        mean_shape = list(x_shape)
        if axis < len(mean_shape):
            mean_shape[axis] = 1
        mean_dims = tuple(_to_ir_dim_for_shape(d) for d in mean_shape)

        mean_out = builder_reduce_with_axes(
            ctx,
            squared,
            op_type="ReduceMean",
            axes=(int(axis),),
            axes_input=axes_const,
            keepdims=1,
            name_hint="rms_mean",
        )
        mean_out.type = ir.TensorType(x_ir_dtype)
        _stamp_type_and_shape(mean_out, mean_dims)

        add_out = cast(
            ir.Value,
            builder.Add(
                mean_out,
                eps_const,
                _outputs=[ctx.fresh_name("rms_add")],
            ),
        )
        add_out.type = ir.TensorType(x_ir_dtype)
        _stamp_type_and_shape(add_out, mean_dims)

        sqrt_out = cast(
            ir.Value,
            builder.Sqrt(
                add_out,
                _outputs=[ctx.fresh_name("rms_sqrt")],
            ),
        )
        sqrt_out.type = ir.TensorType(x_ir_dtype)
        _stamp_type_and_shape(sqrt_out, mean_dims)

        div_out = cast(
            ir.Value,
            builder.Div(
                x_val,
                sqrt_out,
                _outputs=[ctx.fresh_name("rms_div")],
            ),
        )
        div_out.type = ir.TensorType(x_ir_dtype)
        _stamp_type_and_shape(div_out, dims)

        y_val = cast(
            ir.Value,
            builder.Mul(
                div_out,
                scale_val,
                _outputs=[ctx.fresh_name("rms_out")],
            ),
        )
        y_val.type = ir.TensorType(x_ir_dtype)
        _stamp_type_and_shape(y_val, dims)
        _ensure_value_metadata(ctx, y_val)

        ctx.bind_value_for_var(y_var, y_val)

    # ---------------- monkey patch & binding ----------------
    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return [
            AssignSpec("flax.nnx", "rms_norm_p", cls._PRIM, delete_if_missing=True),
            MonkeyPatchSpec(nnx.RMSNorm, "__call__", cls._patch_call),
        ]

    @staticmethod
    def _prepare_scale(scale_obj: Any | None, size: int, dtype: Any) -> jax.Array:
        if scale_obj is None:
            return jnp.ones((size,), dtype=dtype)
        arr = jnp.asarray(scale_obj, dtype=dtype)
        if arr.size != size:
            return jnp.ones((size,), dtype=dtype)
        return jnp.reshape(arr, (size,))

    @classmethod
    def _patch_call(cls, orig: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(self: nnx.RMSNorm, x: Any, mask: Any | None = None) -> Any:
            if mask is not None:
                return orig(self, x, mask=mask)

            x_arr = jnp.asarray(x)
            scale_param = None
            if getattr(self, "use_scale", True):
                scale_field = getattr(self, "scale", None)
                if scale_field is not None:
                    scale_param = scale_field.value
            promote_dtype = getattr(self, "promote_dtype", None)
            if promote_dtype is not nnx_dtypes.promote_dtype:
                # Custom promotion hooks may alter values as well as dtypes.
                return orig(self, x, mask=mask)
            if (
                not is_last_axis(self.feature_axes, x_arr.ndim)
                or not is_last_axis(self.reduction_axes, x_arr.ndim)
                or self.axis_name is not None
            ):
                return orig(self, x, mask=mask)
            x_promoted, scale_promoted = promote_dtype(
                (x_arr, scale_param),
                dtype=getattr(self, "dtype", None),
            )
            result_dtype = x_promoted.dtype
            stats_dtype = jnp.promote_types(result_dtype, jnp.float32)
            x_stats = jnp.asarray(x_promoted, dtype=stats_dtype)

            axis = -1
            feat_dim = x_stats.shape[axis]
            if feat_dim is None:
                raise ValueError("RMSNorm requires a known feature dimension")

            scale_vec = cls._prepare_scale(scale_promoted, feat_dim, stats_dtype)

            out = cls._PRIM.bind(
                x_stats,
                scale_vec,
                epsilon=float(getattr(self, "epsilon", 1e-5)),
                axis=axis,
            )
            return jnp.asarray(out, dtype=result_dtype)

        return wrapped

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if not cls._ABSTRACT_EVAL_BOUND:
            cls._PRIM.def_abstract_eval(cls.abstract_eval)
            cls._ABSTRACT_EVAL_BOUND = True


@RMSNormPlugin._PRIM.def_impl
def _impl_rms_norm(x: Any, scale: Any, *, epsilon: float, axis: int) -> Any:
    axis_val = int(axis)
    if axis_val < 0:
        axis_val += x.ndim
    if axis_val < 0 or axis_val >= x.ndim:
        raise ValueError("axis out of range for RMSNorm")

    sq_mean = jnp.mean(jnp.square(x), axis=axis_val, keepdims=True)
    inv_rms = jnp.reciprocal(jnp.sqrt(sq_mean + epsilon))
    normed = x * inv_rms

    scale = jnp.asarray(scale, dtype=normed.dtype)
    bshape = [1] * normed.ndim
    bshape[axis_val] = scale.shape[0]
    scale = jnp.reshape(scale, bshape)

    return normed * scale
