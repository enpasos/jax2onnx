# jax2onnx/plugins/flax/nnx/group_norm.py

from __future__ import annotations
from typing import Any, Callable, ClassVar, Final, Sequence

import jax.numpy as jnp
from flax import nnx
from flax.nnx.nn import dtypes as nnx_dtypes

from jax2onnx._compat.jax import Primitive
from jax2onnx.plugins._group_norm import (
    GroupNormLowering,
    EXPECT_GROUP_NORM_EXPLICIT_FAST,
    EXPECT_GROUP_NORM_EXPLICIT_SLOW,
    EXPECT_GROUP_NORM_NATIVE_FLATTENED,
    EXPECT_GROUP_NORM_NATIVE_RANK2,
    EXPECT_GROUP_NORM_NATIVE_TRANSPOSED,
    GROUP_NORM_ONNX_COMPONENTS,
    group_norm,
)
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins.plugin_system import (
    construct_and_call,
    register_native_primitive,
    with_requested_dtype,
    with_rng_seed,
)

GROUP_NORM_PRIM: Final[Primitive] = Primitive("nnx.group_norm")
GROUP_NORM_PRIM.multiple_results = False


@register_native_primitive(
    jaxpr_primitive=GROUP_NORM_PRIM.name,
    jax_doc="https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/normalization.html#flax.nnx.GroupNorm",
    onnx=GROUP_NORM_ONNX_COMPONENTS,
    since="0.2.0",
    context="primitives.nnx",
    component="group_norm",
    testcases=[
        {
            "testcase": "group_norm",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=64,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(11, 2, 2, 64)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_EXPLICIT_FAST,
        },
        {
            "testcase": "group_norm_rank2",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=8,
                num_groups=4,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 8)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_EXPLICIT_FAST,
        },
        {
            "testcase": "group_norm_rank4",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=64,
                num_groups=8,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(3, 7, 7, 64)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_EXPLICIT_FAST,
        },
        {
            "testcase": "group_norm_no_bias",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=32,
                num_groups=8,
                use_bias=False,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 5, 5, 32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_EXPLICIT_FAST,
        },
        {
            "testcase": "group_norm_no_bias_no_scale",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=32,
                num_groups=8,
                use_bias=False,
                use_scale=False,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 16, 16, 32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_EXPLICIT_FAST,
        },
        {
            "testcase": "group_norm_bias_no_scale",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=32,
                num_groups=8,
                use_bias=True,
                use_scale=False,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 16, 16, 32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_EXPLICIT_FAST,
        },
        {
            "testcase": "group_norm_no_scale",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=32,
                num_groups=8,
                use_scale=False,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 5, 5, 32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_EXPLICIT_FAST,
        },
        {
            "testcase": "group_norm_no_bias_scale",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=32,
                num_groups=8,
                use_bias=False,
                use_scale=True,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 16, 16, 32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_EXPLICIT_FAST,
        },
        {
            "testcase": "group_norm_bias_scale",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=32,
                num_groups=8,
                use_bias=True,
                use_scale=True,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 16, 16, 32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_EXPLICIT_FAST,
        },
        {
            "testcase": "group_norm_semantic",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=32,
                num_groups=8,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 5, 5, 32)],
            "normalization_mode": "prefer_native",
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_NATIVE_TRANSPOSED,
        },
        {
            "testcase": "group_norm_rank2_semantic",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=8,
                num_groups=4,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 8)],
            "opset_version": 21,
            "normalization_mode": "prefer_native",
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_NATIVE_RANK2,
        },
        {
            "testcase": "group_norm_rank5_semantic",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=8,
                num_groups=4,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 2, 3, 5, 8)],
            "opset_version": 21,
            "normalization_mode": "prefer_native",
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_NATIVE_FLATTENED,
        },
        {
            "testcase": "group_norm_opset18",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=32,
                num_groups=8,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 5, 5, 32)],
            "opset_version": 18,
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_EXPLICIT_FAST,
        },
        {
            "testcase": "group_norm_decomposed",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=32,
                num_groups=8,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 5, 5, 32)],
            "normalization_mode": "force_decomposed",
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_EXPLICIT_FAST,
        },
        {
            "testcase": "group_norm_slow_variance",
            "callable": construct_and_call(
                nnx.GroupNorm,
                num_features=32,
                num_groups=8,
                use_fast_variance=False,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 5, 5, 32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_GROUP_NORM_EXPLICIT_SLOW,
        },
    ],
)
class GroupNormPlugin(GroupNormLowering):
    """IR-only plugin for native or framework-oriented NNX GroupNorm export."""

    _PRIM: ClassVar[Primitive] = GROUP_NORM_PRIM
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return [
            AssignSpec("flax.nnx", "group_norm_p", cls._PRIM, delete_if_missing=True),
            MonkeyPatchSpec(nnx.GroupNorm, "__call__", cls._patch_call),
        ]

    @classmethod
    def _patch_call(cls, orig: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(self: nnx.GroupNorm, x: Any, *, mask: Any | None = None) -> Any:
            if mask is not None or x.ndim < 2:
                # GroupNormalization has no mask and needs a batch axis.
                return orig(self, x, mask=mask)
            if (
                getattr(self, "reduction_axes", None) is not None
                or getattr(self, "axis_name", None) is not None
            ):
                # Custom statistics axes and collectives need the framework's
                # original implementation; this primitive models the default
                # per-example GroupNorm contract.
                return orig(self, x, mask=mask)

            x_arr = jnp.asarray(x)

            feature_axis = getattr(self, "feature_axis", -1)
            if isinstance(feature_axis, Sequence):
                feature_axis = feature_axis[0]
            feature_axis = int(feature_axis)

            channels = x_arr.shape[feature_axis]
            if channels is None:
                raise ValueError("GroupNorm requires a known channel dimension")

            scale_param = (
                self.scale.get_value() if getattr(self, "use_scale", False) else None
            )
            bias_param = (
                self.bias.get_value() if getattr(self, "use_bias", False) else None
            )
            promote_dtype = getattr(self, "promote_dtype", None)
            if promote_dtype is not nnx_dtypes.promote_dtype:
                # Custom promotion hooks can change values as well as dtypes;
                # preserve their exact framework behavior via the original path.
                return orig(self, x, mask=mask)
            x_promoted, scale_promoted, bias_promoted = promote_dtype(
                (x_arr, scale_param, bias_param),
                dtype=getattr(self, "dtype", None),
            )
            result_dtype = x_promoted.dtype
            stats_dtype = jnp.promote_types(result_dtype, jnp.float32)
            x_stats = jnp.asarray(x_promoted, dtype=stats_dtype)

            scale_val = cls._prepare_param(
                scale_promoted,
                channels,
                stats_dtype,
                default=1.0,
            )
            bias_val = cls._prepare_param(
                bias_promoted,
                channels,
                stats_dtype,
                default=0.0,
            )

            use_fast_variance = bool(getattr(self, "use_fast_variance", True))
            out = cls._PRIM.bind(
                x_stats,
                scale_val,
                bias_val,
                epsilon=float(getattr(self, "epsilon", 1e-5)),
                num_groups=int(getattr(self, "num_groups", 1)),
                channel_axis=feature_axis,
                use_fast_variance=use_fast_variance,
                clamp_negative_variance=use_fast_variance,
                batch_rank=1,
            )
            return jnp.asarray(out, dtype=result_dtype)

        return wrapped


GroupNormPlugin._PRIM.def_impl(group_norm)
