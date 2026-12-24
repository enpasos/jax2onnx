# jax2onnx/plugins/flax/linen/rms_norm.py

from __future__ import annotations

import math
from typing import Any, Callable, ClassVar, Final, Sequence

import jax.numpy as jnp
from flax import linen as nn

from jax2onnx._compat.jax import Primitive
from jax2onnx.plugins._normalization_utils import RMS_NORM_ONNX_COMPONENTS
from jax2onnx.plugins.flax.linen.group_norm import _stage_linen_norm_operands
from jax2onnx.plugins.flax.nnx import rms_norm as nnx_rms_norm
from jax2onnx.plugins.flax.test_utils import linen_to_nnx
from jax2onnx.plugins.plugin_system import (
    construct_and_call,
    register_native_primitive,
    with_requested_dtype,
    with_rng_seed,
)
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec

EXPECT_RMS_NORM_GRAPH: Final = nnx_rms_norm.EXPECT_RMS_NORM_GRAPH


def _canonicalize_axes(ndim: int, axes: Sequence[int] | int) -> tuple[int, ...]:
    if isinstance(axes, int):
        axes = (axes,)
    out = []
    for axis in axes:
        axis = int(axis)
        if axis < 0:
            axis += ndim
        out.append(axis)
    return tuple(out)


@register_native_primitive(
    jaxpr_primitive="linen.rms_norm",
    jax_doc="https://flax-linen.readthedocs.io/en/latest/api_reference/flax.linen/layers.html#flax.linen.RMSNorm",
    onnx=RMS_NORM_ONNX_COMPONENTS,
    since="0.11.0",
    context="primitives.linen",
    component="rms_norm",
    testcases=[
        {
            "testcase": "rms_norm_basic",
            "callable": construct_and_call(
                linen_to_nnx,
                module_cls=nn.RMSNorm,
                input_shape=(1, 6),
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(2, 6)],
            "expected_output_shapes": [(2, 6)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_RMS_NORM_GRAPH,
        },
        {
            "testcase": "rms_norm_use_scale_false",
            "callable": construct_and_call(
                linen_to_nnx,
                module_cls=nn.RMSNorm,
                input_shape=(1, 6),
                use_scale=False,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(2, 6)],
            "expected_output_shapes": [(2, 6)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_RMS_NORM_GRAPH,
        },
        {
            "testcase": "rms_norm_4d_dynamic",
            "callable": construct_and_call(
                linen_to_nnx,
                module_cls=nn.RMSNorm,
                input_shape=(1, 4, 4, 3),
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 4, 4, 3)],
            "expected_output_shapes": [("B", 4, 4, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_RMS_NORM_GRAPH,
        },
    ],
)
class RMSNormPlugin(nnx_rms_norm.RMSNormPlugin):
    """IR-only plugin for flax.linen.RMSNorm → ONNX RMSNormalization."""

    _PRIM: ClassVar[Primitive] = Primitive("linen.rms_norm")
    _PRIM.multiple_results = False
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False
    _ORIGINAL_CALL: ClassVar[Callable[..., Any] | None] = None

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return [
            MonkeyPatchSpec(
                target="flax.linen.RMSNorm",
                attr="__call__",
                make_value=lambda orig: cls._make_patch(orig),
                delete_if_missing=False,
            ),
        ]

    @staticmethod
    def _make_patch(orig_fn: Callable[..., Any] | None) -> Callable[..., Any]:
        RMSNormPlugin._ORIGINAL_CALL = orig_fn
        prim = RMSNormPlugin._PRIM

        def call_orig(self: Any, x: Any, *, mask: Any | None = None) -> Any:
            if orig_fn is None:
                raise RuntimeError("flax.linen.RMSNorm.__call__ is not available.")
            return orig_fn(self, x, mask=mask)

        def patched(self: Any, x: Any, *, mask: Any | None = None) -> Any:
            if mask is not None:
                return call_orig(self, x, mask=mask)
            if getattr(self, "axis_name", None) is not None:
                return call_orig(self, x, mask=mask)
            if getattr(self, "axis_index_groups", None) is not None:
                return call_orig(self, x, mask=mask)
            if not getattr(self, "use_fast_variance", True):
                return call_orig(self, x, mask=mask)

            scope = getattr(self, "scope", None)
            if scope is None or not hasattr(scope, "variables"):
                return call_orig(self, x, mask=mask)
            variables = scope.variables()
            params = variables.get("params", {})

            reduction_axes = getattr(self, "reduction_axes", -1)
            feature_axes = getattr(self, "feature_axes", -1)
            red_axes = _canonicalize_axes(x.ndim, reduction_axes)
            feat_axes = _canonicalize_axes(x.ndim, feature_axes)
            if tuple(sorted(red_axes)) != tuple(sorted(feat_axes)):
                return call_orig(self, x, mask=mask)

            axis0 = min(red_axes)
            expected_axes = tuple(range(axis0, x.ndim))
            if tuple(sorted(red_axes)) != expected_axes:
                return call_orig(self, x, mask=mask)

            tail_shape = tuple(x.shape[a] for a in red_axes)
            use_scale = bool(getattr(self, "use_scale", True))
            scale_param = params.get("scale") if use_scale else None
            if use_scale and scale_param is None:
                return call_orig(self, x, mask=mask)
            channels = math.prod(int(dim) for dim in tail_shape)
            staged = _stage_linen_norm_operands(
                x,
                scale_param,
                None,
                channels=channels,
                dtype=getattr(self, "dtype", None),
                use_scale=use_scale,
                use_bias=False,
                force_float32_reductions=bool(
                    getattr(self, "force_float32_reductions", True)
                ),
            )
            if staged is None:
                return call_orig(self, x, mask=mask)
            x_stats, base_scale, _, result_dtype = staged

            eps = float(getattr(self, "epsilon", 1e-5))
            needs_flatten = (axis0 != x_stats.ndim - 1) or (len(red_axes) > 1)
            if needs_flatten:
                orig_shape = x_stats.shape
                x_flat = jnp.reshape(x_stats, (*orig_shape[:axis0], -1))
                scale_vec = jnp.reshape(base_scale, (-1,))
                y_flat = prim.bind(
                    x_flat,
                    scale_vec,
                    epsilon=eps,
                    axis=x_flat.ndim - 1,
                )
                return jnp.asarray(jnp.reshape(y_flat, orig_shape), dtype=result_dtype)

            out = prim.bind(
                x_stats,
                base_scale,
                epsilon=eps,
                axis=axis0,
            )
            return jnp.asarray(out, dtype=result_dtype)

        return patched


@RMSNormPlugin._PRIM.def_impl
def _impl_rms_norm(x: Any, scale: Any, *, epsilon: float, axis: int) -> Any:
    return nnx_rms_norm._impl_rms_norm(
        x,
        scale,
        epsilon=epsilon,
        axis=axis,
    )
