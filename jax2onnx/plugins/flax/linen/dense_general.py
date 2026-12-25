# jax2onnx/plugins/flax/linen/dense_general.py

from __future__ import annotations

from typing import Any, Callable, ClassVar, Final, Sequence
import numpy as np
import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.linen import linear as linen_linear

from jax2onnx._compat.jax import Primitive, ShapedArray
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.flax.nnx import linear_general as nnx_linear_general
from jax2onnx.plugins.flax.test_utils import linen_to_nnx
from jax2onnx.plugins.plugin_system import (
    construct_and_call,
    register_native_primitive,
    with_requested_dtype,
    with_rng_seed,
)

EXPECT_GEMM_ONLY: Final = nnx_linear_general.EXPECT_GEMM_ONLY
EXPECT_RGR: Final = nnx_linear_general.EXPECT_RGR
EXPECT_DYNAMIC_RGR: Final = nnx_linear_general.EXPECT_DYNAMIC_RGR


def _expect_linen_rgr(*, dynamic: bool = False) -> Callable[[Any], bool]:
    float32_check = EXPECT_DYNAMIC_RGR if dynamic else EXPECT_RGR
    float64_check = EG(
        [
            (
                "Reshape -> Gemm -> Reshape",
                {"counts": {"Gemm": 1, "Cast": 2, "Transpose": 0}},
            ),
            "Cast -> Gemm",
            *(["Shape -> Slice -> Concat -> Reshape"] if dynamic else []),
        ],
        no_unused_inputs=True,
    )
    return _check_by_input_dtype(float32_check, float64_check)


def _expect_linen_gemm_reshape() -> Callable[[Any], bool]:
    """Rank-2 inputs feed Gemm directly; only its result is reshaped."""

    def graph_check(
        cast_count: int, reshape_count: int, *extra: str
    ) -> Callable[[Any], bool]:
        counts = {"Gemm": 1, "Reshape": reshape_count, "Cast": cast_count}
        return EG(
            [("Gemm -> Reshape:3x8x32", {"counts": counts}), *extra],
            no_unused_inputs=True,
        )

    # Flax converts single-precision parameters before the layer uses them.
    return _check_by_input_dtype(
        graph_check(0, 1), graph_check(2, 3, "Cast -> Reshape -> Gemm")
    )


def _check_by_input_dtype(
    float32_check: Callable[[Any], bool], float64_check: Callable[[Any], bool]
) -> Callable[[Any], bool]:
    def check(model: Any) -> bool:
        if len(model.graph.input) != 1:
            return False
        elem_type = model.graph.input[0].type.tensor_type.elem_type
        check_graph = {1: float32_check, 11: float64_check}.get(elem_type)
        return check_graph(model) if check_graph is not None else False

    return check


def _is_trailing_axes(axis: Sequence[int], ndim: int) -> bool:
    if not axis:
        return False
    return tuple(axis) == tuple(range(ndim - len(axis), ndim))


@register_native_primitive(
    jaxpr_primitive="linen.dense_general",
    jax_doc="https://flax.readthedocs.io/en/latest/api_reference/flax.linen/layers.html#flax.linen.DenseGeneral",
    onnx=[
        {"component": "Gemm", "doc": "https://onnx.ai/onnx/operators/onnx__Gemm.html"},
        {
            "component": "Reshape",
            "doc": "https://onnx.ai/onnx/operators/onnx__Reshape.html",
        },
        {
            "component": "Shape",
            "doc": "https://onnx.ai/onnx/operators/onnx__Shape.html",
        },
        {
            "component": "Slice",
            "doc": "https://onnx.ai/onnx/operators/onnx__Slice.html",
        },
        {
            "component": "Concat",
            "doc": "https://onnx.ai/onnx/operators/onnx__Concat.html",
        },
        {
            "component": "Cast",
            "doc": "https://onnx.ai/onnx/operators/onnx__Cast.html",
        },
    ],
    since="0.11.0",
    context="primitives.linen",
    component="dense_general",
    testcases=[
        {
            "testcase": "dense_general_basic",
            "callable": construct_and_call(
                linen_to_nnx,
                module_cls=nn.DenseGeneral,
                input_shape=(1, 32),
                features=64,
                axis=-1,
                dtype=with_requested_dtype(),
                kernel_init=nn.initializers.ones,
                bias_init=nn.initializers.zeros,
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 32)],
            "expected_output_shapes": [("B", 64)],
            "post_check_onnx_graph": EXPECT_GEMM_ONLY,
        },
        {
            "testcase": "dense_general_multi_out",
            "callable": construct_and_call(
                linen_to_nnx,
                module_cls=nn.DenseGeneral,
                input_shape=(1, 256),
                features=(8, 32),
                axis=-1,
                dtype=with_requested_dtype(),
                kernel_init=nn.initializers.ones,
                bias_init=nn.initializers.zeros,
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(2, 4, 256)],
            "expected_output_shapes": [(2, 4, 8, 32)],
            "post_check_onnx_graph": _expect_linen_rgr(),
        },
        {
            "testcase": "dense_general_rank2_input_multi_out",
            "callable": construct_and_call(
                linen_to_nnx,
                module_cls=nn.DenseGeneral,
                input_shape=(1, 256),
                features=(8, 32),
                axis=-1,
                dtype=with_requested_dtype(),
                bias_init=nn.initializers.normal(stddev=1.0),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(3, 256)],
            "expected_output_shapes": [(3, 8, 32)],
            "post_check_onnx_graph": _expect_linen_gemm_reshape(),
        },
        {
            "testcase": "dense_general_contract_last_two",
            "callable": construct_and_call(
                linen_to_nnx,
                module_cls=nn.DenseGeneral,
                input_shape=(1, 4, 8, 32),
                features=256,
                axis=(-2, -1),
                dtype=with_requested_dtype(),
                kernel_init=nn.initializers.ones,
                bias_init=nn.initializers.zeros,
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(2, 4, 8, 32)],
            "expected_output_shapes": [(2, 4, 256)],
            "post_check_onnx_graph": _expect_linen_rgr(),
        },
        {
            "testcase": "dense_general_dynamic_batch",
            "callable": construct_and_call(
                linen_to_nnx,
                module_cls=nn.DenseGeneral,
                input_shape=(1, 10, 128),
                features=64,
                axis=-1,
                dtype=with_requested_dtype(),
                kernel_init=nn.initializers.ones,
                bias_init=nn.initializers.zeros,
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 10, 128)],
            "expected_output_shapes": [("B", 10, 64)],
            "run_only_dynamic": True,
            "post_check_onnx_graph": _expect_linen_rgr(dynamic=True),
        },
        {
            "testcase": "dense_general_no_bias",
            "callable": construct_and_call(
                linen_to_nnx,
                module_cls=nn.DenseGeneral,
                input_shape=(1, 32),
                features=64,
                axis=-1,
                use_bias=False,
                dtype=with_requested_dtype(),
                kernel_init=nn.initializers.ones,
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(3, 32)],
            "expected_output_shapes": [(3, 64)],
            "post_check_onnx_graph": EXPECT_GEMM_ONLY,
        },
    ],
)
class DenseGeneralPlugin(nnx_linear_general.LinearGeneralPlugin):
    """IR-only plugin for flax.linen.DenseGeneral → ONNX Gemm/Reshape."""

    _PRIM: ClassVar[Primitive] = Primitive("linen.dense_general")
    _PRIM.multiple_results = False
    _ORIGINAL_CALL: ClassVar[Callable[..., Any] | None] = None
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        x: Any, kernel: Any, bias: Any, *, dimension_numbers: Any
    ) -> ShapedArray:
        del bias
        ((lhs_contract, rhs_contract), (lhs_batch, rhs_batch)) = dimension_numbers
        lhs_contract = tuple(lhs_contract)
        rhs_contract = tuple(rhs_contract)
        lhs_batch = tuple(lhs_batch)
        rhs_batch = tuple(rhs_batch)

        lhs_other = [
            i for i in range(x.ndim) if i not in lhs_contract and i not in lhs_batch
        ]
        rhs_other = [
            i
            for i in range(kernel.ndim)
            if i not in rhs_contract and i not in rhs_batch
        ]
        out_shape = tuple(x.shape[i] for i in lhs_batch)
        out_shape += tuple(x.shape[i] for i in lhs_other)
        out_shape += tuple(kernel.shape[i] for i in rhs_other)
        return ShapedArray(out_shape, x.dtype)

    @staticmethod
    def _make_patch(orig_fn: Callable[..., Any] | None) -> Callable[..., Any]:
        DenseGeneralPlugin._ORIGINAL_CALL = orig_fn
        prim = DenseGeneralPlugin._PRIM

        def call_orig(self: Any, inputs: Any) -> Any:
            if orig_fn is None:
                raise RuntimeError("flax.linen.DenseGeneral.__call__ is not available.")
            return orig_fn(self, inputs)

        def patched(self: Any, inputs: Any) -> Any:
            scope = getattr(self, "scope", None)
            if scope is None or not hasattr(scope, "variables"):
                return call_orig(self, inputs)

            variables = scope.variables()
            params = variables.get("params", {})
            kernel = params.get("kernel")
            if kernel is None:
                return call_orig(self, inputs)

            if getattr(self, "dot_general_cls", None) is not None:
                return call_orig(self, inputs)
            if getattr(self, "dot_general", None) is not None:
                return call_orig(self, inputs)

            features = linen_linear._canonicalize_tuple(self.features)
            axis = linen_linear._canonicalize_tuple(self.axis)
            batch_dims = linen_linear._canonicalize_tuple(self.batch_dims)
            if batch_dims:
                max_dim = int(np.max(batch_dims))
                if set(batch_dims) != set(range(max_dim + 1)):
                    return call_orig(self, inputs)

            ndim = inputs.ndim
            axis = linen_linear._normalize_axes(axis, ndim)
            batch_dims = linen_linear._normalize_axes(batch_dims, ndim)
            if batch_dims:
                return call_orig(self, inputs)
            if not _is_trailing_axes(axis, ndim):
                return call_orig(self, inputs)

            use_bias = bool(getattr(self, "use_bias", True))
            bias = params.get("bias") if use_bias else None
            inputs, kernel, bias = self.promote_dtype(
                inputs, kernel, bias, dtype=self.dtype
            )
            if bias is None:
                bias = jnp.zeros(features, dtype=inputs.dtype)

            rhs_contract = tuple(range(len(axis)))
            dn = ((axis, rhs_contract), ((), ()))
            return prim.bind(inputs, kernel, bias, dimension_numbers=dn)

        return patched

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return [
            AssignSpec(
                "flax.linen",
                "dense_general_p",
                cls._PRIM,
                delete_if_missing=True,
            ),
            MonkeyPatchSpec(
                target="flax.linen.DenseGeneral",
                attr="__call__",
                make_value=lambda orig: cls._make_patch(orig),
                delete_if_missing=False,
            ),
        ]

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if not cls._ABSTRACT_EVAL_BOUND:
            cls._PRIM.def_abstract_eval(
                lambda x, kernel, bias, dimension_numbers=None: cls.abstract_eval(
                    x, kernel, bias, dimension_numbers=dimension_numbers
                )
            )
            cls._ABSTRACT_EVAL_BOUND = True


@DenseGeneralPlugin._PRIM.def_impl
def _impl(x: Any, kernel: Any, bias: Any, *, dimension_numbers: Any) -> Any:
    y = jax.lax.dot_general(x, kernel, dimension_numbers=dimension_numbers)
    if bias is not None:
        y = y + bias
    return y
