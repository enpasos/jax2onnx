# jax2onnx/plugins/jax/nn/squareplus.py

from __future__ import annotations

from typing import Any, Callable, ClassVar, Final

import jax
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    Primitive,
    ShapedArray,
    batching,
)
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.numpy._common import abstract_eval_via_jax
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax._batching_utils import broadcast_batcher_compat
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._formulas import squareplus
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_SQUAREPLUS_PRIM: Final[Primitive] = Primitive("jax.nn.squareplus")
_SQUAREPLUS_PRIM.multiple_results = False
_JAX_SQUAREPLUS_ORIG: Final = jax.nn.squareplus


@register_native_primitive(
    jaxpr_primitive=_SQUAREPLUS_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.nn.squareplus.html",
    onnx=[
        {"component": "Mul", "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html"},
        {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
        {
            "component": "Sqrt",
            "doc": "https://onnx.ai/onnx/operators/onnx__Sqrt.html",
        },
        {"component": "Div", "doc": "https://onnx.ai/onnx/operators/onnx__Div.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.12.1",
    context="primitives.nn",
    component="squareplus",
    testcases=[
        {
            "testcase": "jaxnn_squareplus_default_b",
            "callable": lambda x: jax.nn.squareplus(x),
            "input_shapes": [(2, 5)],
            "post_check_onnx_graph": EG(
                [
                    "Mul:2x5 -> Add:2x5 -> Sqrt:2x5 -> Add:2x5 -> Div:2x5"
                    " -> Where:2x5 -> Mul:2x5"
                ],
                no_unused_inputs=True,
            ),
        },
        {
            # x + sqrt(x * x + b) would lose most digits here.
            "testcase": "jaxnn_squareplus_of_negative_numbers",
            "callable": lambda x: jax.nn.squareplus(x),
            "input_values": [np.array([-np.inf, -5000, -100, -0.0], np.float32)],
        },
        {
            "testcase": "jaxnn_squareplus_broadcast_b",
            "callable": lambda x, b: jax.nn.squareplus(x, b=b),
            # ``b`` must not be negative: from JAX 0.12.1 a negative ``b``
            # gives NaN for every ``x``, before only where ``x * x + b < 0``.
            "input_values": [
                np.linspace(-3.0, 3.0, 10, dtype=np.float32).reshape(2, 5),
                np.asarray([[0.5, 1.0, 2.0, 4.0, 8.0]], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(
                [
                    "Mul:2x5 -> Add:2x5 -> Sqrt:2x5 -> Add:2x5 -> Div:2x5"
                    " -> Where:2x5 -> Mul:2x5"
                ],
                no_unused_inputs=True,
            ),
        },
    ],
)
class SquareplusPlugin(PrimitiveLeafPlugin):
    """Lower ``jax.nn.squareplus`` via ONNX elementwise ops."""

    _PRIM: ClassVar[Primitive] = _SQUAREPLUS_PRIM
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        x: AbstractValue,
        b: AbstractValue,
    ) -> ShapedArray:
        return abstract_eval_via_jax(
            lambda value, bend: _JAX_SQUAREPLUS_ORIG(value, b=bend), x, b
        )

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, squareplus)

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if not cls._ABSTRACT_EVAL_BOUND:
            cls._PRIM.def_abstract_eval(cls.abstract_eval)
            cls._ABSTRACT_EVAL_BOUND = True

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        def _make_value(
            orig: Callable[..., ArrayLike] | None,
        ) -> Callable[..., ArrayLike]:
            if orig is None:
                raise RuntimeError("Original jax.nn.squareplus not found")

            def _patched(x: ArrayLike, b: ArrayLike = 4) -> ArrayLike:
                x_arr = jnp.asarray(x)
                if not jnp.issubdtype(x_arr.dtype, jnp.floating):
                    return orig(x, b=b)
                b_arr = jnp.asarray(b, dtype=x_arr.dtype)
                return cls._PRIM.bind(x_arr, b_arr)

            return _patched

        return [
            AssignSpec("jax.nn", "squareplus_p", cls._PRIM, delete_if_missing=True),
            MonkeyPatchSpec(
                target="jax.nn",
                attr="squareplus",
                make_value=_make_value,
                delete_if_missing=False,
            ),
        ]


@SquareplusPlugin._PRIM.def_impl
def _squareplus_impl(x: ArrayLike, b: ArrayLike) -> ArrayLike:
    return _JAX_SQUAREPLUS_ORIG(x, b=b)


def _squareplus_batch_rule(
    batched_args: tuple[Any, ...], batch_dims: tuple[Any, ...], **params: Any
) -> Any:
    return broadcast_batcher_compat(
        SquareplusPlugin._PRIM,
        batched_args,
        batch_dims,
        **params,
    )


batching.primitive_batchers[SquareplusPlugin._PRIM] = _squareplus_batch_rule
