# jax2onnx/plugins/equinox/eqx/nn/recurrent.py

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar, Final

import equinox as eqx
import jax
from jax.core import ShapedArray
from jax.extend.core import Primitive

from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    construct_and_call,
    register_native_primitive,
    with_prng_key,
)

_RECURRENT_ONNX: Final[list[dict[str, str]]] = [
    {"component": "Gemm", "doc": "https://onnx.ai/onnx/operators/onnx__Gemm.html"},
    {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
    {"component": "Mul", "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html"},
    {
        "component": "Sigmoid",
        "doc": "https://onnx.ai/onnx/operators/onnx__Sigmoid.html",
    },
    {"component": "Tanh", "doc": "https://onnx.ai/onnx/operators/onnx__Tanh.html"},
]


def _gru_step(*, key: jax.Array) -> Callable[..., jax.Array]:
    cell = eqx.nn.GRUCell(input_size=3, hidden_size=4, key=key)
    return lambda h, x: cell(x, h)


def _lstm_step(*, key: jax.Array) -> Callable[..., tuple[jax.Array, jax.Array]]:
    cell = eqx.nn.LSTMCell(input_size=3, hidden_size=4, key=key)
    return lambda h, c, x: cell(x, (h, c))


@register_native_primitive(
    jaxpr_primitive="eqx.nn.gru_cell",
    jax_doc="https://docs.kidger.site/equinox/api/nn/rnn/#equinox.nn.GRUCell",
    onnx=_RECURRENT_ONNX,
    since="0.12.2",
    context="primitives.eqx",
    component="gru_cell",
    testcases=[
        {
            "testcase": "eqx_gru_cell_basic",
            "callable": construct_and_call(_gru_step, key=with_prng_key(0)),
            "input_shapes": [(4,), (3,)],
            "expected_output_shapes": [(4,)],
            "run_only_f32_variant": True,
        },
    ],
)
class GRUCellPlugin(PrimitiveLeafPlugin):
    """IR-only support marker for ``equinox.nn.GRUCell`` via JAX ops."""

    _PRIM: ClassVar[Primitive] = Primitive("eqx.nn.gru_cell")
    _PRIM.multiple_results = False
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(x: ShapedArray, *args: object, **kwargs: object) -> ShapedArray:
        del args, kwargs
        return ShapedArray(x.shape, x.dtype)

    def lower(self, ctx: object, eqn: object) -> None:
        raise NotImplementedError(
            "GRUCell primitive should not reach lowering; it is inlined."
        )


@register_native_primitive(
    jaxpr_primitive="eqx.nn.lstm_cell",
    jax_doc="https://docs.kidger.site/equinox/api/nn/rnn/#equinox.nn.LSTMCell",
    onnx=_RECURRENT_ONNX,
    since="0.12.2",
    context="primitives.eqx",
    component="lstm_cell",
    testcases=[
        {
            "testcase": "eqx_lstm_cell_basic",
            "callable": construct_and_call(_lstm_step, key=with_prng_key(1)),
            "input_shapes": [(4,), (4,), (3,)],
            "expected_output_shapes": [(4,), (4,)],
            "run_only_f32_variant": True,
        },
    ],
)
class LSTMCellPlugin(PrimitiveLeafPlugin):
    """IR-only support marker for ``equinox.nn.LSTMCell`` via JAX ops."""

    _PRIM: ClassVar[Primitive] = Primitive("eqx.nn.lstm_cell")
    _PRIM.multiple_results = False
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(x: ShapedArray, *args: object, **kwargs: object) -> ShapedArray:
        del args, kwargs
        return ShapedArray(x.shape, x.dtype)

    def lower(self, ctx: object, eqn: object) -> None:
        raise NotImplementedError(
            "LSTMCell primitive should not reach lowering; it is inlined."
        )
