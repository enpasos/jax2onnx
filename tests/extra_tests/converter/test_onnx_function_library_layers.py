# tests/extra_tests/converter/test_onnx_function_library_layers.py

"""A class that only derives from a layer of a library is exported like this layer.

The exporter translates layers such as ``nnx.Linear`` as a whole. With
``@onnx_function``, a derived class becomes a function with the same operators. The
inputs of the model and the warnings do not change.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple
import warnings

import equinox as eqx
from flax import linen as nn, nnx
import jax
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import onnx_function, to_onnx

_X = np.linspace(-1, 1, 24, dtype=np.float32).reshape(2, 3, 4)
_KEY = jax.random.key(0)


class _Layer(NamedTuple):
    kind: type
    program: Callable[[Any], Callable[..., Any]]
    flag: str | None = None


def _nnx(*args: Any, **kwargs: Any) -> Callable[[Any], Callable[..., Any]]:
    def program(kind: Any) -> Callable[..., Any]:
        layer = kind(*args, **kwargs, rngs=nnx.Rngs(0))
        return lambda x, **flags: layer(x, **flags)

    return program


def _linen(*args: Any, **kwargs: Any) -> Callable[[Any], Callable[..., Any]]:
    def program(kind: Any) -> Callable[..., Any]:
        layer = kind(*args, **kwargs)
        variables = layer.init(_KEY, _X)
        return lambda x: layer.apply(variables, x, mutable=["batch_stats"])[0]

    return program


def _linen_dropout(kind: Any) -> Callable[..., Any]:
    layer = kind(0.5)
    return lambda x, deterministic: layer.apply(
        {}, x, deterministic, rngs={"dropout": _KEY}
    )


def _equinox_dropout(kind: Any) -> Callable[..., Any]:
    layer = kind(0.5)
    return lambda x, inference: layer(x, key=_KEY, inference=inference)


_LAYERS = [
    _Layer(nnx.Linear, _nnx(4, 2)),
    _Layer(nnx.LayerNorm, _nnx(4)),
    _Layer(nnx.BatchNorm, _nnx(4, use_running_average=True)),
    _Layer(nnx.Dropout, _nnx(0.5), "deterministic"),
    _Layer(nn.Dense, _linen(2)),
    _Layer(nn.BatchNorm, _linen(use_running_average=False)),
    _Layer(nn.Dropout, _linen_dropout, "deterministic"),
    _Layer(nn.SelfAttention, _linen(2)),
    _Layer(eqx.nn.LayerNorm, lambda kind: kind((2, 3, 4))),
    _Layer(eqx.nn.PReLU, lambda kind: kind()),
    _Layer(eqx.nn.Dropout, _equinox_dropout, "inference"),
]


def _export(layer: _Layer, kind: type) -> tuple[onnx.ModelProto, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flags = {layer.flag: True} if layer.flag else None
        model = to_onnx(layer.program(kind), [_X.shape], input_params=flags)
    changes = [entry for entry in caught if entry.category is FutureWarning]
    return model, [str(change.message) for change in changes]


def _operators(model: onnx.ModelProto) -> list[str]:
    nodes = [node for part in (model.graph, *model.functions) for node in part.node]
    functions = {function.name for function in model.functions}
    return sorted({node.op_type for node in nodes} - functions - {"Constant"})


def _run(model: onnx.ModelProto) -> Any:
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    values = [_X, np.asarray(True)]
    feeds = {i.name: value for i, value in zip(session.get_inputs(), values)}
    return session.run(None, feeds)[0]


@pytest.mark.parametrize(
    "layer", _LAYERS, ids=lambda layer: f"{layer.kind.__module__}.{layer.kind.__name__}"
)
def test_a_derived_class_is_exported_like_the_layer(layer: _Layer) -> None:
    plain, expected_warnings = _export(layer, type("Derived", (layer.kind,), {}))
    model, caught = _export(layer, onnx_function(type("Derived", (layer.kind,), {})))

    assert [function.name for function in model.functions] == ["Derived"]
    assert [value.name for value in model.graph.input] == [
        value.name for value in plain.graph.input
    ]
    assert len(model.graph.input) == (2 if layer.flag else 1)
    assert caught == expected_warnings
    assert _operators(model) == _operators(plain)
    np.testing.assert_allclose(_run(model), _run(plain), rtol=1e-6, atol=1e-6)
