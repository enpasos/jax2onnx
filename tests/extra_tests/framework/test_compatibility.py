# tests/extra_tests/framework/test_compatibility.py

"""What stays the same in every 1.x release; see docs/about/compatibility.md.

A change that makes one of these tests fail breaks programs of users. It has to
wait for the next major version.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import inspect
from typing import Any, NamedTuple

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

import jax2onnx
from jax2onnx import StateInput, onnx_function, to_onnx

_REQUIRED = inspect.Parameter.empty
_POSITIONAL: dict[str, list[tuple[str, Any]]] = {
    "to_onnx": [
        ("fn", _REQUIRED),
        ("inputs", _REQUIRED),
        ("input_params", None),
        ("model_name", "jax_model"),
        ("opset", 23),
    ],
    "onnx_function": [("target", None)],
    "allclose": [
        ("fn", _REQUIRED),
        ("onnx_model_path", _REQUIRED),
        ("inputs", _REQUIRED),
        ("input_params", None),
        ("rtol", 1e-3),
        ("atol", 1e-5),
    ],
    "allclose_onnxruntime_web": [
        ("onnx_model_path", _REQUIRED),
        ("inputs", _REQUIRED),
        ("input_params", None),
        ("rtol", 1e-3),
        ("atol", 1e-5),
    ],
    "StateInput": [("array", _REQUIRED), ("name", _REQUIRED)],
}
_KEYWORDS: dict[str, dict[str, Any]] = {
    "to_onnx": {
        "record_primitive_calls_file": None,
        "return_mode": "proto",
        "output_path": None,
        "inputs_as_nchw": None,
        "outputs_as_nchw": None,
        "input_names": None,
        "output_names": None,
        "export_mode": "standard",
        "normalization_mode": "auto",
        "prng_mode": "threefry",
        "state": None,
        "allow_unused_state": False,
    },
    "onnx_function": {"unique": False, "namespace": None, "name": None, "type": None},
    "allclose": {
        "inputs_as_nchw": None,
        "outputs_as_nchw": None,
        "runtime": "cpu",
        "optimize": False,
    },
    "allclose_onnxruntime_web": {
        "inputs_as_nchw": None,
        "node_command": "node",
        "runner": None,
        "npm_directory": None,
    },
    "StateInput": {"overridable": True, "allow_layout_change": False},
}


def test_public_names() -> None:
    errors = {"StateCaptureError", "UnfaithfulExportError"}
    assert set(_POSITIONAL) | errors <= set(jax2onnx.__all__)
    assert issubclass(jax2onnx.UnfaithfulExportError, NotImplementedError)
    assert issubclass(jax2onnx.StateCaptureError, ValueError)


@pytest.mark.parametrize("name", _POSITIONAL)
def test_parameters(name: str) -> None:
    parameters = inspect.signature(getattr(jax2onnx, name)).parameters
    positional = [
        (parameter.name, parameter.default)
        for parameter in parameters.values()
        if parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    known = _POSITIONAL[name]
    assert positional[: len(known)] == known
    for keyword, default in _KEYWORDS[name].items():
        assert parameters[keyword].default == default, keyword
    # Existing calls do not pass what a later release adds.
    added = set(parameters) - {key for key, _ in known} - set(_KEYWORDS[name])
    for parameter in added:
        variadic = parameters[parameter].kind is inspect.Parameter.VAR_KEYWORD
        assert variadic or parameters[parameter].default is not _REQUIRED, parameter


@jax.tree_util.register_dataclass
@dataclass
class _Statistics:
    mean: jax.Array
    count: jax.Array


class _Pair(NamedTuple):
    left: jax.Array
    right: jax.Array


class _Model(nnx.Module):
    def __init__(self) -> None:
        self.linear = nnx.Linear(3, 2, rngs=nnx.Rngs(0))

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.linear(x)


@onnx_function
def _scaled(x: jax.Array) -> jax.Array:
    return jnp.sin(x) * 2


def _interface(values: Any) -> list[tuple[str, str, tuple[Any, ...]]]:
    found = []
    for value in values:
        tensor = value.type.tensor_type
        dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type).name
        shape = [dim.dim_param or dim.dim_value for dim in tensor.shape.dim]
        found.append((value.name, dtype, tuple(shape)))
    return found


_X = ("B", 3)
_IN = [("in_0", "float32", _X)]
_HALF = jax.ShapeDtypeStruct((2,), np.float16)
_INTEGER = jax.ShapeDtypeStruct((), np.int32)


@pytest.mark.parametrize(
    "program, specs, options, inputs, outputs",
    [
        (jnp.sin, [_X], {}, _IN, [("out_0", "float32", _X)]),
        (
            lambda x, y: (x + y, jnp.sum(x, axis=1)),
            [_X, _X],
            {},
            [*_IN, ("in_1", "float32", _X)],
            [("out_0", "float32", _X), ("out_1", "float32", ("B",))],
        ),
        (
            lambda x: {"std": x + 1, "mean": x},
            [_X],
            {},
            _IN,
            [("mean", "float32", _X), ("std", "float32", _X)],
        ),
        (
            lambda x: _Statistics(x, jnp.argmax(x, axis=1)),
            [_X],
            {},
            _IN,
            [("mean", "float32", _X), ("count", "int32", ("B",))],
        ),
        (
            lambda x: _Pair(x, x),
            [_X],
            {},
            _IN,
            [("left", "float32", _X), ("right", "float32", _X)],
        ),
        (
            lambda tree, n: (tree["a"] * n, [tree["b"][0], {"c": n}]),
            [{"a": _HALF, "b": [_HALF]}, _INTEGER],
            {},
            [
                ("in_0.a", "float16", (2,)),
                ("in_0.b.0", "float16", (2,)),
                ("in_1", "int32", ()),
            ],
            [
                ("out_0", "float16", (2,)),
                ("out_1.0", "float16", (2,)),
                ("out_1.1.c", "int32", ()),
            ],
        ),
        (
            lambda tree, x: (x, tree["a"]),
            [{"a": _HALF}, _X],
            {"input_names": ["params", "x"], "output_names": ["y", "same"]},
            [("params.a", "float16", (2,)), ("x", "float32", _X)],
            [("y", "float32", _X), ("same", "float16", (2,))],
        ),
        (
            lambda x: x * 2,
            [("B", 8, 6, 3)],
            {"inputs_as_nchw": [0], "outputs_as_nchw": [0]},
            [("in_0_nchw", "float32", ("B", 3, 8, 6))],
            [("out_0", "float32", ("B", 3, 8, 6))],
        ),
        (lambda x: _scaled(x), [_X], {}, _IN, [("out_0", "float32", _X)]),
        (_Model(), [_X], {}, _IN, [("out_0", "float32", ("B", 2))]),
    ],
    ids=[
        "one",
        "tuple",
        "dictionary",
        "dataclass",
        "named tuple",
        "nested",
        "given names",
        "nchw",
        "function",
        "module",
    ],
)
def test_interface_of_the_model(
    program: Callable[..., Any],
    specs: list[Any],
    options: dict[str, Any],
    inputs: list[Any],
    outputs: list[Any],
) -> None:
    model = to_onnx(program, specs, **options)
    assert _interface(model.graph.input) == inputs
    assert _interface(model.graph.output) == outputs
    assert model.graph.name == "jax_model"
    # Every operator is part of ONNX or of the model.
    assert model.opset_import[0].domain == "" and model.opset_import[0].version == 23
    own = {(function.domain, function.name) for function in model.functions}
    for graph in (model.graph, *model.functions):
        for node in graph.node:
            assert node.domain == "" or (node.domain, node.op_type) in own


def test_declared_state_is_a_named_input() -> None:
    model = _Model()
    exported = to_onnx(
        model, [_X], state=[StateInput(model.linear.kernel[...], "kernel")]
    )
    assert _interface(exported.graph.input) == [*_IN, ("kernel", "float32", (3, 2))]
    assert "kernel" in {tensor.name for tensor in exported.graph.initializer}
