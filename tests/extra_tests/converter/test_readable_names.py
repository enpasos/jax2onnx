# tests/extra_tests/converter/test_readable_names.py

"""Nodes, weights and values carry the names that the program gives them."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
import importlib
from pathlib import Path
import re
from types import ModuleType, SimpleNamespace
from typing import Any

import equinox as eqx
from flax import linen, nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
import pytest

from jax2onnx import StateInput, onnx_function, to_onnx


class _Block(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.norm = nnx.LayerNorm(4, rngs=rngs)
        self.linear = nnx.Linear(4, 4, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + jnp.tanh(self.linear(self.norm(x)))


class _Net(nnx.Module):
    def __init__(self) -> None:
        rngs = nnx.Rngs(0)
        self.blocks = nnx.List([_Block(rngs) for _ in range(2)])
        self.head = nnx.Linear(4, 2, rngs=rngs)
        self.scale = nnx.Param(jnp.asarray([2.0, 3.0]))
        self._table = np.arange(8, dtype=np.float32).reshape(4, 2)

    def __call__(self, x: jax.Array) -> jax.Array:
        for block in self.blocks:
            x = block(x)
        with jax.named_scope("output"):
            y = self.head(x) * self.scale[...]
        return checkpoint_name(y, "logits") + x @ self._table


_Function = onnx_function(type("_Function", (_Block,), {}))


class _Dense(linen.Module):
    @linen.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return linen.Dense(2, name="head")(linen.relu(linen.Dense(3)(x)))


def _weights(model: onnx.ModelProto) -> list[str]:
    return [tensor.name for tensor in model.graph.initializer]


def _nodes(model: onnx.ModelProto) -> list[str]:
    return [node.name for node in model.graph.node]


def test_flax_nnx() -> None:
    model = to_onnx(_Net(), [("B", 4)])
    assert {
        "blocks.0.norm.scale",
        "blocks.0.linear.kernel",
        "blocks.1.linear.bias",
        "head.kernel",
        "scale",
    } <= set(_weights(model))
    nodes = _nodes(model)
    assert "blocks.0/linear/Gemm_0" in nodes and "blocks.1/linear/Gemm_0" in nodes
    assert "blocks.1/Tanh_0" in nodes and "output/head/Gemm_0" in nodes
    assert "logits" in {name for node in model.graph.node for name in node.output}


def test_flax_linen() -> None:
    module = _Dense()
    variables = module.init(jax.random.key(0), jnp.ones((1, 4)))
    model = to_onnx(lambda x: module.apply(variables, x), [("B", 4)])
    assert _nodes(model) == [
        "_Dense/Dense_0/Gemm_0",
        "_Dense/Relu_0",
        "_Dense/head/Gemm_0",
    ]
    assert _weights(model)[0] == "variables.params.Dense_0.kernel"
    assert _weights(to_onnx(module.bind(variables), [("B", 4)])) == [
        "params.Dense_0.kernel",
        "params.Dense_0.bias",
        "params.head.kernel",
        "params.head.bias",
    ]


def test_equinox() -> None:
    mlp = eqx.nn.MLP(4, 2, 3, depth=1, key=jax.random.key(0))
    model = to_onnx(jax.vmap(mlp), [("B", 4)])
    assert _weights(model)[:3] == [
        "layers.0.weight",
        "layers.0.bias",
        "layers.1.weight",
    ]
    assert "layers.1/Gemm_0" in _nodes(model)


@onnx_function
class _Layers(eqx.Module):
    layers: list[eqx.nn.Linear]

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.layers[1](self.layers[0](x))


class _Head(eqx.Module):
    body: _Layers
    head: eqx.nn.Linear

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.head(self.body(x))


def test_declared_state_keeps_the_names_of_nodes_and_functions() -> None:
    first, second, third = (
        eqx.nn.Linear(4, 4, key=key) for key in jax.random.split(jax.random.key(0), 3)
    )
    program = _Head(_Layers([first, second]), third)
    state = [
        StateInput(array, f"array_{index}")
        for index, array in enumerate(jax.tree.leaves(program))
    ]
    plain, stateful = (to_onnx(program, [(4,)], state=x) for x in (None, state))
    assert {"body", "head/Gemm_0"} <= set(_nodes(plain))
    assert _nodes(stateful) == _nodes(plain)
    [function], [same] = plain.functions, stateful.functions
    assert "layers.1/Gemm_0" in [node.name for node in function.node]
    assert [node.name for node in same.node if node.op_type == "Gemm"] == [
        node.name for node in function.node if node.op_type == "Gemm"
    ]


@onnx_function
def _halves(x: jax.Array) -> dict[str, jax.Array]:
    return {"left": x[:2], "right": x[2:]}


@onnx_function
def _shift(x: jax.Array, by: jax.Array) -> jax.Array:
    return x + by


def test_calls_of_functions_name_their_results() -> None:
    weights = {"decoder": {"offset": jnp.arange(2.0)}}

    def program(x: jax.Array) -> jax.Array:
        with jax.named_scope("encoder"):
            first, second = _halves(x), _halves(x + 1)
        y = _shift(first["right"], weights["decoder"]["offset"])
        return y * second["left"]

    model = to_onnx(program, [(4,)])
    calls = {n.name: list(n.output) for n in model.graph.node if n.domain}
    assert calls == {
        "encoder/_halves": ["encoder/_halves/left", "encoder/_halves/right"],
        "encoder/_halves_1": ["encoder/_halves_1/left", "encoder/_halves_1/right"],
        "weights.decoder/_shift": ["weights.decoder/_shift/out_0"],
    }


@onnx_function
class _LinenLayer(linen.Module):
    @linen.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return x + linen.Dense(4)(x)


class _LinenModel(linen.Module):
    def setup(self) -> None:
        self.first = _LinenLayer()
        self.gain = self.param("gain", lambda _: jnp.arange(4.0))

    @onnx_function
    def encode(self, x: jax.Array) -> jax.Array:
        return self.first(x) * self.gain

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.encode(x)


def test_functions_of_linen_modules_have_relative_names() -> None:
    module = _LinenModel()
    variables = module.init(jax.random.key(0), jnp.ones(4))
    model = to_onnx(lambda x: 2 * module.apply(variables, x), [("B", 4)])
    [encode, layer] = model.functions
    assert "_LinenModel" in _nodes(model)
    assert "first" in [node.name for node in encode.node]
    assert "Dense_0/Gemm_0" in [node.name for node in layer.node]
    names = {
        name for function in model.functions for n in function.node for name in n.output
    }
    assert {"gain", "Dense_0.kernel", "Dense_0.bias"} <= names


def test_weights_in_containers_and_closures() -> None:
    params = {"w": jnp.eye(4), "layers": [jnp.arange(4.0)]}

    def apply(weights: Any, x: jax.Array) -> jax.Array:
        return x @ weights["w"] + weights["layers"][0]

    assert _weights(to_onnx(lambda x: apply(params, x), [("B", 4)]))[:2] == [
        "params.w",
        "params.layers.0",
    ]
    bound = jax.tree_util.Partial(apply, params)
    assert _weights(to_onnx(bound, [("B", 4)]))[0].endswith("w")


class _Agent:
    """A plain Python object that holds a model."""

    __slots__ = ("_policy", "options")

    def __init__(self) -> None:
        self._policy = nnx.Linear(4, 2, rngs=nnx.Rngs(0))
        self.options = SimpleNamespace(bias=np.arange(2, dtype=np.float32))

    def act(self, x: jax.Array) -> jax.Array:
        return self._policy(x) + self.options.bias


def test_weights_in_python_objects() -> None:
    model = to_onnx(_Agent().act, [("B", 4)])
    assert _weights(model)[:3] == ["_policy.kernel", "_policy.bias", "options.bias"]


class _Double:
    def __call__(self, x: jax.Array) -> jax.Array:
        return x * 2


class _CallsAnObject(nnx.Module):
    __call__ = _Double()


def test_module_whose_call_is_an_object() -> None:
    doubles = [_CallsAnObject()]
    assert _nodes(to_onnx(lambda x: doubles[0](x), [(3,)])) == ["doubles.0/Mul_0"]


MEAN = np.asarray([0.1, 0.2, 0.3, 0.4], np.float32)
constants = ModuleType("constants")
constants.STD = np.asarray([1.0, 2.0, 3.0, 4.0], np.float32)  # type: ignore[attr-defined]


class _Normalized(nnx.Module):
    OFFSET = np.asarray([1.0, 3.0], np.float32)

    def __init__(self) -> None:
        self.head = nnx.Linear(4, 2, rngs=nnx.Rngs(0))

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.head(self.normalize(x)) + self.OFFSET

    def normalize(self, x: jax.Array) -> jax.Array:
        return (x - MEAN) / constants.STD


def test_global_variables_and_class_attributes() -> None:
    model = to_onnx(_Normalized(), [("B", 4)])
    assert _weights(model)[:5] == ["MEAN", "STD", "head.kernel", "head.bias", "OFFSET"]
    assert {"Sub_0", "Div_0", "head/Gemm_0", "Add_0"} <= set(_nodes(model))


def _shift_of_file(mean: np.ndarray) -> Callable[[jax.Array], jax.Array]:
    file = ModuleType("shift")
    file.MEAN = mean  # type: ignore[attr-defined]
    exec("def shift(x):\n    return x * 2 + MEAN", vars(file))
    return vars(file)["shift"]  # type: ignore[no-any-return]


def test_different_arrays_with_the_same_path() -> None:
    first, second = np.asarray([[1.0, 2.0]]), np.asarray([[30.0, 50.0]])
    params = {"a.b": first, "a": {"b": second}}
    shifts = [_shift_of_file(first), _shift_of_file(second)]

    def of_dictionary(x: jax.Array) -> jax.Array:
        return x * params["a.b"] + params["a"]["b"]

    def of_files(x: jax.Array) -> jax.Array:
        return shifts[1](shifts[0](x))

    x = np.asarray([[1.0, 2.0], [3.0, 4.0]], np.float32)
    for program, names in (
        (of_dictionary, {"params.a.b", "params.a.b_1"}),
        (of_files, {"MEAN", "MEAN_1"}),
    ):
        model = to_onnx(program, [("B", 2)])
        assert names <= set(_weights(model))
        session = ort.InferenceSession(model.SerializeToString())
        (result,) = session.run(None, {"in_0": x})
        np.testing.assert_allclose(result, np.asarray(program(x)), rtol=1e-6)


class _Options(dict[str, Any]):
    """A configuration that answers an unknown name with a KeyError."""

    def __getattr__(self, name: str) -> Any:
        return self[name]


class _Unloaded:
    """An object that raises an error for everything that is asked of it."""

    @property
    def __class__(self) -> Any:
        raise RuntimeError("not loaded")


def test_objects_that_cannot_be_inspected() -> None:
    options = _Options(weight=jnp.arange(4.0), unloaded=_Unloaded())
    unloaded = options.unloaded
    model = to_onnx(lambda x: (unloaded, x @ options.weight)[1], [("B", 4)])
    assert _weights(model)[0] == "options.weight"


def test_internal_names_of_packages_are_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "site-packages"
    folder.mkdir()
    (folder / "installed_layers.py").write_text(
        "class Layer:\n"
        "    def __init__(self, first, second):\n"
        "        self.weight, self._weight = first, second\n"
        "    def __call__(self, x):\n"
        "        return x @ self.weight @ self._weight\n"
    )
    monkeypatch.syspath_prepend(str(folder))
    package = importlib.import_module("installed_layers")
    layer = package.Layer(jnp.eye(4), jnp.arange(4.0))
    assert _weights(to_onnx(lambda x: layer(x), [("B", 4)])) == [
        "layer.weight",
        "const_0",
    ]


def test_functions() -> None:
    rngs = nnx.Rngs(0)
    blocks = [_Function(rngs), _Function(rngs)]
    model = to_onnx(lambda x: blocks[1](blocks[0](x)), [("B", 4)])
    assert _nodes(model) == ["blocks.0", "blocks.1"]
    for function in model.functions:
        assert function.name == "_Function" and list(function.input) == ["x"]
        assert "linear/Gemm_0" in [node.name for node in function.node]
        outputs = {name for node in function.node for name in node.output}
        assert {"norm.scale", "linear.kernel"} <= outputs


def _graphs(graph: Any) -> Iterator[tuple[Any, list[str]]]:
    """Each graph with the names that it defines itself."""
    defined = [name for node in graph.node for name in node.output if name]
    if isinstance(graph, onnx.GraphProto):
        defined += [value.name for value in graph.input]
        inputs = {value.name for value in graph.input}
        defined += [t.name for t in graph.initializer if t.name not in inputs]
    yield graph, defined
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("g"):
                yield from _graphs(attribute.g)


def _loops(x: jax.Array) -> Any:
    def outer(carry: jax.Array, y: jax.Array) -> Any:
        inner, _ = jax.lax.scan(lambda c, _: (jnp.sin(c) + y, None), carry, None, 2)
        return jax.lax.cond(y[0] > 0, jnp.cos, jnp.sin, inner), y * 2

    return jax.lax.scan(outer, x[0], x)


@pytest.mark.parametrize("program", [_Net, lambda: _loops], ids=["model", "loops"])
def test_names_are_unique_and_repeatable(program: Callable[[], Any]) -> None:
    models = [to_onnx(program(), [("B", 4)]) for _ in range(2)]
    texts = [onnx.printer.to_text(model.graph) for model in models]
    assert re.sub(r"\d{10,}", "", texts[0]) == re.sub(r"\d{10,}", "", texts[1])
    everything: list[str] = []
    for graph, defined in _graphs(models[0].graph):
        names = [node.name for node in graph.node]
        assert all(names) and max(Counter(names).values()) == 1
        everything += defined
    # A body can read the values around it, so no name may occur twice.
    assert max(Counter(everything).values()) == 1
