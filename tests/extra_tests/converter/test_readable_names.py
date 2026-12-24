# tests/extra_tests/converter/test_readable_names.py

"""Nodes, weights and values carry the names that the program gives them."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
import re
from typing import Any

import equinox as eqx
from flax import linen, nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from jax2onnx import onnx_function, to_onnx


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
