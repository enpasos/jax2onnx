# tests/extra_tests/framework/test_compile_time_evaluation.py

"""Constants that a program calculates while it is exported."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
import pytest

import onnx

from jax2onnx import onnx_function, to_onnx

_TABLE = np.linspace(-2.0, 2.0, 12, dtype=np.float32).reshape(3, 4)


def _run(model: onnx.ModelProto, x: Any) -> np.ndarray:
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return np.asarray(session.run(None, {session.get_inputs()[0].name: x})[0])


@onnx_function
def _doubled(x: jax.Array) -> jax.Array:
    return x * 2


def _layer(table: jax.Array) -> jax.Array:
    return nnx.Linear(4, 4, rngs=nnx.Rngs(0))(table)


_CALCULATIONS: dict[str, Callable[[jax.Array], jax.Array]] = {
    "cumsum": lambda a: jnp.cumsum(a, 1),
    "cond": lambda a: jax.lax.cond(a[0, 0] < 0, jnp.sin, jnp.cos, a),
    "einsum": lambda a: jnp.einsum("ij,kj->ik", a, a),
    "function": _doubled,
    "grad": jax.grad(lambda a: jnp.sum(jax.nn.gelu(a) ** 2)),
    "hard_sigmoid": lambda a: jax.nn.hard_sigmoid(a),
    "hard_swish": lambda a: jax.nn.hard_swish(a),
    "identity": lambda a: jax.nn.identity(a),
    "jit": jax.jit(lambda a: jnp.concatenate([jnp.tanh(a), a])),
    "layer": _layer,
    "random": lambda a: jax.random.normal(jax.random.key(3), a.shape) + a,
    "scan": lambda a: jax.lax.scan(lambda c, r: (c + r, jax.nn.relu(c)), a[0], a)[1],
    "vmap": jax.vmap(lambda row: jnp.dot(row, row)),
}


@pytest.mark.parametrize("name", _CALCULATIONS)
def test_only_the_result_enters_the_model(name: str) -> None:
    def program(x: jax.Array) -> jax.Array:
        with jax.ensure_compile_time_eval():
            table = _CALCULATIONS[name](jnp.asarray(_TABLE))
            assert isinstance(np.asarray(table), np.ndarray)
        return x + table

    x = np.asarray(1.5, dtype=np.float32)
    model = to_onnx(program, [()])

    np.testing.assert_array_equal(_run(model, x), program(jnp.asarray(x)))
    assert "Loop" not in {node.op_type for node in model.graph.node}
    assert not model.functions


def test_operations_after_the_block_are_exported_as_before() -> None:
    def program(x: jax.Array) -> jax.Array:
        with jax.ensure_compile_time_eval():
            offset = jax.nn.hard_swish(jnp.asarray(_TABLE))
        return jax.nn.hard_swish(x + offset)

    model = to_onnx(program, [(3, 4)])

    assert [node.op_type for node in model.graph.node] == ["Add", "HardSwish"]


def test_operations_on_model_inputs_in_the_block_are_exported() -> None:
    def program(x: jax.Array) -> jax.Array:
        with jax.ensure_compile_time_eval():
            return jax.nn.hard_swish(x) + jnp.sum(jnp.asarray(_TABLE))

    model = to_onnx(program, [(3, 4)])

    assert "HardSwish" in {node.op_type for node in model.graph.node}
    np.testing.assert_allclose(
        _run(model, _TABLE), program(jnp.asarray(_TABLE)), rtol=1e-6
    )


def test_the_block_is_restored_after_the_export() -> None:
    original: Any = jax.ensure_compile_time_eval

    to_onnx(lambda x: x + 1, [(2,)])

    assert jax.ensure_compile_time_eval is original


def test_an_export_leaves_cumsum_unchanged() -> None:
    to_onnx(lambda x: x + 1, [(2,)])

    assert jnp.cumsum.__module__.startswith("jax.")
    assert jnp.cumsum(jnp.asarray([[1, 2], [3, 4]]), 1).tolist() == [[1, 3], [3, 7]]
