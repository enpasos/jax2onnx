# tests/extra_tests/loop/test_loop_declared_sizes.py

"""The sizes that a model declares around nested loops are the real ones."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx
from ..helpers.issue52_scatter_payload_fixture import _feed_forward_fn, _load_payload


def _conserved(state: jax.Array) -> jax.Array:
    density, velocity, energy = state[0], state[1:4], state[4]
    momentum = density * velocity
    kinetic = jnp.sum(jnp.square(velocity), axis=0)
    total = density * (0.5 * kinetic + energy / (density * 0.4))
    return jnp.stack([density, *momentum, total])


def _nested_loops(state: jax.Array, time: jax.Array) -> tuple[jax.Array, jax.Array]:
    def inner(carry: jax.Array, _: Any) -> tuple[jax.Array, jax.Array]:
        return carry, _conserved(carry)

    def outer(carry: jax.Array, _: Any) -> tuple[jax.Array, jax.Array]:
        carry, stacked = jax.lax.scan(inner, carry, None, length=2)
        return carry, stacked[-1]

    _, stacked = jax.lax.scan(outer, state, None, length=1)
    first = jnp.broadcast_to(stacked[0][:1], state.shape)
    return jnp.concatenate([first, stacked[0]]), time + 1


def _check_every_value(function: Callable[..., Any], inputs: list[np.ndarray]) -> None:
    model = to_onnx(function, inputs)
    declared = {value.name: value for value in model.graph.value_info}
    names = [name for node in model.graph.node for name in node.output]
    known = {output.name for output in model.graph.output}
    assert set(names) - known <= set(declared)
    model.graph.output.extend(
        declared[name] for name in dict.fromkeys(names) if name not in known
    )
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    feeds = {value.name: x for value, x in zip(session.get_inputs(), inputs)}
    for output, value in zip(model.graph.output, session.run(None, feeds), strict=True):
        tensor = output.type.tensor_type
        assert tuple(size.dim_value for size in tensor.shape.dim) == value.shape
        assert onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type) == value.dtype


def test_nested_loops() -> None:
    state = np.linspace(1, 2, 5 * 210, dtype=np.float32).reshape(5, 210, 1, 1)
    _check_every_value(_nested_loops, [state, np.ones(1, np.float32)])


@pytest.mark.filterwarnings("ignore:.*Removing initializer.*:UserWarning")
def test_recorded_simulation_step() -> None:
    closed, *inputs = _load_payload()
    with jax.enable_x64():
        _check_every_value(_feed_forward_fn(closed), [np.asarray(x) for x in inputs])
