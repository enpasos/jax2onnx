# tests/extra_tests/converter/test_onnx_function_shared_results.py

"""Under ``jax.vmap``, a function can return a value that the whole batch shares.

Examples are the mean of the batch and the running statistics of a normalization. As in
JAX, such a result has no axis for the batch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import equinox as eqx
from flax import linen as nn, nnx
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import onnx_function, to_onnx

_WEIGHT = jnp.linspace(0.5, 1.5, 4)


def _batch(size: int) -> np.ndarray:
    return np.linspace(-1, 1.5, 4 * size, dtype=np.float32).reshape(size, 4)


def _check(
    program: Callable[..., Any], *names: str, size: int | str = 3
) -> onnx.ModelProto:
    """Compare the model with JAX. The model has the functions with these names."""
    model = to_onnx(program, [(size, 4)])
    onnx.checker.check_model(model, full_check=True)
    assert sorted(function.name for function in model.functions) == sorted(names)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    for batch in (3, 1, 5) if size == "B" else (3,):
        x = _batch(batch)
        expected = jax.tree.leaves(program(jnp.asarray(x)))
        for actual, wanted in zip(
            session.run(None, {"in_0": x}), expected, strict=True
        ):
            assert actual.dtype == wanted.dtype
            assert actual.shape == wanted.shape
            np.testing.assert_allclose(actual, wanted, rtol=1e-5, atol=1e-5)
    return model


def _shapes(model: onnx.ModelProto, name: str) -> list[list[list[int | str]]]:
    """The shapes of the results for each call of the function ``name``."""
    types = {
        value.name: [
            d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim
        ]
        for value in (*model.graph.value_info, *model.graph.output)
    }
    calls = [node for node in model.graph.node if node.op_type == name]
    return [[types[result] for result in call.output] for call in calls]


@onnx_function
def _centered(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    mean = lax.pmean(x, "batch")
    return x - mean, mean


@onnx_function
def _doubled(weight: jax.Array) -> jax.Array:
    return 2 * weight


@onnx_function
def _position(weight: jax.Array, x: jax.Array) -> jax.Array:
    return weight * lax.axis_index("batch") + 0 * x


@onnx_function
def _outer(x: jax.Array, weight: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    x, mean = _centered(x * _doubled(weight))
    return x, mean, x.max()


@onnx_function
def _step(carry: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    return carry / 2 + 1, x * carry


@pytest.mark.parametrize("size", [3, "B"])
@pytest.mark.parametrize("shared", [None, 0, 1])
def test_results_that_the_batch_shares(shared: int | None, size: int | str) -> None:
    program = jax.vmap(_centered, axis_name="batch", out_axes=(0, shared))
    model = _check(program, "_centered", size=size)
    assert _shapes(model, "_centered") == [[[size, 4], [4]]]


@pytest.mark.parametrize("size", [3, "B"])
def test_a_function_without_the_batch_is_not_mapped(size: int | str) -> None:
    def program(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return x + _doubled(_WEIGHT), _doubled(x)

    model = _check(jax.vmap(program), "_doubled", "_doubled", size=size)
    assert _shapes(model, "_doubled") == [[[4]], [[size, 4]]]


@pytest.mark.parametrize("size", [3, "B"])
def test_the_position_in_the_batch(size: int | str) -> None:
    program = jax.vmap(lambda x: _position(_WEIGHT, x), axis_name="batch")
    _check(program, "_position", size=size)


@pytest.mark.parametrize("size", [3, "B"])
def test_functions_in_functions(size: int | str) -> None:
    program = jax.vmap(
        lambda x: _outer(x, _WEIGHT), axis_name="batch", out_axes=(0, None, 0)
    )
    model = _check(program, "_outer", "_centered", "_doubled", size=size)
    assert _shapes(model, "_outer") == [[[size, 4], [4], [size]]]


def test_batches_of_batches() -> None:
    @onnx_function
    def block(x: jax.Array, y: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        return x * y, y + 1, _WEIGHT * 3

    rows = jax.vmap(block, in_axes=(None, 0), out_axes=(0, 0, None))
    program = jax.vmap(rows, in_axes=(0, None), out_axes=(1, None, None))
    _check(lambda x: program(x, 2 * x), "block")


@pytest.mark.parametrize("transform", [lambda f: f, jax.jit, jax.checkpoint])
def test_the_carry_of_a_loop(transform: Callable[[Any], Any]) -> None:
    """The batch shares the carry, and each element has its own results."""

    def program(x: jax.Array) -> Any:
        return lax.scan(transform(_step), _WEIGHT, jnp.stack([x, 2 * x, 3 * x]))

    _check(jax.vmap(program, out_axes=(None, 0)), "_step")


class _Norm(eqx.Module):
    linear: eqx.nn.Linear
    norm: eqx.nn.BatchNorm

    def __init__(self, key: jax.Array) -> None:
        self.linear = eqx.nn.Linear(4, 4, key=key)
        self.norm = eqx.nn.BatchNorm(4, "batch", mode="batch")

    def __call__(self, x: jax.Array, state: Any) -> tuple[jax.Array, Any]:
        return self.norm(self.linear(x), state)


@onnx_function
class _NormFunction(_Norm):
    pass


@pytest.mark.parametrize("size", [3, "B"])
@pytest.mark.parametrize("training", [True, False])
def test_equinox_modules_return_their_state(training: bool, size: int | str) -> None:
    model, state = eqx.nn.make_with_state(_NormFunction)(jax.random.key(0))
    model = eqx.nn.inference_mode(model, value=not training)
    batched = jax.vmap(model, axis_name="batch", in_axes=(0, None), out_axes=(0, None))

    def twice(x: jax.Array) -> Any:
        # Equinox does not allow a second use of a state.
        current = jax.tree.map(lambda value: value, state)
        return batched(*batched(x, current))

    # The state is an argument, so both calls can use the same function.
    _check(twice, "_NormFunction", size=size)


@onnx_function
class _LinenMean(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        mean = self.variable("stats", "mean", lambda: jnp.zeros((4,)))
        mean.value = 0.9 * mean.value + 0.1 * lax.pmean(x, "batch")
        return x - mean.value


def test_flax_linen_modules_share_statistics() -> None:
    net = nn.vmap(_LinenMean, variable_axes={"stats": None}, axis_name="batch")()
    variables = {"stats": {"mean": _WEIGHT}}
    _check(lambda x: net.apply(variables, x, mutable=["stats"]), "_LinenMean")


@onnx_function
class _NnxMean(nnx.Module):
    def __init__(self) -> None:
        self.mean = nnx.BatchStat(jnp.zeros(4))

    def __call__(self, x: jax.Array) -> jax.Array:
        self.mean.value = 0.9 * self.mean.value + 0.1 * lax.pmean(x, "batch")
        return x - self.mean.value


def test_flax_nnx_modules_share_statistics() -> None:
    graphdef, state = nnx.split(_NnxMean())

    def program(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        model = nnx.merge(graphdef, state)
        axes: Sequence[Any] = (nnx.StateAxes({...: None}), 0)
        batched = nnx.vmap(lambda m, x: m(x), in_axes=axes, axis_name="batch")
        return batched(model, x), model.mean.value

    _check(program, "_NnxMean")
