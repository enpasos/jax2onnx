# tests/extra_tests/framework/test_threads.py

"""An export must not change what other threads compute, or what the process does later."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
import threading
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import onnx_function, to_onnx
from tests.extra_tests.helpers.runtime import run_onnx

_X = np.array([[0.5, -1.0, 2.0], [3.0, 0.25, -0.5]], np.float32)


@onnx_function
def _function(x: jax.Array) -> jax.Array:
    return jnp.tanh(x)


def _calculated_table(x: jax.Array) -> jax.Array:
    with jax.ensure_compile_time_eval():
        table = jnp.sort(jnp.arange(3.0))
        y = jnp.abs(x)
    return y + table


@pytest.mark.parametrize(
    "program",
    [
        lambda x: jax.nn.softmax(jnp.abs(x)) + jnp.sort(x),
        lambda x: jax.grad(lambda y: jnp.sum(jnp.square(jax.nn.relu(y))))(x),
        lambda x: nnx.LayerNorm(3, rngs=nnx.Rngs(0))(x),
        lambda x: _function(x),
        _calculated_table,
    ],
    ids=["functions", "gradient", "layer", "onnx_function", "constants"],
)
def test_another_thread_computes_during_an_export(
    program: Callable[[jax.Array], jax.Array],
) -> None:
    results: list[Any] = []

    def exported(x: jax.Array) -> jax.Array:
        # A new function has no compiled version from an earlier call.
        compiled = jax.jit(lambda y: program(y))
        with ThreadPoolExecutor(1) as pool:
            results.append(pool.submit(compiled, _X).result())
        return jnp.exp(x)

    model = to_onnx(exported, [_X.shape])

    np.testing.assert_allclose(run_onnx(model, [_X])[0], np.exp(_X), rtol=1e-6)
    np.testing.assert_allclose(results[0], program(jnp.asarray(_X)), rtol=1e-6)


def test_functions_imported_during_an_export_work_later() -> None:
    imported: list[Callable[..., Any]] = []

    def exported(x: jax.Array) -> jax.Array:
        # A module that is imported at its first use does the same.
        from jax.numpy import sort

        imported.append(sort)
        return sort(x)

    model = to_onnx(exported, [_X.shape])

    expected = np.sort(_X)
    np.testing.assert_array_equal(run_onnx(model, [_X])[0], expected)
    np.testing.assert_array_equal(jax.jit(lambda x: imported[0](x))(_X), expected)


def test_exports_run_one_after_the_other() -> None:
    original = jnp.sort
    second_runs, first_is_done = threading.Event(), threading.Event()
    others: list[Future[Any]] = []

    def second(x: jax.Array) -> jax.Array:
        second_runs.set()
        first_is_done.wait(10)
        return jnp.sort(x)

    with ThreadPoolExecutor(1) as pool:

        def first(x: jax.Array) -> jax.Array:
            others.append(pool.submit(to_onnx, second, [_X.shape]))
            assert not second_runs.wait(0.3)
            return jnp.exp(x)

        model = to_onnx(first, [_X.shape])
        first_is_done.set()
        other = others[0].result()

    np.testing.assert_allclose(run_onnx(model, [_X])[0], np.exp(_X), rtol=1e-6)
    np.testing.assert_array_equal(run_onnx(other, [_X])[0], np.sort(_X))
    assert jnp.sort is original
