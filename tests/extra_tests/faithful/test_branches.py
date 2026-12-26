# tests/extra_tests/faithful/test_branches.py

"""Branches and loops that return the same value more than once."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import onnx_function, to_onnx

_X = np.array([0.3, -0.2, 0.1], np.float32)


def _twice(x: Any) -> tuple[Any, Any]:
    y = jnp.exp(x)
    return y, y


def _different(x: Any) -> tuple[Any, Any]:
    return x, x + 1


def _repeated_step(carry: Any, x: Any) -> tuple[Any, tuple[Any, Any]]:
    total = carry + x
    return total, (total, total)


@onnx_function
def _function_with_equal_results(x: Any) -> tuple[Any, Any]:
    return _twice(x)


def _assert_matches(function: Callable[..., Any], *inputs: np.ndarray) -> None:
    expected = [np.asarray(leaf) for leaf in jax.tree.leaves(function(*inputs))]
    model = to_onnx(function, list(inputs))
    onnx.checker.check_model(model, full_check=True)
    for level in (
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    ):
        options = ort.SessionOptions()
        options.graph_optimization_level = level
        session = ort.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        names = [value.name for value in session.get_inputs()]
        for _ in range(3):
            actual = session.run(None, dict(zip(names, inputs, strict=True)))
            for got, want in zip(actual, expected, strict=True):
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "function",
    [
        pytest.param(lambda x: lax.cond(x[0] > 0, _twice, _different, x), id="taken"),
        pytest.param(lambda x: lax.cond(x[0] < 0, _twice, _different, x), id="other"),
        pytest.param(lambda x: lax.cond(x[0] > 0, _twice, _twice, x), id="both"),
        pytest.param(
            lambda x: lax.cond(x[0] > 0, lambda v: (v, v), _different, x), id="input"
        ),
        pytest.param(
            lambda x: lax.switch(jnp.argmax(x), [_twice, _different, _twice], x),
            id="switch",
        ),
        pytest.param(
            lambda x: lax.scan(
                lambda c, v: lax.cond(v > 0, _repeated_step, _repeated_step, c, v),
                jnp.zeros((), jnp.float32),
                x,
            ),
            id="cond_in_scan",
        ),
        pytest.param(
            lambda x: lax.scan(_repeated_step, jnp.zeros((), jnp.float32), x),
            id="scan",
        ),
        pytest.param(_function_with_equal_results, id="function"),
    ],
)
def test_repeated_results(function: Callable[..., Any]) -> None:
    _assert_matches(function, _X)


def test_second_derivative_of_a_branch() -> None:
    def loss(x: Any) -> Any:
        return lax.cond(x[0] > 0, lambda v: v * jnp.exp(v), lambda v: v, x).sum()

    _assert_matches(lambda x: jax.jvp(jax.grad(loss), (x,), (x,))[1], _X)


def test_derivative_of_a_triangular_solve() -> None:
    # ONNX Runtime 1.32.0 refuses a Sum behind the Gemm of the loop.
    def solve(a: Any, b: Any) -> Any:
        return lax.linalg.triangular_solve(a, b, left_side=True, lower=True)

    a = np.array([[2, 0], [1, 3]], np.float32)
    b = np.array([[2, 4, 6], [3, 6, 9]], np.float32)
    _assert_matches(lambda a, b: jax.jvp(solve, (a, b), (a, b))[1], a, b)
