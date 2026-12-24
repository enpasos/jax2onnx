# tests/extra_tests/scan/test_scan_without_steps.py

"""ONNX Runtime must know the shape of a stacked result even if no step runs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
import pytest
from jax import lax

from jax2onnx import to_onnx


def _step(carry: jax.Array, x: jax.Array) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    return carry + x, (carry * 2, carry > x)


def _over_the_others(x: jax.Array, **options: Any) -> Any:
    return lax.scan(_step, x[0], x[1:], **options)


def _joined(x: jax.Array) -> jax.Array:
    last, (stacked, _) = _over_the_others(x)
    return jnp.concatenate([stacked, last[None]])


def _count(x: jax.Array) -> Any:
    return lax.scan(lambda carry, _: (carry + 1, carry), x, None, length=0)


def _check(function: Callable[..., Any], shape: tuple[Any, ...], x: np.ndarray) -> None:
    model = to_onnx(function, [shape])
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    actual = session.run(None, {session.get_inputs()[0].name: x})
    expected = jax.tree.leaves(function(x))
    for result, reference in zip(actual, expected, strict=True):
        assert (result.shape, result.dtype) == (reference.shape, reference.dtype)
        np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize("length", [1, 4])
@pytest.mark.parametrize("shape", [("T", "B"), ("T", 3), (None, 3), (None, "B")])
@pytest.mark.parametrize(
    "function",
    [
        _over_the_others,
        lambda x: _over_the_others(x, reverse=True),
        _joined,
        jax.vmap(_joined, in_axes=1),
        _count,
    ],
    ids=["forward", "reverse", "joined", "batch", "no-arrays"],
)
def test_stacked_results_have_the_shape_of_jax(
    function: Callable[..., Any], shape: tuple[Any, ...], length: int
) -> None:
    x = np.arange(length * 3, dtype=np.float32).reshape(length, 3)
    _check(function, tuple(size or length for size in shape), x)


def test_known_lengths_are_declared() -> None:
    model = to_onnx(_over_the_others, [(5, "B")])
    declared = [
        [size.dim_param or size.dim_value for size in output.type.tensor_type.shape.dim]
        for output in model.graph.output
    ]
    assert declared == [["B"], [4, "B"], [4, "B"]]


def test_a_loop_without_steps_disappears() -> None:
    model = to_onnx(_count, [(2, "B")])
    assert "Loop" not in {node.op_type for node in model.graph.node}
