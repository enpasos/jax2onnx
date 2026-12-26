# tests/extra_tests/converter/test_input_sizes.py

"""Sizes that ``to_onnx`` accepts for the inputs of a model."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import to_onnx


@pytest.mark.parametrize(
    ("inputs", "error"),
    [
        ([(-1, 3)], ValueError),
        ([(np.int64(-1), 3)], ValueError),
        ([jax.ShapeDtypeStruct((-1, 3), jnp.float32)], ValueError),
        ([(None, 3)], TypeError),
    ],
)
def test_an_unknown_size_needs_a_name(inputs: Any, error: type[Exception]) -> None:
    # The model would divide by -1.
    with pytest.raises(error, match="such as 'B'"):
        to_onnx(lambda x: jnp.mean(x, axis=0), inputs)


def test_inputs_are_a_list() -> None:
    with pytest.raises(TypeError, match="one entry for each argument"):
        to_onnx(lambda x: x, (3,))


@pytest.mark.parametrize("size", [0, 2, np.int64(2), "B"])
def test_valid_sizes(size: Any) -> None:
    model = to_onnx(lambda x: x * 2, [(size, 3)])
    found = model.graph.input[0].type.tensor_type.shape.dim[0]
    assert (found.dim_param or found.dim_value) == size


@pytest.mark.parametrize("size", [None, -1])
def test_an_unknown_size_in_a_pytree_needs_a_name(size):
    with pytest.raises((TypeError, ValueError), match=f"cannot have the size {size}"):
        to_onnx(lambda batch: batch["image"] * 2, [{"image": (size, 3)}])
