# tests/extra_tests/converter/test_int64_extrema.py

"""INT64 extrema are right on every supported ONNX Runtime version.

Versions before 1.32 order INT64 numbers wrongly that agree in their upper 32
bits, for example time stamps in milliseconds.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax, model_nodes, run_onnx

_TIME = 411 * 2**32
_NUMBERS = np.array(
    [
        [1, _TIME + 1, -5, 3_000_000_000, _TIME + 3_000_000_000, -(2**31) - 9],
        [_TIME + 2**31 - 1, 7, 2**33 - 1, _TIME + 2**31, 2**31, 2**33 - 2**31 - 1],
        [-(2**33), 2**31 - 1, -(2**33) + 2**31, 2**31, 0, -(2**31)],
    ],
    dtype=np.int64,
)
_AFFECTED = {"Max", "Min", "Clip", "ReduceMax", "ReduceMin"}


@pytest.fixture(autouse=True)
def _use_int64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def _affected_nodes(model: onnx.ModelProto) -> list[str]:
    return [node.op_type for node in model_nodes(model) if node.op_type in _AFFECTED]


@pytest.mark.parametrize(
    "function",
    [
        lambda x: jnp.maximum(x, x[:, ::-1]),
        lambda x: jnp.minimum(x, x[:, ::-1]),
        lambda x: jnp.maximum(x, 3_000_000_000),
        lambda x: jnp.clip(x, 1, 3_000_000_000),
        lambda x: jnp.clip(x, max=2**31),
        lambda x: jax.lax.clamp(jnp.int64(-5), x, _TIME + 2**31),
        lambda x: jnp.max(x),
        lambda x: jnp.min(x),
        lambda x: jnp.max(x, axis=0),
        lambda x: jnp.min(x, axis=-1, keepdims=True),
        lambda x: jnp.max(x.reshape(3, 2, 3), axis=(0, 2)),
        lambda x: jnp.min(x.reshape(3, 2, 3), axis=(0, 2), keepdims=True),
        lambda x: jax.lax.scan(lambda c, y: (jnp.maximum(c, y), jnp.min(y)), x[0], x),
        lambda x: jnp.max(x.astype(jnp.int32).astype(jnp.int64) * 1000, axis=1),
    ],
    ids=[
        "maximum",
        "minimum",
        "maximum with a constant",
        "clip",
        "clip from above",
        "clamp",
        "max",
        "min",
        "max of columns",
        "min of rows",
        "max over two axes",
        "min over two axes",
        "scan",
        "products of small numbers",
    ],
)
def test_numbers_beyond_int32(function: Callable[..., Any]) -> None:
    model = assert_matches_jax(function, _NUMBERS)
    assert not _affected_nodes(model)


def test_symbolic_sizes() -> None:
    model = assert_matches_jax(
        lambda x: (jnp.max(x, axis=1), jnp.min(x)),
        _NUMBERS,
        specs=[jax.ShapeDtypeStruct(("B", 6), jnp.int64)],
    )
    largest, smallest = run_onnx(model, [_NUMBERS[1:]])
    np.testing.assert_array_equal(largest, _NUMBERS[1:].max(axis=1))
    assert smallest == _NUMBERS[1:].min()


@pytest.mark.parametrize(
    "function",
    [
        # An int32 sum wraps around, so it is still an int32 number.
        lambda x: jnp.maximum((x.astype(jnp.int32) + 5).astype(jnp.int64), 1),
        lambda x: jax.lax.dynamic_slice(x[0], (x[0, 0].astype(jnp.int32),), (2,)),
        lambda x: jnp.max(x.astype(jnp.int32).astype(jnp.int64), axis=1),
        lambda x: jnp.maximum(jnp.argmax(x, axis=1), 2),
        lambda x: jnp.clip(jnp.argmin(x, axis=1) - 3, 0, 5),
    ],
    ids=["sum", "slice", "int32", "positions", "position arithmetic"],
)
def test_numbers_within_int32_keep_the_operator(function: Callable[..., Any]) -> None:
    model = assert_matches_jax(function, _NUMBERS)
    assert len(_affected_nodes(model)) in {1, 2}
