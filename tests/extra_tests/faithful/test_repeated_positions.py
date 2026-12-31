# tests/extra_tests/faithful/test_repeated_positions.py

"""Updates of positions that several windows share.

A ``ScatterND`` with a reduction loses some of them if threads of ONNX Runtime share
the work. They do so from 210,000 new values on. ``ScatterElements`` keeps them all.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import onnx_function, to_onnx
from tests.extra_tests.helpers.runtime import assert_matches_jax, op_types

_GENERATOR = np.random.default_rng(0)
_X = _GENERATOR.integers(0, 9, (50, 8)).astype(np.float32)
# Some rows lie outside of the array.
_ROWS = _GENERATOR.integers(-60, 60, 40_000, dtype=np.int32)
_NEW = _GENERATOR.integers(0, 4, (40_000, 8)).astype(np.float32)


def _spec(array: np.ndarray, *shape: Any) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(shape or array.shape, array.dtype)


def _assert_exact_with_threads(
    function: Callable[..., Any], *inputs: np.ndarray, specs: Any = None
) -> onnx.ModelProto:
    """Compare several runs with JAX. All sums of the small integers are exact."""
    model = to_onnx(function, [_spec(x) for x in inputs] if specs is None else specs)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    names = [entry.name for entry in session.get_inputs()]
    expected = np.asarray(function(*map(jnp.asarray, inputs)))
    for _ in range(5):
        (actual,) = session.run(None, dict(zip(names, inputs, strict=True)))
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    return model


@pytest.mark.parametrize("is_symbolic", [False, True])
@pytest.mark.parametrize(
    "update",
    [
        lambda x, rows, new: x.at[rows].add(new),
        lambda x, rows, new: x.at[rows].add(new, mode="clip"),
        lambda x, rows, new: x.at[rows].subtract(new),
        lambda x, rows, new: x.at[rows].multiply(jnp.where(new > 1, 1, -1)),
        lambda x, rows, new: x.at[rows].min(new),
        lambda x, rows, new: x.at[rows].max(new * 9),
        lambda x, rows, new: x.at[rows].apply(lambda old: old + 1),
        lambda x, rows, new: x.at[rows[:, None], jnp.arange(8)].add(new),
        lambda x, rows, new: x.at[:, jnp.abs(rows) % 8].add(new[:, :1].T),
        lambda x, rows, new: x + jax.ops.segment_sum(new, rows, len(x)),
        lambda x, rows, new: jax.vjp(lambda x: x[rows], x)[1](new)[0],
        lambda x, rows, new: jnp.bincount(new.astype(int).ravel(), length=9),
    ],
)
def test_threads_lose_no_update(update: Callable[..., Any], is_symbolic: bool) -> None:
    specs = None
    if is_symbolic:
        specs = [_spec(_X), _spec(_ROWS, "N"), _spec(_NEW, "N", 8)]
    model = _assert_exact_with_threads(update, _X, _ROWS, _NEW, specs=specs)
    assert "ScatterElements" in op_types(model)


@pytest.mark.parametrize("batch", [2, "B"])
def test_threads_lose_no_update_of_a_batch(batch: int | str) -> None:
    def collect(new: jax.Array, rows: jax.Array) -> jax.Array:
        return jax.ops.segment_sum(new, rows, 50)

    new, rows = _NEW.reshape(2, -1, 8), _ROWS.reshape(2, -1)
    specs = [_spec(new, batch, "N", 8), _spec(rows, batch, "N")]
    _assert_exact_with_threads(jax.vmap(collect), new, rows, specs=specs)


@pytest.mark.parametrize("is_symbolic", [False, True])
@pytest.mark.parametrize("method", ["add", "multiply", "min", "max"])
def test_distinct_positions_keep_the_faster_operator(
    method: str, is_symbolic: bool
) -> None:
    """Rows outside of the array are not distinct. They must not replace others."""
    generator = np.random.default_rng(1)
    inside = generator.permutation(300)[:295]
    outside = generator.choice([-999, 300, 999], len(_NEW) - len(inside))
    rows = generator.permutation(np.concatenate([inside, outside])).astype(np.int32)

    def update(x: jax.Array, rows: jax.Array, new: jax.Array) -> jax.Array:
        result: jax.Array = getattr(x.at[rows], method)(new, unique_indices=True)
        return result

    x = np.full((300, 8), 2, np.float32)
    specs = [_spec(x), _spec(rows, "N"), _spec(_NEW, "N", 8)] if is_symbolic else None
    model = _assert_exact_with_threads(update, x, rows, _NEW, specs=specs)
    assert "ScatterND" in op_types(model)


_KNOWN = np.arange(4, dtype=np.int32)


@pytest.mark.parametrize(
    ("function", "shapes", "operator"),
    [
        # One thread does the work for few values.
        (lambda x, i, new: x.at[i].add(new), [(5, 3), (9,), (9, 3)], "ScatterND"),
        (
            lambda x, i, new: x.at[i].add(new),
            [(5, 3), ("N",), ("N", 3)],
            "ScatterElements",
        ),
        # JAX does not define which of several new values remains.
        (lambda x, i, new: x.at[i].set(new), [(5, 3), ("N",), ("N", 3)], "ScatterND"),
        # Each entry of the batch has its own position.
        (
            jax.vmap(lambda x, i, new: x.at[i].add(new)),
            [("B", 5), ("B",), ("B",)],
            "ScatterND",
        ),
        (
            lambda x, i, new: x.at[_KNOWN].add(new) + i.sum(),
            [(5, "W"), (1,), (4, "W")],
            "ScatterND",
        ),
        (
            lambda x, i, new: x.at[_KNOWN // 2].add(new) + i.sum(),
            [(5, "W"), (1,), (4, "W")],
            "ScatterElements",
        ),
    ],
)
def test_operator_of_an_update(
    function: Callable[..., Any], shapes: list[tuple[Any, ...]], operator: str
) -> None:
    generator = np.random.default_rng(2)
    sizes = {"B": 6, "N": 7, "W": 3}
    dtypes = (np.float32, np.int32, np.float32)
    inputs = [
        generator.integers(0, 5, [sizes.get(n, n) for n in shape]).astype(dtype)
        for shape, dtype in zip(shapes, dtypes, strict=True)
    ]
    specs = [_spec(x, *shape) for x, shape in zip(inputs, shapes, strict=True)]
    model = assert_matches_jax(function, *inputs, specs=specs)
    assert op_types(model) & {"ScatterND", "ScatterElements"} == {operator}


@pytest.mark.parametrize(
    "dtype",
    [
        *(np.float16, np.float32, np.float64, np.bool_),
        *(np.int8, np.uint8, np.int16, np.int32, np.uint32, np.int64),
    ],
)
def test_repeated_positions_with_any_type(dtype: type[np.generic]) -> None:
    generator = np.random.default_rng(3)
    x, new = (generator.integers(0, 3, n).astype(dtype) for n in ((5, 4), (9, 4)))
    rows = generator.integers(0, 5, 9, dtype=np.int32)
    methods = ["min", "max"] if dtype is np.bool_ else ["add", "multiply", "min", "max"]

    def update(x: jax.Array, rows: jax.Array, new: jax.Array) -> Any:
        whole = [getattr(x.at[rows], method)(new) for method in methods]
        single = [getattr(x.at[rows, rows % 4], m)(new[:, 0]) for m in methods]
        return whole, single

    with jax.enable_x64(dtype in (np.float64, np.int64)):
        specs = [_spec(x), _spec(rows, "N"), _spec(new, "N", 4)]
        model = assert_matches_jax(update, x, rows, new, specs=specs)
    assert "ScatterElements" in op_types(model)


def test_repeated_positions_in_loops_and_functions() -> None:
    @onnx_function
    def collect(new: jax.Array, rows: jax.Array) -> jax.Array:
        return jax.ops.segment_sum(new, rows, 5)

    def program(new: jax.Array, rows: jax.Array) -> jax.Array:
        def step(total: jax.Array, scale: jax.Array) -> tuple[jax.Array, None]:
            added = total.at[rows, rows % 3].add(scale * new[:, 0])
            return added + collect(new * scale, rows), None

        return lax.scan(step, jnp.zeros((5, 3)), jnp.arange(4.0))[0]

    new, rows = _NEW[:9, :3], np.abs(_ROWS[:9]) % 5
    specs = [_spec(new, "N", 3), _spec(rows, "N")]
    model = assert_matches_jax(program, new, rows, specs=specs)
    assert op_types(model) & {"ScatterND", "ScatterElements"} == {"ScatterElements"}
    assert_matches_jax(program, new[:0], rows[:0], specs=specs)


def test_positions_in_a_large_array_do_not_overflow() -> None:
    """INT32 cannot count the places of all axes together."""
    row = jax.ShapeDtypeStruct(("N",), np.int32)
    x, new = (jax.ShapeDtypeStruct(n, np.uint8) for n in ((50_000, 50_000), ("N",)))
    model = to_onnx(lambda x, i, j, new: x.at[i, j].add(new), [x, row, row, new])
    (product,) = [node for node in model.graph.node if node.op_type == "MatMul"]
    types = {
        value.name: value.type.tensor_type.elem_type
        for value in onnx.shape_inference.infer_shapes(model).graph.value_info
    }
    assert types[product.output[0]] == onnx.TensorProto.INT64
