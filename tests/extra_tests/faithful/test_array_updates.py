# tests/extra_tests/faithful/test_array_updates.py

"""Array updates with ``x.at[indices]`` and ``lax.dynamic_update_slice``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax

_X = np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4)
_ROWS = np.array([2, 0], np.int32)


def _operators(model: Any) -> list[str]:
    return [node.op_type for node in model.graph.node]


@pytest.mark.parametrize(
    ("function", "operators"),
    [
        (lambda x: x.at[1].set(3.0), ["ScatterND"]),
        (lambda x: x.at[:, _ROWS].set(5.0), None),
        (lambda x: x.at[_ROWS % 2, _ROWS].add(1.0), ["ScatterND"]),
        (lambda x: x.at[:, 1:3].set(x[:, :2]), ["Slice", "Slice", "Concat"]),
        (lambda x: x.at[..., 1:].multiply(x[..., 1:]), None),
        (lambda x: x.at[0, 1:, 2:].set(0.0), None),
        (lambda x: x.at[:, ::2, 1].min(3.0), None),
        (lambda x: lax.dynamic_update_slice(x, x[:, :1], (0, 5, 0)), None),
        (lambda x: x[0].at[jnp.tril_indices(3)].set(0.0), None),
        (lambda x: jax.vmap(lambda r, i: r.at[i].set(5.0))(x, jnp.arange(2)), None),
    ],
)
def test_updates_at_known_positions_need_few_operators(
    function: Callable[..., Any], operators: list[str] | None
) -> None:
    actual = _operators(assert_matches_jax(function, _X))
    assert len(actual) <= 11
    if operators is not None:
        assert actual == operators


@pytest.mark.parametrize(
    ("update", "count"),
    [
        (lambda row, i: row.at[i].set(0.0), 12),
        (lambda row, i: row.at[i].add(1.0), 12),
        (lambda row, i: lax.dynamic_update_slice(row, row[:2], (i,)), 10),
    ],
)
def test_updates_of_a_batch_need_few_operators(
    update: Callable[..., Any], count: int
) -> None:
    positions = np.array([1, 4, 0, -9], np.int32)
    rows = np.arange(1, 21, dtype=np.float32).reshape(4, 5)
    model = assert_matches_jax(jax.vmap(update), rows, positions)
    assert len([name for name in _operators(model) if name != "Cast"]) <= count


def _random_index(generator: np.random.Generator, size: int, count: int) -> Any:
    kind = generator.integers(0, 5)
    if kind == 0:
        return int(generator.integers(-size - 1, size + 2))
    if kind == 1:
        start, stop = sorted(generator.integers(0, size + 1, 2).tolist())
        return slice(start, stop)
    if kind == 2:
        return slice(None, None, int(generator.choice([1, 2, -1])))
    if kind == 3:
        return slice(None)
    return np.array(generator.integers(-size - 1, size + 2, count), np.int32)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("method", ["set", "add", "multiply", "min", "max"])
def test_random_updates_match_jax(method: str, known: bool, seed: int) -> None:
    generator = np.random.default_rng([seed, len(method)])
    shape = tuple(generator.integers(1, 5, generator.integers(1, 4)).tolist())
    index = tuple(_random_index(generator, size, 3) for size in shape)
    mode = [None, "drop", "clip"][seed % 3]
    arrays = [entry for entry in index if isinstance(entry, np.ndarray)]

    def update(x: jax.Array, values: jax.Array, *arrays: jax.Array) -> Any:
        remaining = iter(arrays)
        position = tuple(
            next(remaining) if isinstance(entry, np.ndarray) else entry
            for entry in index
        )
        return getattr(x.at[position], method)(values, mode=mode)

    x = generator.integers(-9, 9, shape).astype(np.float32)
    # The result of setting a position twice to different values is not defined.
    values = np.float32(generator.integers(2, 5))
    if known:
        assert_matches_jax(lambda x, values: update(x, values, *arrays), x, values)
    else:
        assert_matches_jax(update, x, values, *arrays)


@pytest.mark.parametrize("mode", ["drop", "clip"])
@pytest.mark.parametrize(
    "indices", [1, _ROWS, np.array([0, 2, 0, 5], np.int32), slice(1, None)]
)
def test_a_function_is_applied_once_for_every_index(indices: Any, mode: str) -> None:
    def function(x: jax.Array) -> jax.Array:
        return x * 2 + 1

    assert_matches_jax(lambda x: x.at[:, indices].apply(function, mode=mode), _X)
    if isinstance(indices, np.ndarray):
        assert_matches_jax(
            lambda x, indices: x.at[:, indices].apply(function, mode=mode), _X, indices
        )


def test_a_function_is_applied_with_symbolic_sizes() -> None:
    assert_matches_jax(
        lambda x: x.at[:, 1].apply(jnp.sin), _X[0], specs=[("B", 4)], rtol=1e-6
    )


_SCATTER: dict[str, Callable[..., jax.Array]] = {
    "set": lax.scatter,
    "add": lax.scatter_add,
    "sub": lax.scatter_sub,
    "mul": lax.scatter_mul,
    "max": lax.scatter_max,
    "min": lax.scatter_min,
}


@pytest.mark.parametrize("seed", range(30))
def test_scatter_operations_with_any_layout_match_jax(seed: int) -> None:
    generator = np.random.default_rng(seed)
    name = list(_SCATTER)[seed % 6]
    mode = list(lax.GatherScatterMode)[seed % 2]
    assert mode.name in {"CLIP", "FILL_OR_DROP"}
    shape = generator.integers(1, 5, generator.integers(2, 5)).tolist()
    axes = generator.permutation(len(shape)).tolist()
    # The first axis of the indices may count along an axis of the operand.
    batching = (axes.pop(),) if seed % 3 == 0 else ()
    named = tuple(axes[: generator.integers(1, len(axes) + 1)])
    inserted = tuple(sorted(axis for axis in named if generator.random() < 0.6))
    window = [
        int(generator.integers(1, size + 1)) if axis in named else size
        for axis, size in enumerate(shape)
        if axis not in (*inserted, *batching)
    ]
    batch = [shape[axis] for axis in batching] + [int(generator.integers(1, 4))]
    rank = len(batch) + len(window)
    window_dims = tuple(sorted(generator.permutation(rank)[: len(window)].tolist()))
    sizes = {True: iter(window), False: iter(batch)}
    updates_shape = [next(sizes[axis in window_dims]) for axis in range(rank)]
    numbers = lax.ScatterDimensionNumbers(
        window_dims, inserted, named, batching, tuple(range(len(batching)))
    )
    x = generator.integers(-9, 9, shape).astype(np.float32)
    indices = generator.integers(-2, 6, (*batch, len(named)), dtype=np.int32)
    updates = generator.integers(-3, 4, updates_shape).astype(np.float32)
    if name == "set":  # Which of several updates remains is not defined.
        updates[...] = 7

    def scatter(x: jax.Array, indices: Any, updates: jax.Array) -> jax.Array:
        return _SCATTER[name](x, indices, updates, numbers, mode=mode)

    assert_matches_jax(scatter, x, indices, updates)
    assert_matches_jax(lambda x, updates: scatter(x, indices, updates), x, updates)
    # The number of windows can depend on an input.
    updates_shape[max(set(range(rank)) - set(window_dims))] = "N"
    specs = [
        jax.ShapeDtypeStruct(shape, x.dtype),
        jax.ShapeDtypeStruct((*batch[:-1], "N", len(named)), indices.dtype),
        jax.ShapeDtypeStruct(updates_shape, updates.dtype),
    ]
    assert_matches_jax(scatter, x, indices, updates, specs=specs)


@pytest.mark.parametrize("mode", ["clip", "drop"])
@pytest.mark.parametrize("method", ["set", "add"])
def test_derivative_of_an_update_outside_the_array(method: str, mode: str) -> None:
    rows = np.array([-9, 1, 7], np.int32)

    def gradients(x: jax.Array, new: jax.Array) -> Any:
        def update(x: jax.Array, new: jax.Array) -> jax.Array:
            return getattr(x.at[rows], method)(new, mode=mode)

        result, backward = jax.vjp(update, x, new)
        return backward(result + 1)

    new = np.array([[5, 6, 7, 8]] * 3, np.float32)
    assert_matches_jax(gradients, _X[0], new)


@pytest.mark.parametrize("method", ["set", "add", "multiply", "max"])
def test_derivative_of_an_update_without_an_index(method: str) -> None:
    """Flax writes the new value of a variable as ``array.at[...].set(value)``."""

    def update(x: jax.Array) -> jax.Array:
        return getattr(jnp.sin(x).at[...], method)(x)

    def gradient(x: jax.Array) -> jax.Array:
        return jax.grad(lambda x: (update(x) ** 2).sum())(x)

    def layers(x: jax.Array) -> jax.Array:
        return lax.scan(lambda x, _: (update(x) - gradient(x), None), x, length=2)[0]

    x = _X[0] / 10
    assert_matches_jax(gradient, x)
    assert_matches_jax(layers, x)
    assert_matches_jax(jax.vmap(layers), x, specs=[("B", 4)])


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize(
    "read",
    [
        lambda x, i: x[i],
        lambda x, i: x[:, i],
        lambda x, i: x[i, i],
        lambda x, i: x[i + 1],
        lambda x, i: jnp.nan_to_num(jnp.take(x, i + 1, axis=0)),
    ],
)
def test_derivative_of_a_read_outside_the_array(
    read: Callable[..., Any], known: bool
) -> None:
    rows = np.array([0, 5, -1, -9, 0], np.int32)

    def gradient(x: jax.Array, rows: jax.Array) -> jax.Array:
        return jax.grad(lambda x: (read(x, rows) ** 2).sum())(x)

    if known:
        assert_matches_jax(lambda x: gradient(x, jnp.asarray(rows)), _X[0])
    else:
        assert_matches_jax(gradient, _X[0], rows)


@pytest.mark.parametrize("opset", [23, 24])
@pytest.mark.parametrize("start", [-9, -1, 0, 2, 9])
def test_dynamic_update_slice_keeps_the_window_inside(start: int, opset: int) -> None:
    if opset == 24 and ort.__version__.startswith("1.24."):
        pytest.skip("ONNX Runtime 1.24 has no kernel for TensorScatter")

    def write(cache: jax.Array, new: jax.Array, start: jax.Array) -> jax.Array:
        return lax.dynamic_update_slice(cache, new, (0, start, 0))

    cache, new = np.zeros((2, 5, 3), np.float32), np.ones((2, 2, 3), np.float32)
    model = assert_matches_jax(write, cache, new, np.int32(start), opset=opset)
    assert ("TensorScatter" in _operators(model)) == (opset == 24)
    assert len(_operators(model)) <= 14
    assert_matches_jax(
        write,
        cache,
        new,
        np.int32(start),
        specs=[("B", 5, 3), ("B", 2, 3), jax.ShapeDtypeStruct((), np.int32)],
        opset=opset,
    )


@pytest.mark.parametrize("mode", ["clip", "fill"])
@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint32])
def test_updates_with_positions_of_any_type(dtype: type[np.integer], mode: str) -> None:
    # An axis can be longer than the largest number of the type.
    size = 40_000 if dtype is np.int16 else 300
    limits = np.iinfo(dtype)
    positions = np.array([0, 3, 100, limits.max, limits.min], dtype)

    def write(x: jax.Array, positions: jax.Array) -> jax.Array:
        numbers = lax.ScatterDimensionNumbers((), (0,), (0,))
        ones = jnp.ones(positions.shape, x.dtype)
        return lax.scatter_add(x, positions[:, None], ones, numbers, mode=mode)

    given = jax.ShapeDtypeStruct(positions.shape, dtype)
    for shape in ((size,), ("N",)):
        x = np.arange(size, dtype=np.float32)
        assert_matches_jax(write, x, positions, specs=[shape, given])
