# tests/extra_tests/faithful/test_array_reads.py

"""Reads of array windows with ``lax.gather`` and ``x[indices]``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax, op_types

_TABLE = np.arange(12, dtype=np.float32).reshape(4, 3)
_POSITIONS = np.array([0, 5, -1, -9, 3], np.int32)


def _random_gather(
    seed: int,
) -> tuple[np.ndarray, np.ndarray, lax.GatherDimensionNumbers, list[int]]:
    """An operand, start indices, and a layout of the windows."""
    generator = np.random.default_rng(seed)
    shape = generator.integers(1, 5, generator.integers(1, 5)).tolist()
    axes = generator.permutation(len(shape)).tolist()
    shared = tuple(sorted(axes[: generator.integers(0, min(3, len(axes)))]))
    axes = [axis for axis in axes if axis not in shared]
    named = tuple(axes[: generator.integers(1, len(axes) + 1)])
    collapsed = tuple(sorted(axis for axis in named if generator.random() < 0.6))
    sizes = []
    for axis, size in enumerate(shape):
        if axis in (*collapsed, *shared):
            sizes.append(1)
        elif axis in named or generator.random() < 0.2:
            sizes.append(int(generator.integers(1, size + 1)))
        else:
            sizes.append(size)
    # The indices list the shared axes in any order, between axes of their own.
    counted: list[int | None] = [*shared, *[None] * generator.integers(0, 3)]
    counted = [counted[index] for index in generator.permutation(len(counted))]
    batch = [
        int(generator.integers(1, 4)) if axis is None else shape[axis]
        for axis in counted
    ]
    windows = len(shape) - len(collapsed) - len(shared)
    rank = len(batch) + windows
    numbers = lax.GatherDimensionNumbers(
        offset_dims=tuple(sorted(generator.permutation(rank)[:windows].tolist())),
        collapsed_slice_dims=collapsed,
        start_index_map=named,
        operand_batching_dims=shared,
        start_indices_batching_dims=tuple(counted.index(axis) for axis in shared),
    )
    x = generator.permutation(int(np.prod(shape))).reshape(shape).astype(np.float32)
    indices = generator.integers(-2, 6, (*batch, len(named)), dtype=np.int32)
    return x, indices, numbers, sizes


@pytest.mark.parametrize("seed", range(40))
def test_gather_with_any_layout_matches_jax(seed: int) -> None:
    x, indices, numbers, sizes = _random_gather(seed)
    mode = list(lax.GatherScatterMode)[seed % 2]
    assert mode.name in {"CLIP", "FILL_OR_DROP"}

    def gather(x: jax.Array, indices: Any) -> jax.Array:
        return lax.gather(x, indices, numbers, sizes, mode=mode)

    assert_matches_jax(gather, x, indices)
    assert_matches_jax(lambda x: gather(x, indices), x)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint32, np.int16])
@pytest.mark.parametrize("mode", ["clip", "fill"])
def test_type_of_the_positions(dtype: Any, mode: str) -> None:
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    positions = np.array([2, 0, np.iinfo(dtype).max], dtype)
    assert_matches_jax(lambda x, i: jnp.take(x, i, axis=0, mode=mode), x, positions)


def test_complex_fill_value() -> None:
    x = np.arange(6, dtype=np.float32).reshape(3, 2)

    def read(x: jax.Array, positions: Any) -> tuple[jax.Array, jax.Array]:
        values = lax.complex(x, -x).at[positions].get(mode="fill", fill_value=1 + 2j)
        return values.real, values.imag

    assert_matches_jax(read, x, np.array([1, 7], np.int32))


def test_binary_search_in_a_batch() -> None:
    generator = np.random.default_rng(0)
    table = np.sort(generator.normal(size=(5, 9)), axis=1).astype(np.float32)
    values = generator.normal(size=(5, 4)).astype(np.float32)
    search = jax.vmap(jax.jit(lambda table, x: jnp.searchsorted(table, x)))
    assert_matches_jax(lambda table, x: search(table, x), table, values)
    interpolate = jax.vmap(jax.jit(lambda table, x: jnp.interp(x, table, table**2)))
    assert_matches_jax(lambda table, x: interpolate(table, x), table, values, rtol=1e-5)


def test_windows_of_a_batch_with_a_symbolic_size() -> None:
    x = np.arange(120, dtype=np.float32).reshape(4, 5, 6)
    starts = np.array([[0, 1], [2, 9], [-3, 2], [1, 1]], np.int32)

    def crop(image: jax.Array, start: jax.Array) -> jax.Array:
        return lax.dynamic_slice(image, start, (2, 3))

    assert_matches_jax(
        lambda x, starts: jax.vmap(crop)(x, starts),
        x,
        starts,
        specs=[("B", 5, 6), jax.ShapeDtypeStruct(("B", 2), np.int32)],
    )


def _sum_of_repeated_reads(x: jax.Array, i: jax.Array) -> jax.Array:
    return lax.scan(lambda total, _: (total + x[i].sum(), total), 0.0, length=3)[0]


def _read_rows(x: jax.Array, rows: jax.Array) -> jax.Array:
    """Read elements at positions that are joined to rows without ``x[i, j]``."""
    numbers = lax.GatherDimensionNumbers((), (0, 1), (0, 1))
    return lax.gather(x, rows, numbers, (1, 1), mode="promise_in_bounds")


@pytest.mark.parametrize(
    "read",
    [
        lambda x, i: x[i],
        lambda x, i: x[:, i],
        lambda x, i: x[i, i],
        lambda x, i: x[i[:, None], i],
        lambda x, i: x[i, 1],
        lambda x, i: x[jnp.abs(i) + 1],
        lambda x, i: x[i.astype(np.uint8)],
        lambda x, i: x.astype(np.int16)[i.astype(np.int16)],
        lambda x, i: x.at[i].get(mode="clip"),
        lambda x, i: jnp.take(x, i, axis=1, mode="clip"),
        lambda x, i: jax.vmap(lambda row: row[i])(x),
        lambda x, i: jax.jit(lambda i: x[i])(i),
        _sum_of_repeated_reads,
        lambda x, i: lax.scan(lambda i, _: (i + 1, x[i]), i, length=3)[1],
        lambda x, i: _read_rows(x, jnp.stack([i, 1 - i], axis=1)),
        lambda x, i: _read_rows(x, jnp.stack([i[:2] % 4, i[2:4]])),
    ],
)
def test_positions_outside_read_the_nearest_element(
    read: Callable[..., Any],
) -> None:
    assert_matches_jax(read, _TABLE, _POSITIONS)
    assert_matches_jax(lambda x: read(x, jnp.asarray(_POSITIONS)), _TABLE)
    assert_matches_jax(
        read,
        _TABLE,
        _POSITIONS,
        specs=[("B", 3), jax.ShapeDtypeStruct(_POSITIONS.shape, np.int32)],
    )


@pytest.mark.parametrize(
    "read",
    [
        lambda x, i: x[i],
        lambda x, i: x[:, i],
        lambda x, i: jax.vmap(lambda i: x[i])(i),
        lambda x, i: jax.vmap(lambda row: row[i])(x),
    ],
)
def test_reads_need_one_operator_to_stay_inside(read: Callable[..., Any]) -> None:
    model = assert_matches_jax(read, _TABLE, _POSITIONS)
    assert [node.op_type for node in model.graph.node] == ["Clip", "Gather"]


_SEQUENCES = np.arange(24, dtype=np.float32).reshape(2, 3, 4)


@pytest.mark.parametrize(
    ("read", "x", "positions", "operators"),
    [
        (
            lambda x, i: jax.vmap(lambda row, i: row[i])(x, i),
            _TABLE,
            [0, 7, 1, 2],
            ["Clip", "Reshape", "GatherElements", "Squeeze"],
        ),
        (
            lambda x, i: jax.vmap(lambda row, i: row[i])(x, i),
            _TABLE,
            [[0, 7], [1, 1], [2, 0], [-9, 1]],
            ["Clip", "GatherElements"],
        ),
        (
            lambda x, i: jax.vmap(lambda row, i: row[i])(x, i),
            _SEQUENCES,
            [[0, 7, 1], [-9, 2, 1]],
            ["Clip", "Reshape", "GatherND"],
        ),
        (
            # The last token of each sequence.
            lambda x, n: jax.vmap(lambda row, n: row[n - 1])(x, n),
            _SEQUENCES,
            [2, 3],
            ["Sub", "Clip", "Reshape", "GatherND"],
        ),
    ],
)
def test_reads_of_a_batch_need_few_operators(
    read: Callable[..., Any], x: np.ndarray, positions: Any, operators: list[str]
) -> None:
    for lengths in (x.shape, ("B", *x.shape[1:])):
        positions = np.asarray(positions, np.int32)
        specs = [
            jax.ShapeDtypeStruct(lengths, x.dtype),
            jax.ShapeDtypeStruct((lengths[0], *positions.shape[1:]), np.int32),
        ]
        model = assert_matches_jax(read, x, positions, specs=specs)
        actual = [node.op_type for node in model.graph.node if node.op_type != "Cast"]
        # Older versions of JAX write two layout changes, which become one Unsqueeze.
        assert [name.replace("Unsqueeze", "Reshape") for name in actual] == operators


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize(
    "positions",
    [
        lambda x: jnp.argmax(x, axis=0),
        lambda x: jnp.argsort(x[:, 0]),
        lambda x: jnp.arange(x.shape[0]),
        lambda x: lax.top_k(x[:, 0], 2)[1][:, None],
        lambda x: jnp.minimum(jnp.argmin(x, axis=0), 1).astype(np.uint8),
        lambda x: jnp.where(x[:, 0] > 2, 3, -4),
        lambda x: x[:, 0].astype(jnp.int32) % 4,
        lambda x: jnp.argmax(x, axis=0) // 2,
    ],
)
def test_valid_positions_need_no_limits(
    positions: Callable[..., Any], x64: bool
) -> None:
    for read in (lambda x: x[positions(x)], lambda x: jnp.take(x, positions(x), 0)):
        with jax.enable_x64(x64):
            operators = op_types(assert_matches_jax(read, _TABLE))
        assert not operators & {"Clip", "Max"}, operators


@pytest.mark.parametrize(
    "read",
    [
        lambda x, i: x[i],
        lambda x, i: x[i, jnp.argmax(x, axis=0)[:1]],
        lambda x, i: jnp.take(x, i, axis=0, mode="clip"),
        lambda x, i: jax.grad(lambda x: (x[i] ** 2).sum())(x),
    ],
)
def test_int64_positions_are_shortened_as_in_jax(read: Callable[..., Any]) -> None:
    positions = [1, -1, 9, -9, 2**31, 2**32 - 1, 2**32 + 1, 1 - 2**32]
    with jax.enable_x64():
        assert_matches_jax(read, _TABLE, np.array(positions, np.int64))


@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int32, np.uint8, bool])
@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_take_along_axis(axis: int, dtype: Any) -> None:
    x = np.arange(24).reshape(2, 3, 4).astype(dtype)
    shape = [2, 3, 4]
    shape[axis] = 5
    positions = np.random.default_rng(0).integers(-6, 6, shape, dtype=np.int32)

    def read(x: jax.Array, positions: jax.Array) -> jax.Array:
        return jnp.take_along_axis(x, positions, axis)

    model = assert_matches_jax(read, x, positions)
    if dtype in (np.float32, np.int32):
        # With 64-bit types enabled, JAX converts the positions first.
        operators = [
            node.op_type for node in model.graph.node if node.op_type != "Cast"
        ]
        assert operators == ["Clip", "Equal", "GatherElements", "Where"]
    assert_matches_jax(lambda x: read(x, jnp.asarray(positions)), x)
    names = ["A", "B", "C"]
    names[axis] = "K"
    specs = [
        jax.ShapeDtypeStruct(("A", "B", "C"), dtype),
        jax.ShapeDtypeStruct(tuple(names), np.int32),
    ]
    assert_matches_jax(read, x, positions, specs=specs)


def test_take_along_axis_of_valid_positions() -> None:
    def read(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        best = jnp.argmax(x, axis=1, keepdims=True)
        largest = lax.top_k(x, 2)[1]
        return (
            jnp.take_along_axis(x, best, axis=1),
            jnp.take_along_axis(-x, largest, axis=-1),
        )

    operators = op_types(assert_matches_jax(read, _TABLE))
    assert "GatherElements" in operators
    assert not operators & {"Clip", "Equal", "Where"}


@pytest.mark.parametrize(
    "read",
    [
        lambda x, i: x.at[i].get(mode="fill", fill_value=7),
        lambda x, i: x.at[:, i].get(mode="fill", fill_value=-1),
        lambda x, i: jax.vmap(lambda v, k: v.at[k].get(mode="fill"))(x, i[:4]),
        lambda x, i: jax.vmap(lambda k: jnp.take(x, k + 1, axis=1))(i),
        lambda x, i: x.at[i[1]].get(mode="fill", fill_value=2),
        lambda x, i: jnp.take(x + 1j * x, i - 1, axis=0),
    ],
)
def test_reads_that_fill_missing_positions(read: Callable[..., Any]) -> None:
    assert_matches_jax(read, _TABLE, _POSITIONS)


@pytest.mark.parametrize("dtype", [np.int16, np.int32])
def test_reads_with_a_table_of_pairs(dtype: type[np.integer]) -> None:
    pairs = jnp.array([[0, 1], [3, 2], [1, 1]], dtype)
    numbers = lax.GatherDimensionNumbers((), (0, 1), (0, 1))
    assert_matches_jax(lambda x: lax.gather(x, pairs, numbers, (1, 1)), _TABLE)
    assert_matches_jax(lambda x: x[pairs[:, 0], pairs[:, 1]], _TABLE)
    assert_matches_jax(lambda x: x[pairs], _TABLE)


@pytest.mark.parametrize("axis", [0, 1])
def test_take_marks_calculated_positions_outside(axis: int) -> None:
    assert_matches_jax(
        lambda x, i: jnp.take(x, i + 1, axis=axis), _TABLE, _POSITIONS, atol=0
    )
