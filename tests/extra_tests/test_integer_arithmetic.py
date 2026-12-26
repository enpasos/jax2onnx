# tests/extra_tests/test_integer_arithmetic.py

"""Exported integer arithmetic gives the results of JAX for every input."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import onnx_function, to_onnx

SIGNED = ("int8", "int16", "int32", "int64")
UNSIGNED = ("uint8", "uint16", "uint32", "uint64")
DIVISIONS: dict[str, Callable[..., Any]] = {
    "lax.div": lambda x, y: lax.div(x, y),
    "lax.rem": lambda x, y: lax.rem(x, y),
    "floor_divide": lambda x, y: jnp.floor_divide(x, y),
    "remainder": lambda x, y: jnp.remainder(x, y),
    "fmod": lambda x, y: jnp.fmod(x, y),
    "divmod": lambda x, y: jnp.divmod(x, y),
}


@pytest.fixture(autouse=True)
def _wide_types() -> Any:
    with jax.enable_x64(True):
        yield


def _export(
    function: Callable[..., Any], *arguments: Any, **options: Any
) -> onnx.ModelProto:
    model = to_onnx(function, arguments, **options)
    onnx.checker.check_model(model, full_check=True)
    return model


def _run(model: onnx.ModelProto, *arguments: np.ndarray) -> Sequence[np.ndarray]:
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    names = [value.name for value in session.get_inputs()]
    return session.run(None, dict(zip(names, arguments, strict=True)))


def _assert_same_as_jax(
    function: Callable[..., Any], model: onnx.ModelProto, *arguments: Any
) -> None:
    expected = jax.tree.leaves(function(*map(jnp.asarray, arguments)))
    results = _run(model, *map(np.asarray, arguments))
    for want, got in zip(expected, results, strict=True):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)


def _edge_values(dtype: str) -> np.ndarray:
    limits = np.iinfo(dtype)
    values = {limits.min, limits.min + 1, 0, 1, 2, 7, limits.max - 1, limits.max}
    if limits.min < 0:
        values |= {-7, -2, -1}
    return np.asarray(sorted(values), dtype)


@pytest.mark.parametrize("dtype", [*SIGNED, *UNSIGNED])
@pytest.mark.parametrize("name", DIVISIONS)
def test_division_of_edge_values(name: str, dtype: str) -> None:
    division = DIVISIONS[name]
    values = _edge_values(dtype)
    x, y = (grid.ravel() for grid in np.meshgrid(values, values))
    _assert_same_as_jax(division, _export(division, x, y), x, y)


@pytest.mark.parametrize("dtype", SIGNED)
@pytest.mark.parametrize("name", DIVISIONS)
def test_division_of_single_numbers(name: str, dtype: str) -> None:
    """Without vector instructions, the processor traps on an overflow."""
    division = DIVISIONS[name]
    smallest = np.iinfo(dtype).min
    model = _export(division, *2 * [np.zeros((), dtype)])
    for x, y in ((smallest, -1), (smallest, 0), (7, 0), (0, 0), (-7, 2)):
        _assert_same_as_jax(division, model, np.asarray(x, dtype), np.asarray(y, dtype))


def _in_scan(x: jax.Array, y: jax.Array) -> Any:
    return lax.scan(lambda x, y: (lax.div(x, y), lax.rem(x, y)), x, y)


def _in_while(x: jax.Array, y: jax.Array) -> Any:
    return lax.while_loop(
        lambda state: state[0] < 2,
        lambda state: (state[0] + 1, lax.div(state[1], y[0])),
        (0, x),
    )[1]


def _in_cond(x: jax.Array, y: jax.Array) -> Any:
    return lax.cond(y[0] < 1, lambda: lax.div(x, y[0]), lambda: lax.rem(x, y[1]))


@onnx_function
def _divide(x: jax.Array, y: jax.Array) -> jax.Array:
    return jnp.stack([lax.div(x, y), lax.rem(x, y)])


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize(
    "function",
    [_in_scan, _in_while, _in_cond, lambda x, y: _divide(x, y[0])],
    ids=["scan", "while", "cond", "function"],
)
def test_division_in_a_nested_graph(function: Callable[..., Any], dtype: str) -> None:
    x = np.asarray(np.iinfo(dtype).min, dtype)
    model = _export(function, x, np.zeros(2, dtype))
    for divisors in ((-1, -1), (0, 3), (2, 0)):
        _assert_same_as_jax(function, model, x, np.asarray(divisors, dtype))


@pytest.mark.parametrize("divisor", [3, 1, -2])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_division_by_a_safe_constant_needs_one_node(dtype: str, divisor: int) -> None:
    def divide(x: jax.Array) -> jax.Array:
        return lax.div(x, jnp.asarray(divisor, dtype))

    x = _edge_values(dtype)
    model = _export(divide, x)
    assert [node.op_type for node in model.graph.node] == ["Div"]
    _assert_same_as_jax(divide, model, x)


@pytest.mark.parametrize("dtype", ["int16", "int32", "int64", "uint32"])
@pytest.mark.parametrize(
    "division", [lambda x: x // 3, lambda x: x % 3, lambda x: divmod(x, 3)]
)
def test_division_by_a_number_in_the_program(
    division: Callable[..., Any], dtype: str
) -> None:
    """JAX converts the 3 and compares it with zero before the division."""
    x = _edge_values(dtype)
    model = _export(division, x)
    _assert_same_as_jax(division, model, x)
    names = [name for node in model.graph.node for name in node.output]
    assert not [name for name in names if "divisor" in name]


OPERATORS: dict[str, Callable[..., Any]] = {
    "remainder": lambda x, y: x % y,
    "quotient": lambda x, y: x // y,
}


def _node_types(model: onnx.ModelProto) -> list[str]:
    return [node.op_type for node in model.graph.node]


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
@pytest.mark.parametrize("name", OPERATORS)
def test_operators_for_every_known_divisor(name: str, dtype: str) -> None:
    limits = np.iinfo(dtype)
    x = np.arange(limits.min, limits.max + 1).astype(dtype)[:, None]
    for divisors in (range(limits.min, -1), range(1, limits.max + 1)):
        if divisors:
            known = np.asarray(divisors, dtype)

            def divide(x: jax.Array, known: np.ndarray = known) -> Any:
                return OPERATORS[name](x, jnp.asarray(known))

            model = _export(divide, x)
            _assert_same_as_jax(divide, model, x)
            assert len(model.graph.node) == (1 if name == "remainder" else 5) or (
                dtype == "uint8" and _node_types(model) == ["Div"]
            )


@pytest.mark.parametrize("dtype", ["int16", "int32", "int64", "uint32", "uint64"])
@pytest.mark.parametrize("divisor", [1, 3, 4, 1000, -2, -3, -1000])
@pytest.mark.parametrize("name", OPERATORS)
def test_operators_for_large_numbers(name: str, divisor: int, dtype: str) -> None:
    if divisor < 0 and dtype in UNSIGNED:
        pytest.skip("JAX refuses the divisor")
    limits = np.iinfo(dtype)
    near = np.arange(1200, dtype=dtype)
    x = np.concatenate(
        [limits.min + near, near, limits.max - near, _edge_values(dtype)]
    )
    if dtype in SIGNED:
        x = np.concatenate([x, -near])
    model = _export(lambda x: OPERATORS[name](x, divisor), x)
    _assert_same_as_jax(lambda x: OPERATORS[name](x, divisor), model, x)
    if name == "remainder":
        assert _node_types(model) == ["Mod"]


def test_operators_for_symbolic_sizes() -> None:
    def divide(x: jax.Array, i: jax.Array) -> Any:
        return i % x.shape[0], i // x.shape[0], divmod(i, 2 * x.shape[0] + 1)

    i = np.arange(-20, 20, dtype=np.int32)
    specs = [jax.ShapeDtypeStruct(("B", 2), np.float32), i]
    model = to_onnx(divide, specs)
    assert not {"Where", "Sign"} & set(_node_types(model))
    for size in (1, 3, 7):
        _assert_same_as_jax(divide, model, np.zeros((size, 2), np.float32), i)


def test_quotients_of_positions_need_no_correction() -> None:
    def divide(x: jax.Array) -> Any:
        row, column = divmod(jnp.argmax(x), 5)
        return row, column, jnp.ravel(x)[(jnp.argmin(x) % 4) // 2]

    x = np.asarray(np.random.default_rng(0).normal(size=(4, 5)), np.float32)
    model = _export(divide, x)
    _assert_same_as_jax(divide, model, x)
    assert not {"Sub", "Where", "Clip"} & set(_node_types(model))


def test_known_quotients_become_constant_indices() -> None:
    def read(x: jax.Array) -> jax.Array:
        return x[jnp.arange(6) % 4] + x[jnp.arange(6) // 2]

    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    model = _export(read, x)
    _assert_same_as_jax(read, model, x)
    assert _node_types(model) == ["Gather", "Gather", "Add"]


@pytest.mark.parametrize("name", ["remainder", "floor_divide"])
def test_a_function_can_have_the_name_of_an_operator(name: str) -> None:
    def add(x: jax.Array, y: jax.Array) -> jax.Array:
        return x + y

    add.__name__ = name
    x = np.arange(4, dtype=np.int32)
    model = _export(lambda x: jax.jit(add)(x, 3), x)
    _assert_same_as_jax(lambda x: jax.jit(add)(x, 3), model, x)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("divisor", [1.0, 0.1, 6.2831855, 1e30, np.inf, -0.7, 0.0])
def test_remainders_of_floats(divisor: float, dtype: str) -> None:
    if dtype == "float16" and divisor == 1e30:
        pytest.skip("The number is too large")
    special = [0.0, -0.0, 1.0, -1.0, 0.3, -0.3, 1e4, -1e4, np.inf, -np.inf, np.nan]
    random = np.random.default_rng(0).uniform(-20, 20, 500)
    x = np.asarray([*special, *random], dtype)
    model = _export(lambda x: x % divisor, x)
    expected = np.asarray(jnp.asarray(x) % divisor)
    (actual,) = _run(model, x)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    known = ~np.isnan(expected)
    np.testing.assert_array_equal(
        np.signbit(actual)[known], np.signbit(expected)[known]
    )
    if dtype != "float16" and divisor > 0:
        assert _node_types(model) == ["Mod", "Less", "Add", "Where"]


@pytest.mark.parametrize("divisor", [0, -1])
@pytest.mark.parametrize("name", DIVISIONS)
def test_division_by_an_unsafe_constant(name: str, divisor: int) -> None:
    def divide(x: jax.Array) -> Any:
        return DIVISIONS[name](x, jnp.asarray(divisor, x.dtype))

    for x in _edge_values("int32"):
        _assert_same_as_jax(divide, _export(divide, x), x)


def test_division_of_a_constant() -> None:
    def divide(y: jax.Array) -> Any:
        return lax.div(jnp.int32(7), y), lax.div(jnp.int32(-(2**31)), y)

    y = np.asarray(-1, np.int32)
    model = _export(divide, y)
    for value in (-1, 0, 2):
        _assert_same_as_jax(divide, model, np.asarray(value, np.int32))


@pytest.mark.parametrize("in_axes", [(0, 0), (0, None), (None, 0)])
def test_batched_division(in_axes: tuple[int | None, int | None]) -> None:
    divide = jax.vmap(DIVISIONS["divmod"], in_axes=in_axes)
    values = np.asarray([-(2**31), -7, 0, 7], np.int32)
    x, y = (values if axis == 0 else values[0] for axis in in_axes)
    y = y if in_axes[1] is None else np.asarray([-1, 0, 2, -3], np.int32)
    _assert_same_as_jax(divide, _export(divide, x, y), x, y)


@pytest.mark.parametrize("dtype", [*SIGNED, *UNSIGNED, "bool"])
@pytest.mark.parametrize(
    "product",
    [
        lambda x: jnp.prod(x),
        lambda x: jnp.prod(x, axis=1),
        lambda x: jnp.prod(x, axis=(0, 1), keepdims=True),
        lambda x: jnp.prod(x, axis=0, dtype=jnp.int16),
    ],
    ids=["all", "rows", "keepdims", "int16"],
)
def test_products_wrap_around(product: Callable[..., Any], dtype: str) -> None:
    if dtype == "bool":
        x = np.asarray([[True, False, True], [True, True, True]])
    else:
        limits = np.iinfo(dtype)
        x = np.asarray(
            [[limits.max, 2, 3], [limits.min, 5, 1], [limits.max // 3, 7, 11]], dtype
        )
    _assert_same_as_jax(product, _export(product, x), x)


@pytest.mark.parametrize("size", [0, 1, 2, 7])
@pytest.mark.parametrize("axes", [(), (0,), (1,), (0, 1)])
def test_reduce_prod_of_any_size(size: int, axes: tuple[int, ...]) -> None:
    def product(x: jax.Array) -> jax.Array:
        return lax.reduce_prod(x, axes)

    x = np.arange(3, 3 + 2 * size, dtype=np.int32).reshape(2, size) * 65537
    _assert_same_as_jax(product, _export(product, x), x)


def test_product_over_a_symbolic_size() -> None:
    def product(x: jax.Array) -> jax.Array:
        return jnp.prod(x, axis=0)

    model = to_onnx(product, [jax.ShapeDtypeStruct(("B", 2), jnp.int32)])
    for size in (0, 1, 5):
        x = np.arange(1, 1 + 2 * size, dtype=np.int32).reshape(size, 2) * 65537
        _assert_same_as_jax(product, model, x)


@pytest.mark.parametrize("dtype", [*SIGNED, *UNSIGNED, "bool"])
def test_selection_of_every_type(dtype: str) -> None:
    values = np.asarray([True, False]) if dtype == "bool" else _edge_values(dtype)

    def select(condition: jax.Array, x: jax.Array, y: jax.Array) -> Any:
        return lax.select(condition, x, y), jnp.where(condition, x, y)

    condition = np.arange(values.size) % 2 == 0
    arguments = (condition, values, values[::-1].copy())
    _assert_same_as_jax(select, _export(select, *arguments), *arguments)


SMALL_OPERATIONS: dict[str, Callable[..., Any]] = {
    "maximum": lambda x: lax.max(x, x[::-1]),
    "minimum": lambda x: lax.min(x, x[::-1]),
    "less": lambda x: lax.lt(x, x[::-1]),
    "reduce_max": lambda x: lax.reduce_max(x, (0,)),
    "reduce_min": lambda x: lax.reduce_min(x, (0,)),
    "argmax": lambda x: jnp.argmax(x),
    "argmin": lambda x: jnp.argmin(x),
    "cumsum": lambda x: lax.cumsum(x),
    "sort": lambda x: lax.sort(x),
    "scatter_add": lambda x: x.at[jnp.array([0, 0, 1])].add(x[:3]),
}


@pytest.mark.parametrize("dtype", [*SIGNED, *UNSIGNED])
@pytest.mark.parametrize("name", SMALL_OPERATIONS)
def test_operations_of_every_integer_type(name: str, dtype: str) -> None:
    if dtype == "uint64" and name in {
        "reduce_max",
        "reduce_min",
        "argmax",
        "argmin",
        "sort",
    }:
        pytest.skip("ONNX Runtime has no kernel for uint64")
    operation = SMALL_OPERATIONS[name]
    x = np.random.default_rng(0).permutation(_edge_values(dtype))
    _assert_same_as_jax(operation, _export(operation, x), x)


@pytest.mark.parametrize(
    "draw",
    [
        lambda key: jax.random.permutation(key, 10),
        lambda key: jax.random.permutation(key, jnp.arange(12).reshape(6, 2)),
        lambda key: jax.random.choice(key, 10, (4,), replace=False),
    ],
    ids=["range", "rows", "choice"],
)
def test_random_order(draw: Callable[..., Any]) -> None:
    model = _export(draw, np.zeros(2, np.uint32), prng_mode="threefry")
    for seed in range(3):
        key = np.asarray(jax.random.key_data(jax.random.key(seed)))
        _assert_same_as_jax(draw, model, key)


@pytest.mark.parametrize("shift", [lax.shift_left, lax.shift_right_logical])
@pytest.mark.parametrize("name", SIGNED + UNSIGNED)
def test_shifts_by_the_bit_width_or_more(shift: Any, name: str) -> None:
    info = np.iinfo(name)
    amounts = np.asarray([0, 1, info.bits, info.bits + 1, info.max], name)
    values = np.full(5, info.max, name)
    functions: tuple[Callable[..., Any], ...] = (
        lambda x: shift(x, x),
        lambda x: shift(x, jnp.asarray(amounts)),
        lambda x: shift(x, jnp.asarray(3, name)),
    )
    models = [_export(function, values) for function in functions]
    for function, model in zip(functions, models, strict=True):
        _assert_same_as_jax(function, model, values)
        _assert_same_as_jax(function, model, amounts)
    # A constant amount below the bit width needs no further nodes.
    assert "Less" not in {node.op_type for node in models[-1].graph.node}


@pytest.mark.parametrize("shape", [(3, 4), ("B", 4), (0, 4)])
@pytest.mark.parametrize("axis", [None, 0, 1, (0, 1)])
@pytest.mark.parametrize("dtype", ["bool", "uint8", "int8", "int16"])
def test_a_sum_that_cannot_overflow_is_one_operator(
    dtype: str, axis: Any, shape: tuple[Any, ...]
) -> None:
    x = np.zeros((3 if shape[0] == "B" else shape[0], 4), dtype)
    x[1:] = True if dtype == "bool" else np.iinfo(dtype).max
    for keepdims in (False, True):
        function = lambda x: jnp.sum(x, axis=axis, keepdims=keepdims)  # noqa: E731
        model = _export(function, jax.ShapeDtypeStruct(shape, dtype))
        _assert_same_as_jax(function, model, x)
        operators = {node.op_type for node in model.graph.node}
        bounded = dtype == "bool" or isinstance(shape[0], int) or axis == 1
        assert ("ReduceSum" in operators) == bounded
        assert ("CumSum" in operators) != bounded
