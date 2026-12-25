# tests/extra_tests/faithful/test_calculated_sizes.py

"""Calls whose sizes, bounds or parameters are not known numbers during the export."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import jax
from jax import lax, nn
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from jax2onnx import onnx_function, to_onnx
from tests.extra_tests.helpers.runtime import assert_matches_jax, run_onnx


def _assert_matches_for_all_sizes(
    function: Callable[[jax.Array], Any],
    shape: Sequence[int | str],
    *sizes: Sequence[int],
) -> onnx.ModelProto:
    """Export once with unknown sizes, and run the model with arrays of all ``sizes``."""
    model = to_onnx(function, [tuple(shape)])
    onnx.checker.check_model(model, full_check=True)
    for size in sizes:
        x = np.random.default_rng(0).normal(size=size).astype(np.float32)
        expected = jax.tree.leaves(function(jnp.asarray(x)))
        for got, want in zip(run_onnx(model, [x]), expected, strict=True):
            assert (got.dtype, got.shape) == (want.dtype, want.shape)
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    return model


def _merge_and_split(x: jax.Array) -> jax.Array:
    rows = jnp.reshape(x, (-1, x.shape[-1]))
    return jnp.reshape(jnp.tanh(rows), x.shape)


def _heads(x: jax.Array) -> jax.Array:
    batch, length, features = x.shape
    heads = jnp.reshape(x, (batch, length, 2, features // 2))
    result = nn.dot_product_attention(heads, heads, heads, is_causal=True)
    return jnp.reshape(result, x.shape)


@pytest.mark.parametrize(
    "function",
    [
        _merge_and_split,
        _heads,
        lambda x: jnp.reshape(x, (x.shape[0] * x.shape[1], -1)),
        lambda x: jnp.reshape(x, (x.shape[0] * 2, x.shape[1], 2)),
        lambda x: jnp.reshape(jnp.concatenate([x, x]), (2, *x.shape)),
        lambda x: jnp.full((x.shape[0], x.shape[1] * 2), 7.0) + x[:, :1, 0],
        lambda x: jnp.full((x.shape[1], 4), x[0]),
        lambda x: x[..., 0] * jnp.linspace(-1.0, 1.0, x.shape[1] + 1)[1:],
        lambda x: nn.one_hot(jnp.argmax(x, axis=1), x.shape[1]),
        lambda x: jnp.stack([x[0, :, 0], jnp.arange(x.shape[1])]),
        lambda x: lax.fori_loop(0, x.shape[1], lambda i, s: s * 0.5 + x[:, i], x[:, 0]),
        lambda x: jax.vmap(lambda y: jnp.reshape(jnp.ravel(y), y.shape))(x),
    ],
)
def test_sizes_calculated_from_unknown_ones(
    function: Callable[[jax.Array], jax.Array],
) -> None:
    _assert_matches_for_all_sizes(function, ("B", "T", 4), (2, 5, 4), (3, 1, 4))


@pytest.mark.parametrize(
    "size",
    [
        lambda n: (n + 1) ** 2,
        lambda n: n * n + 2 * n,
        lambda n: n**3 + 3 * n,
        lambda n: (n // 2) ** 2 + 2 * (n // 2),
    ],
)
def test_powers_and_multiples_of_an_unknown_size(size: Callable[[Any], Any]) -> None:
    """``N^2`` and ``2*N`` must not be taken for the same number."""

    def in_one_expression(x: jax.Array) -> jax.Array:
        return jnp.arange(size(x.shape[0])) + x.sum()

    def in_two_expressions(x: jax.Array) -> tuple[jax.Array, ...]:
        n = x.shape[0]
        return jnp.arange(2 * n), jnp.arange(n * n), x.sum() * (n**3 - 3 * n)

    _assert_matches_for_all_sizes(in_one_expression, ("N",), (4,), (7,), (1,))
    _assert_matches_for_all_sizes(in_two_expressions, ("N",), (4,), (7,), (1,))


def _windows(x: jax.Array) -> jax.Array:
    batch, height, width, features = x.shape
    x = x.reshape(batch, height // 4, 4, width // 2, 2, features)
    return x.transpose(0, 1, 3, 2, 4, 5).reshape(-1, 8, features)


@onnx_function
def _windows_in_a_function(x: jax.Array) -> jax.Array:
    return _windows(x) * 2


def _windows_in_a_loop(x: jax.Array) -> jax.Array:
    start = jnp.zeros_like(_windows(x))
    return lax.fori_loop(0, 3, lambda i, total: total + _windows(x + i), start)


@pytest.mark.parametrize(
    "function",
    [
        _windows,
        lambda x: _windows_in_a_function(x),
        _windows_in_a_loop,
        lambda x: lax.cond(x.sum() > 0, _windows, lambda x: -_windows(x), x),
        lambda x: jnp.stack(jnp.split(x, 2, axis=1)),
        lambda x: x.mean(axis=1) * (x.shape[1] // 4),
        lambda x: jax.grad(lambda x: (_windows(x) ** 3).sum())(x),
    ],
)
def test_an_axis_can_be_a_multiple_of_an_unknown_size(
    function: Callable[[jax.Array], jax.Array],
) -> None:
    shape = ("B", "4*H", "2*W", 3)
    _assert_matches_for_all_sizes(function, shape, (2, 4, 6, 3), (1, 12, 2, 3))


def test_an_axis_can_have_one_more_entry_than_an_unknown_size() -> None:
    def function(x: jax.Array) -> jax.Array:
        steps = jnp.arange(x.shape[1] - 1)
        return (x[:, 1:] - x[:, :-1]) * steps

    model = _assert_matches_for_all_sizes(function, ("B", "2*T + 1"), (2, 7), (1, 3))
    assert "2*T + 1" in str(model.graph.input[0].type)


def test_an_unknown_size_is_the_difference_of_two_axes() -> None:
    """The mask covers old and new tokens. No array has an axis for the new ones alone."""

    def function(mask: jax.Array, old: jax.Array) -> jax.Array:
        new = mask.shape[1] - old.shape[1]
        return jnp.arange(new) * mask[:, -new:] + old.sum(axis=1, keepdims=True)

    model = to_onnx(function, [("B", "P + T"), ("B", "P")])
    for size, old_size in (((2, 7), (2, 4)), ((1, 3), (1, 2))):
        mask, old = np.ones(size, np.float32), np.ones(old_size, np.float32)
        (result,) = run_onnx(model, [mask, old])
        np.testing.assert_array_equal(result, function(mask, old))


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32])
def test_sizes_overflow_in_small_types_as_in_jax(dtype: type[np.integer]) -> None:
    def last(x: jax.Array) -> jax.Array:
        return x[jnp.asarray(x.shape[0]).astype(dtype) - 1]

    for size in (5, 200):
        assert_matches_jax(last, np.arange(size, dtype=np.float32), specs=[("N",)])


def test_a_size_without_an_axis_is_named() -> None:
    def function(x: jax.Array) -> jax.Array:
        return x.sum() * jnp.arange(x.shape[0]).reshape(-1, 2).shape[0]

    model = to_onnx(function, [("2*N",)])
    np.testing.assert_allclose(run_onnx(model, [np.ones(6, np.float32)])[0], 18.0)
    with pytest.raises(ValueError, match="needs the size 'M', but no array has"):
        to_onnx(lambda x: x.sum() * (x.shape[0] // x.shape[1]), [("N*M", "N")])


_POSITIONS = np.random.default_rng(1).normal(size=(1, 16, 4)).astype(np.float32)


@pytest.mark.parametrize(
    "function",
    [
        lambda x: x + jnp.asarray(_POSITIONS)[:, : x.shape[1]],
        lambda x: x + lax.dynamic_slice_in_dim(_POSITIONS, 0, x.shape[1], axis=1),
        lambda x: jnp.pad(x, ((0, 0), (0, 16 - x.shape[1]), (0, 0))),
        lambda x: jnp.zeros((x.shape[0], 16, 4)).at[:, : x.shape[1]].set(x),
    ],
)
def test_a_program_can_need_a_largest_size(
    function: Callable[[jax.Array], jax.Array],
) -> None:
    """The caller promises with ``jax.export`` that a sequence has at most 16 entries."""
    shape = jax.export.symbolic_shape("B, T, 4", constraints=["T <= 16"])
    model = to_onnx(function, [jax.ShapeDtypeStruct(shape, np.float32)])
    for length in (16, 5, 1):
        x = np.random.default_rng(0).normal(size=(2, length, 4)).astype(np.float32)
        (result,) = run_onnx(model, [x])
        np.testing.assert_allclose(result, function(jnp.asarray(x)), rtol=1e-6)


@pytest.mark.parametrize(
    "function",
    [
        lambda x, n: lax.fori_loop(0, n, lambda i, s: s * 0.5 + x[i], 0.0),
        lambda x, n: lax.fori_loop(n - 2, n, lambda i, s: s + i * x, x),
        lambda x, n: lax.fori_loop(n, 2, lambda i, s: s + x[i], 0.0),
        lambda x, n: lax.fori_loop(
            0, n, lambda i, s: lax.fori_loop(0, i, lambda j, s: s + x[j], s), 0.0
        ),
        lambda x, n: jax.vmap(
            lambda n: lax.fori_loop(0, n, lambda i, s: s + x[i], 0.0)
        )(jnp.stack([n, n + 1])),
    ],
)
def test_loops_with_calculated_bounds(function: Callable[..., jax.Array]) -> None:
    x = np.arange(1, 7, dtype=np.float32)
    assert_matches_jax(function, x, np.int32(4))


def test_attention_with_a_calculated_scale() -> None:
    x = np.random.default_rng(0).normal(size=(2, 3, 1, 4)).astype(np.float32)

    def attend(x: jax.Array, scale: jax.Array) -> jax.Array:
        return nn.dot_product_attention(x, x, x, scale=jnp.exp(scale))

    assert_matches_jax(attend, x, np.float32(0.3), rtol=1e-5, atol=1e-6)


def test_a_causal_mask_is_stored_once_for_all_heads() -> None:
    x = np.random.default_rng(0).normal(size=(2, 3, 8, 4)).astype(np.float32)
    model = assert_matches_jax(
        lambda x: nn.dot_product_attention(x, x, x, is_causal=True),
        x,
        rtol=1e-5,
        atol=1e-6,
    )
    masks = [
        tuple(tensor.dims)
        for tensor in model.graph.initializer
        if tensor.data_type == onnx.TensorProto.BOOL
    ]
    assert masks == [(1, 1, 3, 3)]


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_stack_converts_the_arrays_to_a_common_type(axis: int) -> None:
    arrays = [
        np.array([1.5, -2.0, 0.0], np.float16),
        np.array([1, 2, 3], np.int32),
        np.array([True, False, True]),
    ]
    assert_matches_jax(lambda *xs: jnp.stack(xs, axis=axis), *arrays)
    assert_matches_jax(lambda x, i, b: jnp.stack([b, i], axis=axis), *arrays)
    assert_matches_jax(lambda x, i, b: jnp.stack([i[0], 2, 2.5]), *arrays)


@pytest.mark.parametrize("arrays", [[], [None, np.ones(2)], [[1, 2], [3, 4]]])
def test_stack_refuses_the_arguments_that_jax_refuses(arrays: list[Any]) -> None:
    with pytest.raises((TypeError, ValueError)) as expected:
        jnp.stack(arrays)
    with pytest.raises(expected.type) as error:
        to_onnx(lambda x: jnp.stack(arrays) * x, [()])
    assert str(error.value) == str(expected.value)
