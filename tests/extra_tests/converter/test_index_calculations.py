# tests/extra_tests/converter/test_index_calculations.py

"""Index calculations that the conversion evaluates instead of exporting them."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from flax import nnx
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import to_onnx
from jax2onnx._compat.jax import Literal
from jax2onnx.converter.index_calculations import calculate, is_index_calculation
from tests.extra_tests.helpers.runtime import assert_matches_jax

_X = np.arange(24, dtype=np.float32).reshape(2, 3, 4)

_CALCULATIONS: dict[str, Callable[..., Any]] = {
    "arithmetic": lambda a, b: (a + b, a - b, a * b, -a, lax.max(a, b), lax.min(a, b)),
    "comparisons": lambda a, b: (a < b, a <= b, a > b, a >= b, a == b, a != b),
    "bits": lambda a, b: (a & b, a | b, ~a),
    "selection": lambda a, b: lax.select(a < b, a, b),
    "conversion": lambda a, b: (a.astype(jnp.uint8), (a > b).astype(jnp.int8)),
    "shapes": lambda a, b: (
        lax.reshape(a, (3, 2)),
        lax.expand_dims(a, (1,)),
        lax.squeeze(a[:1], (0,)),
        lax.broadcast_in_dim(a, (2, 4, 3), (0, 2)),
        lax.transpose(a, (1, 0)),
    ),
    "positions": lambda a, b: (
        lax.rev(a, (1,)),
        lax.slice(a, (0, 1), (2, 3), (1, 2)),
        lax.concatenate([a, b], 1),
        lax.broadcasted_iota(jnp.int32, (2, 3), 1),
    ),
}


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.uint16, np.uint32])
@pytest.mark.parametrize("name", list(_CALCULATIONS))
def test_calculations_match_jax(name: str, dtype: Any) -> None:
    generator, limits = np.random.default_rng(0), np.iinfo(dtype)
    inputs = [
        generator.integers(limits.min, limits.max, (2, 3), dtype, endpoint=True)
        for _ in range(2)
    ]
    closed = jax.make_jaxpr(_CALCULATIONS[name])(*inputs)
    values = dict(zip(closed.jaxpr.invars, inputs, strict=True))
    for eqn in closed.jaxpr.eqns:
        assert is_index_calculation(eqn), eqn.primitive
        operands = [
            np.asarray(
                atom.val if isinstance(atom, Literal) else values[atom], atom.aval.dtype
            )
            for atom in eqn.invars
        ]
        expected = np.asarray(eqn.primitive.bind(*operands, **eqn.params))
        actual = calculate(eqn, operands)
        assert actual is not None and actual[0].dtype == expected.dtype
        np.testing.assert_array_equal(actual[0], expected)
        values[eqn.outvars[0]] = expected


@pytest.mark.parametrize(
    ("function", "operators"),
    [
        (lambda x: x[jnp.array([1, 0])], ["Gather"]),
        (lambda x: x[:, jnp.array([2, -1])], ["Gather"]),
        (lambda x: x[..., jnp.array([[2, 0], [1, 3]])], ["Gather"]),
        (lambda x: x[jnp.array([1, 0]), jnp.array([2, 0])], ["GatherND"]),
        (lambda x: jnp.take(x, jnp.array([2, 0]), axis=1), ["Gather"]),
        (lambda x: x[:, (jnp.arange(4) + 1) % 3], ["Gather"]),
        (lambda x: x[0][jnp.tril_indices(3)], ["Slice", "Squeeze", "GatherND"]),
        (lambda x: x[jnp.unravel_index(jnp.array([1, 5]), (2, 3))], ["GatherND"]),
        (lambda x: x[:, jnp.nonzero(jnp.array([3, 0, 1]), size=2)[0]], ["Gather"]),
        (lambda x: x[:, jnp.argsort(jnp.array([2, 0, 1]))], ["Gather"]),
    ],
)
def test_constant_indices_leave_only_the_selection(
    function: Callable[..., Any], operators: list[str]
) -> None:
    for _ in range(2):  # A later export in the same process gives the same graph.
        model = assert_matches_jax(function, _X)
        assert [node.op_type for node in model.graph.node] == operators


def test_int32_indices_need_no_conversion() -> None:
    model = assert_matches_jax(
        lambda x, ids: jnp.take(x, ids, axis=1), _X, np.array([2, 0], np.int32)
    )
    assert [node.op_type for node in model.graph.node] == ["Gather"]


def test_large_and_symbolic_results_stay_operations() -> None:
    model = to_onnx(lambda x: x[jnp.arange(100_000) % 7], [(8,)])
    assert len(model.SerializeToString()) < 5_000
    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    assert_matches_jax(lambda x: x[jnp.arange(x.shape[0]) // 2], x, specs=[("B", 3)])


class _Permuted(nnx.Module):
    def __init__(self) -> None:
        self.order = nnx.Variable(jnp.array([2, 0, 1]))
        self.reverse = nnx.Variable(jnp.array([-1, -2, -3]))

    def __call__(self, x: jax.Array) -> jax.Array:
        return x[self.order.value][self.reverse.value]


def test_index_arrays_of_a_model_keep_their_names() -> None:
    model = assert_matches_jax(_Permuted(), np.arange(3, dtype=np.float32))
    names = [initializer.name for initializer in model.graph.initializer]
    assert "order" in names  # Its entries needed no normalization.
    assert [node.op_type for node in model.graph.node] == ["Gather", "Gather"]
