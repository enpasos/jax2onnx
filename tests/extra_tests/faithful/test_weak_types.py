# tests/extra_tests/faithful/test_weak_types.py

"""Numbers and arrays of numbers adopt the dtype of the arrays they meet.

JAX calls such dtypes weak: ``x * jnp.full((2,), 2.0)`` keeps the dtype of ``x``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from jax2onnx import to_onnx
from jax2onnx.converter.conversion_api import _activate_plugin_worlds
from jax2onnx.plugins.plugin_system import import_all_plugins
from tests.extra_tests.helpers.runtime import assert_matches_jax


def _twos() -> jax.Array:
    return jnp.full((2,), 2.0)


def _ints() -> jax.Array:
    return jnp.full((2,), 2)


_PROGRAMS: dict[str, Callable[[jax.Array], Any]] = {
    "full": lambda x: x * _twos(),
    "updated": lambda x: x * _twos().at[0].set(3.0),
    "clip": lambda x: x * jnp.clip(2.0, 0.0, 1.0),
    "relu": lambda x: x * jax.nn.relu(2.0),
    "sigmoid": lambda x: x + jax.nn.sigmoid(_twos()),
    "stack": lambda x: x * jnp.stack([jnp.asarray(1.0), jnp.asarray(2.0)]),
    "unstack": lambda x: x * jnp.unstack(_twos())[0],
    "reshape": lambda x: x * jnp.reshape(_twos(), (1, 2))[0],
    "product": lambda x: x @ _twos(),
    "inner": lambda x: jnp.inner(_twos(), x),
    "vdot": lambda x: jnp.vdot(x, _twos()),
    "einsum": lambda x: x * jnp.einsum("i,i->", _twos(), _twos()),
    "where": lambda x: x * jnp.where(x > 0, 1.0, 0.0),
    "exp": lambda x: x * jnp.exp(_twos()),
    "maximum": lambda x: x * jnp.maximum(_twos(), 1.0),
    "sqrt": lambda x: x / jnp.sqrt(x.shape[0]),
    "ints": lambda x: x * jnp.maximum(_ints(), 1),
    "interp": lambda x: jnp.interp(_twos(), x, x),
}


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("name", _PROGRAMS)
def test_numbers_adopt_the_dtype_of_the_input(name: str, x64: bool, dtype: str) -> None:
    if (name, dtype) == ("interp", "bfloat16"):
        pytest.skip("jnp.interp does not accept bfloat16 in JAX 0.8")
    program = _PROGRAMS[name]
    spec = jax.ShapeDtypeStruct((2,), dtype)
    with jax.enable_x64(x64):
        expected = jax.eval_shape(program, spec).dtype
        model = to_onnx(program, [spec])
    onnx.checker.check_model(model, full_check=True)
    actual = onnx.helper.tensor_dtype_to_np_dtype(
        model.graph.output[0].type.tensor_type.elem_type
    )
    assert actual == expected
    if name != "interp":
        assert expected == np.dtype(jnp.dtype(dtype))


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("x64", [False, True])
def test_a_number_does_not_replace_the_plugin_of_interp(
    x64: bool, dtype: str, tmp_path: Path
) -> None:
    """A patch that gives the result another dtype than JAX declines the call."""
    calls = tmp_path / "calls.txt"
    with jax.enable_x64(x64):
        to_onnx(
            lambda x: jnp.interp(0.5, x, x),
            [jax.ShapeDtypeStruct((3,), dtype)],
            record_primitive_calls_file=str(calls),
        )
    assert "jax.numpy.interp" in calls.read_text()


@pytest.mark.parametrize("operand", [_twos, _ints, lambda: 2.0, lambda: 2])
def test_patched_functions_return_the_weak_types_of_jax(
    operand: Callable[[], Any],
) -> None:
    import_all_plugins()
    unary = "abs sqrt square negative sign floor exp log tanh cbrt real nan_to_num"
    binary = "add multiply subtract divide power maximum minimum arctan2 floor_divide"
    creation = "full_like zeros_like ones_like asarray array copy ravel"
    calls: list[tuple[str, Callable[[], Any]]] = [
        (name, lambda name=name: getattr(jnp, name)(operand()))
        for name in f"{unary} {creation}".split()
        if name != "full_like"
    ]
    calls += [
        (name, lambda name=name: getattr(jnp, name)(operand(), 2))
        for name in f"{binary} full_like".split()
    ]
    calls += [
        (name, lambda name=name: getattr(jax.nn, name)(operand()))
        for name in ("relu", "softplus", "soft_sign", "log_sigmoid", "hard_tanh")
    ]

    def results() -> dict[str, tuple[Any, bool]]:
        found = {}
        for name, call in calls:
            (output,) = jax.make_jaxpr(call)().jaxpr.outvars
            found[name] = (output.aval.dtype, bool(output.aval.weak_type))
        return found

    expected = results()
    with _activate_plugin_worlds():
        assert results() == expected


def test_a_weak_type_adds_no_node() -> None:
    model = to_onnx(lambda x: jnp.exp(_twos()), [(2,)])
    assert "Identity" not in [node.op_type for node in model.graph.node]
    assert "Cast" not in [node.op_type for node in model.graph.node]


def test_functions_of_the_user_run_once() -> None:
    calls = []

    def body(index: jax.Array, value: jax.Array) -> jax.Array:
        calls.append(index)
        return value + 1.0

    def program(x: jax.Array) -> jax.Array:
        calls.clear()
        return x * jax.lax.fori_loop(0, 3, body, 1.0)

    jax.eval_shape(program, jax.ShapeDtypeStruct((2,), jnp.float32))
    expected = len(calls)
    to_onnx(program, [(2,)])
    assert len(calls) == expected


@pytest.mark.parametrize("function", [jnp.unstack, jnp.frexp, jnp.modf, jnp.divmod])
def test_several_results_keep_their_container(function: Callable[..., Any]) -> None:
    name = function.__name__
    extra = (2.0,) if name == "divmod" else ()

    def program(x: jax.Array) -> Any:
        results = getattr(jnp, name)(x, *extra)
        assert isinstance(results, tuple)
        return results

    to_onnx(program, [(2,)])


_FLOAT_CALLS: dict[str, Callable[[Any, Any], Any]] = {
    "arctan2": lambda a, b: jnp.arctan2(a, b),
    "clip": lambda a, b: jnp.clip(a, b, 3.0),
    "copysign": lambda a, b: jnp.copysign(a, b),
    "floor_divide": lambda a, b: jnp.floor_divide(a, b),
    "fmod": lambda a, b: jnp.fmod(a, b),
    "hypot": lambda a, b: jnp.hypot(a, b),
    "remainder": lambda a, b: jnp.remainder(a, b),
    "squareplus": lambda a, b: jax.nn.squareplus(a, b),
}
_INTEGER_CALLS: dict[str, Callable[[Any, Any], Any]] = {
    "bitwise_and": lambda a, b: jnp.bitwise_and(a, b),
    "bitwise_left_shift": lambda a, b: jnp.bitwise_left_shift(a, b),
    "bitwise_or": lambda a, b: jnp.bitwise_or(a, b),
    "bitwise_right_shift": lambda a, b: jnp.bitwise_right_shift(a, b),
    "bitwise_xor": lambda a, b: jnp.bitwise_xor(a, b),
    "clip": lambda a, b: jnp.clip(a, b, 4),
    "floor_divide": lambda a, b: jnp.floor_divide(a, b),
    "fmod": lambda a, b: jnp.fmod(a, b),
    "left_shift": lambda a, b: jnp.left_shift(a, b),
    "right_shift": lambda a, b: jnp.right_shift(a, b),
}


@pytest.mark.parametrize("number_first", [False, True])
@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize(
    ("name", "dtype"),
    [(name, dtype) for name in _FLOAT_CALLS for dtype in ("float16", "float32")]
    + [(name, dtype) for name in _INTEGER_CALLS for dtype in ("int8", "int32")],
)
def test_a_number_beside_an_array(
    name: str, dtype: str, x64: bool, number_first: bool
) -> None:
    integers = dtype.startswith("int")
    call = (_INTEGER_CALLS if integers else _FLOAT_CALLS)[name]
    number = 2 if integers else 0.5
    x = np.asarray([1, 3, 2, 4] if integers else [0.75, 2.5, 1.25, 0.6], dtype=dtype)
    with jax.enable_x64(x64):
        assert_matches_jax(
            (
                (lambda x: call(number, x))
                if number_first
                else (lambda x: call(x, number))
            ),
            x,
        )


@pytest.mark.parametrize(
    "bounds", [(0.5, 2.5), (None, 1.5), (0.5, None), (np.float32(0.5), 3)]
)
def test_integers_between_fractional_bounds(bounds: tuple[Any, Any]) -> None:
    """The result was an integer, and the bounds lost their fraction."""
    x = np.asarray([0, 1, 2, 3], dtype=np.int32)
    assert_matches_jax(lambda x: jnp.clip(x, *bounds), x)


@pytest.mark.parametrize("name", ["celu", "elu", "leaky_relu"])
def test_learned_activation_parameters(name: str) -> None:
    x = np.linspace(-2.0, 2.0, 6, dtype=np.float32).reshape(2, 3)
    slope = np.asarray([0.2, 0.5, 1.5], dtype=np.float32)
    assert_matches_jax(lambda x, a: getattr(jax.nn, name)(x, a), x, slope)


@pytest.mark.parametrize(
    "name", "celu elu gelu hard_tanh leaky_relu relu relu6 selu softplus".split()
)
def test_activations_of_integers(name: str) -> None:
    x = np.asarray([-3, -1, 0, 2, 7], dtype=np.int32)
    assert_matches_jax(lambda x: getattr(jax.nn, name)(x), x)


def test_operators_keep_their_methods() -> None:
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert_matches_jax(lambda x: jnp.add.reduce(x, axis=1), x)
    assert_matches_jax(lambda x: jnp.multiply.outer(x[0], x[1]), x)


def test_masks_that_jax_accepts_only_outside_a_trace() -> None:
    mask = np.asarray([True, False, True])
    x = np.arange(6, dtype=np.float32).reshape(3, 2)
    assert_matches_jax(lambda x: jnp.compress(mask, x, axis=0), x)
