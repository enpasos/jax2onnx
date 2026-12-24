# tests/extra_tests/faithful/test_weak_types.py

"""Numbers and arrays of numbers adopt the dtype of the arrays they meet.

JAX calls such dtypes weak: ``x * jnp.full((2,), 2.0)`` keeps the dtype of ``x``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from jax2onnx import to_onnx
from jax2onnx.converter.conversion_api import _activate_plugin_worlds
from jax2onnx.plugins.plugin_system import import_all_plugins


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
