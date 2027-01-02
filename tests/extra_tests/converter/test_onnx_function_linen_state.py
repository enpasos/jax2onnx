# tests/extra_tests/converter/test_onnx_function_linen_state.py

"""Functions create and change the variables of Flax Linen modules as in JAX.

A module can count its calls, keep a cache or store the results of its layers. In an
exported model, the new values are more results of its ONNX function.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import itertools
from typing import Any

from flax import linen as nn, nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import onnx_function, to_onnx

_X = np.linspace(-1, 1, 12, dtype=np.float32).reshape(3, 4)
_KEY = jax.random.key(3)
_COLLECTIONS = ["stats", "intermediates"]


def _check(
    program: Callable[..., Any], *inputs: Any, flags: Sequence[str] = ()
) -> onnx.ModelProto:
    """Export ``program`` and compare all results with JAX for all values of the flags."""
    model = to_onnx(
        program,
        list(jax.eval_shape(lambda *values: values, *inputs)),
        input_params=dict.fromkeys(flags, True) or None,
        prng_mode="threefry",
    )
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    names = [value.name for value in session.get_inputs()]
    assert set(flags) <= set(names)
    arrays = [name for name in names if name not in flags]
    feeds = dict(zip(arrays, map(np.asarray, jax.tree.leaves(inputs)), strict=True))
    for values in itertools.product((False, True), repeat=len(flags)):
        chosen = dict(zip(flags, values))
        expected = jax.tree.leaves(program(*inputs, **chosen))
        numbers = {name: np.asarray(value) for name, value in chosen.items()}
        for actual, wanted in zip(
            session.run(None, {**feeds, **numbers}), expected, strict=True
        ):
            assert actual.dtype == wanted.dtype
            assert actual.shape == wanted.shape
            np.testing.assert_allclose(actual, wanted, rtol=1e-5, atol=1e-5)
    return model


def _results(model: onnx.ModelProto, name: str) -> list[list[str]]:
    """The results of the functions with this name, in the order of their calls."""
    return [list(f.output) for f in model.functions if f.name == name]


@onnx_function
class _Counter(nn.Module):
    """Count the calls and add up the inputs."""

    @nn.compact
    def __call__(self, x: jax.Array, double: bool = True) -> jax.Array:
        count = self.variable("stats", "count", lambda: jnp.zeros(()))
        total = self.variable("stats", "total", lambda: jnp.zeros((4,)))
        count.value = count.value + 1
        total.value = total.value + x.sum(0)
        return jnp.where(double, 2 * x, x) * count.value + total.value


@onnx_function
class _Nested(nn.Module):
    """Keep the last input in a dictionary, together with an integer."""

    @nn.compact
    def __call__(self, x: jax.Array, double: bool = True) -> jax.Array:
        last = self.variable(
            "stats", "last", lambda: {"x": jnp.zeros(4), "calls": (jnp.int32(0),)}
        )
        x = jnp.where(double, 2 * x, x) - last.value["x"]
        last.value = {"x": x[0], "calls": (last.value["calls"][0] + 1,)}
        return x


@onnx_function
class _Sow(nn.Module):
    """Store the results of a layer."""

    @nn.compact
    def __call__(self, x: jax.Array, double: bool = True) -> jax.Array:
        y = nn.Dense(4)(jnp.where(double, 2 * x, x))
        self.sow("intermediates", "y", y)
        self.sow("intermediates", "y", 2 * y)
        return jnp.tanh(y)


@onnx_function
class _Setup(nn.Module):
    """Functions in a function, and a variable that ``setup`` creates."""

    def setup(self) -> None:
        self.sow_twice = _Sow()
        self.counter = _Counter()
        self.scale = self.variable("stats", "scale", lambda: jnp.ones(()))

    def __call__(self, x: jax.Array, double: bool = True) -> jax.Array:
        self.scale.value = self.scale.value / 2
        x = self.sow_twice(self.counter(x), double)
        return self.sow_twice(x) * self.scale.value


@onnx_function
class _If(nn.Module):
    """Python code reads the flag."""

    @nn.compact
    def __call__(self, x: jax.Array, double: bool = True) -> jax.Array:
        count = self.variable("stats", "count", lambda: jnp.zeros(()))
        count.value = count.value + 1
        if double:
            x = 2 * x
            self.sow("intermediates", "x", x)
        return x * count.value


@onnx_function
class _Reader(nn.Module):
    """Read a variable without a change."""

    @nn.compact
    def __call__(self, x: jax.Array, double: bool = True) -> jax.Array:
        scale = self.variable("stats", "scale", lambda: jnp.full((), 0.5))
        return jnp.where(double, 2 * x, x) * scale.value


class _Net(nn.Module):
    block: Callable[..., nn.Module]
    calls: int = 2

    @nn.compact
    def __call__(self, x: jax.Array, **flags: bool) -> jax.Array:
        block = self.block(name="block")
        for _ in range(self.calls):
            x = block(x, **flags)
        return self.block(name="other")(x, **flags)


def _applied(
    net: nn.Module, given: bool = True, mutable: Sequence[str] = _COLLECTIONS
) -> Callable[..., Any]:
    """A program that returns the result of ``net`` and its new variables."""
    variables = net.init(_KEY, _X)
    if not given:
        variables = {"params": variables.get("params", {})}

    def program(x: jax.Array, **flags: bool) -> Any:
        return net.apply(variables, x, mutable=list(mutable), **flags)

    return program


@pytest.mark.parametrize("given", [True, False], ids=["given", "new"])
@pytest.mark.parametrize("calls", [1, 3])
@pytest.mark.parametrize("block", [_Counter, _Nested, _Sow, _Setup, _If, _Reader])
def test_functions_return_new_variables(
    block: type[nn.Module], calls: int, given: bool
) -> None:
    model = _check(_applied(_Net(block, calls), given), _X)
    assert _results(model, block.__name__)


@pytest.mark.parametrize("given", [True, False], ids=["given", "new"])
@pytest.mark.parametrize("block", [_Counter, _Nested, _Sow, _Setup, _Reader])
def test_functions_with_a_flag_return_new_variables(
    block: type[nn.Module], given: bool
) -> None:
    _check(_applied(_Net(block), given), _X, flags=["double"])


def test_a_change_that_nobody_reads_is_no_result() -> None:
    program = _applied(_Net(_Counter))
    model = _check(lambda x: program(x)[0], _X)
    # The second call reads what the first one changed.
    results = [["out_0", "count", "total"], ["out_0"], ["out_0"]]
    assert _results(model, "_Counter") == results


def test_new_values_have_the_names_of_the_variables() -> None:
    model = _check(_applied(_Net(_Setup)), _X)
    first, second, _ = (f for f in model.functions if f.name == "_Setup")
    state = ["scale", "counter.count", "counter.total"]
    assert list(first.input) == ["x"]
    assert list(first.output)[:4] == ["out_0", *state]
    assert list(second.input) == ["x", *state]
    call = model.graph.node[0]
    assert call.name == "block"
    assert list(call.output)[:4] == ["block/out_0", *(f"block/{n}" for n in state)]


def test_changes_of_modules_around_the_function() -> None:
    """A function that is no module calls modules, also one from outside of it."""

    class Net(nn.Module):
        @nn.compact
        def __call__(self, x: jax.Array) -> jax.Array:
            count = self.variable("stats", "calls", lambda: jnp.zeros(()))
            counter, layer = _Counter(name="counter"), nn.Dense(4)

            @onnx_function
            def block(x: jax.Array) -> jax.Array:
                count.value = count.value + 1
                return layer(counter(x)) * count.value

            return block(block(x)) + counter(x)

    model = _check(_applied(Net()), _X)
    first, _ = _results(model, "block")
    assert first == ["out_0", "counter.count", "counter.total", "calls"]


@pytest.mark.parametrize("transform", [nn.remat, nn.jit])
@pytest.mark.parametrize("block", [_Counter, _Nested, _Sow])
def test_transformed_modules(
    transform: Callable[[Any], Any], block: type[nn.Module]
) -> None:
    model = _check(_applied(_Net(transform(block))), _X)
    assert any(block.__name__ in function.name for function in model.functions)


def _stacked() -> Any:
    axes = {"params": 0, "stats": 0}
    return nn.vmap(_Counter, variable_axes=axes, split_rngs={"params": True})()


class _Step(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
        x = _Counter(name="counter")(x) / 10
        return x, x.sum()


def test_functions_under_vmap() -> None:
    _check(_applied(_stacked()), _X)


@pytest.mark.parametrize("carried", [True, False], ids=["carried", "stacked"])
def test_functions_in_a_loop(carried: bool) -> None:
    kind = {"variable_carry": "stats"} if carried else {"variable_axes": {"stats": 0}}
    net = nn.scan(_Step, split_rngs={"params": False}, length=3, **kind)()
    shape = () if carried else (3,)
    start = {"count": jnp.ones(shape), "total": jnp.ones((*shape, 4))}
    variables = {"stats": {"counter": start}}
    model = _check(lambda x: net.apply(variables, x, None, mutable=["stats"]), _X)
    assert _results(model, "_Counter")


@onnx_function
class _Decoder(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        attention = nn.MultiHeadDotProductAttention(2, decode=True, name="attention")
        return x + attention(nn.LayerNorm()(x))


_CACHE = ("cached_key", "cached_value", "cache_index")


def test_decoding_with_a_cache() -> None:
    """The cache is an input and an output of the model."""
    net = _Net(_Decoder, calls=1)
    variables = net.init(_KEY, jnp.ones((1, 5, 8)))

    def step(cache: Any, token: jax.Array) -> Any:
        given = {"params": variables["params"], "cache": cache}
        return net.apply(given, token, mutable=["cache"])

    token = np.linspace(-1, 1, 8, dtype=np.float32).reshape(1, 1, 8)
    cache = jax.tree.map(np.asarray, variables["cache"])
    model = _check(step, cache, token)
    names = {f"attention.{name}" for name in _CACHE}
    for function in model.functions:
        assert names <= set(function.input)
        assert {f"{name}_1" for name in names} == set(function.output[1:])
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    # Every step continues with the cache that the model returned.
    expected = actual = cache
    for number in range(4):
        feeds = [*jax.tree.leaves(actual), token * number]
        inputs = {v.name: a for v, a in zip(session.get_inputs(), feeds, strict=True)}
        result, *new = session.run(None, inputs)
        wanted, changed = step(expected, token * number)
        expected = changed["cache"]
        actual = jax.tree.unflatten(jax.tree.structure(expected), new)
        np.testing.assert_allclose(result, wanted, atol=1e-5)
        jax.tree.map(
            lambda a, b: np.testing.assert_allclose(a, b, atol=1e-5), actual, expected
        )


def test_results_of_all_layers() -> None:
    """Flax stores the results with ``sow`` when a module has been called."""
    net = _Net(_Setup)
    variables = net.init(_KEY, _X)

    def program(x: jax.Array) -> Any:
        return net.apply(variables, x, capture_intermediates=True, mutable=_COLLECTIONS)

    assert _results(_check(program, _X), "_Setup")


def test_an_export_leaves_the_variables_of_a_bound_module() -> None:
    net = _Net(_Setup)
    variables = net.init(_KEY, _X)
    bound = net.bind(variables, mutable=_COLLECTIONS)
    bound(_X)
    before = jax.tree.map(np.asarray, bound.variables)

    def program(x: jax.Array) -> Any:
        return bound(x), bound.variables["stats"]

    first = to_onnx(program, [_X.shape])
    assert not any(
        isinstance(a, jax.core.Tracer) for a in jax.tree.leaves(bound.variables)
    )
    jax.tree.map(np.testing.assert_array_equal, before, bound.variables)
    assert first.SerializeToString() == to_onnx(program, [_X.shape]).SerializeToString()
    session = ort.InferenceSession(
        first.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    expected = jax.tree.leaves(program(_X))
    # The new state comes after the results.
    actual = session.run(None, {"in_0": _X})[: len(expected)]
    for value, wanted in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, wanted, rtol=1e-5, atol=1e-5)


@onnx_function
class _HoldsObject(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        self.variable("stats", "last", lambda: None).value = nnx.Dict(x=x)
        return 2 * x


def test_a_variable_cannot_hold_a_new_object() -> None:
    with pytest.raises(NotImplementedError, match="'last' holds a new object"):
        to_onnx(_applied(_HoldsObject()), [_X.shape])
