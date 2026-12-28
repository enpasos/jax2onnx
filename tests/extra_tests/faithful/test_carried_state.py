# tests/extra_tests/faithful/test_carried_state.py

"""State that a Flax NNX model changes goes from one run to the next."""

from __future__ import annotations

from collections.abc import Callable
import functools
from pathlib import Path
from typing import Any

from flax import linen as nn
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import optax
import pytest

from jax2onnx import (
    StateInput,
    UnfaithfulExportError,
    allclose,
    onnx_function,
    to_onnx,
)
from jax2onnx.converter.state_inputs import StateCaptureError
from tests.extra_tests.helpers.runtime import assert_runs_match_jax

_INPUTS = [
    np.random.default_rng(seed).normal(size=(4, 3)).astype(np.float32)
    for seed in range(4)
]


def _names(values: Any) -> list[str]:
    return [value.name for value in values]


class _Count(nnx.Module):
    """Counts its calls in a variable."""

    def __init__(self) -> None:
        self.calls = nnx.Variable(jnp.zeros((), jnp.int32))

    def __call__(self, x: jax.Array) -> jax.Array:
        self.calls[...] += 1
        return x * self.calls[...]


class _PythonCount(nnx.Module):
    """Counts its calls in a Python number."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, x: jax.Array) -> jax.Array:
        self.calls += 1
        return x * self.calls


class _Difference(nnx.Module):
    """Keeps its input for the next call."""

    def __init__(self) -> None:
        self.last = nnx.Variable(jnp.zeros((4, 3)))

    def __call__(self, x: jax.Array) -> jax.Array:
        result = x - self.last[...]
        self.last[...] = x
        return result


class _Record(nnx.Module):
    """Stores a value that it does not need again."""

    def __init__(self) -> None:
        self.largest = nnx.Variable(jnp.zeros(3))

    def __call__(self, x: jax.Array) -> jax.Array:
        self.largest[...] = x.max(axis=0)
        return x * 2


class _Several(nnx.Module):
    """Has state in a tuple, in a dictionary of a variable, and in numbers of NumPy."""

    def __init__(self) -> None:
        self.pair = nnx.data((jnp.zeros(3), {"b": jnp.ones(3), "a": 2.0}))
        self.cache = nnx.Cache({"sum": jnp.zeros(3)})
        self.scale = np.float32(1.5)

    def __call__(self, x: jax.Array) -> jax.Array:
        first, rest = self.pair
        self.pair = nnx.data((rest["b"] + x[0], {"b": first, "a": rest["a"] / 2}))
        self.cache.value = {"sum": self.cache["sum"] * 0.5 + x.sum(axis=0)}
        self.scale = self.scale * 0.5
        return x * self.pair[0] + self.cache["sum"] * rest["a"] + self.scale


class _Key(nnx.Module):
    """Splits its own random key in every call."""

    def __init__(self, key: jax.Array) -> None:
        self.key = nnx.Variable(key)

    def __call__(self, x: jax.Array) -> jax.Array:
        self.key.value, key = jax.random.split(self.key.value)
        return x + jax.random.normal(key, x.shape)


class _Complex(nnx.Module):
    def __init__(self) -> None:
        self.phase = nnx.Variable(jnp.ones(3, jnp.complex64))

    def __call__(self, x: jax.Array) -> jax.Array:
        self.phase[...] = self.phase[...] * (0.6 + 0.8j)
        return x * self.phase[...].real


class _Jit(nnx.Module):
    def __init__(self) -> None:
        self.block = _Count()

    @nnx.jit
    def __call__(self, x: jax.Array) -> jax.Array:
        return nnx.remat(lambda block, x: block(x) + 1)(self.block, x)


class _Shared(nnx.Module):
    """Reaches the same module through two attributes."""

    def __init__(self) -> None:
        self.first = self.second = _Count()

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.second(self.first(x))


class _Layers(nnx.Module):
    """Has one state for each layer that it scans over."""

    def __init__(self) -> None:
        @nnx.vmap(in_axes=0, out_axes=0)
        def create(start: jax.Array) -> nnx.Cache:
            return nnx.Cache(jnp.full(3, start))

        self.totals = create(jnp.arange(4.0))

    def __call__(self, x: jax.Array) -> jax.Array:
        @nnx.scan(in_axes=(0, nnx.Carry), out_axes=nnx.Carry)
        def layer(total: nnx.Cache, x: jax.Array) -> jax.Array:
            total[...] = total[...] * 0.5 + x.sum(axis=0)
            return x * 0.5 + total[...]

        return layer(self.totals, x)


@onnx_function
class _FunctionMemory(nnx.Module):
    """An ONNX function with a cache, a number, and a dictionary."""

    def __init__(self) -> None:
        self.cache = nnx.Cache(jnp.zeros(3))
        self.calls = 0
        self.table = nnx.data({"last": jnp.zeros(3)})

    def __call__(self, x: jax.Array) -> jax.Array:
        self.cache[...] = self.cache[...] * 0.5 + x[0]
        self.calls += 1
        result = x * self.cache[...] + self.calls - self.table["last"]
        self.table["last"] = x[-1]
        return result


class _Functions(nnx.Module):
    def __init__(self) -> None:
        self.first, self.second = _FunctionMemory(), _FunctionMemory()

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.second(self.first(x)) + self.first(x)


class _Decoder(nnx.Module):
    """Receives one position of a sequence in each call."""

    def __init__(self) -> None:
        self.attention = nnx.MultiHeadAttention(
            num_heads=1, in_features=3, decode=True, rngs=nnx.Rngs(0)
        )
        self.attention.init_cache((4, 6, 3))

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + self.attention(x[:, None, :])[:, 0, :]


def _training_step() -> Callable[[jax.Array], jax.Array]:
    model = nnx.Sequential(
        nnx.Linear(3, 2, rngs=nnx.Rngs(0)), nnx.BatchNorm(2, axis=-1, rngs=nnx.Rngs(0))
    )
    model.eval()
    optimizer = nnx.Optimizer(model, optax.adam(1e-2), wrt=nnx.Param)

    def step(x: jax.Array) -> jax.Array:
        loss, gradients = nnx.value_and_grad(lambda model: (model(x) ** 2).mean())(
            model
        )
        optimizer.update(model, gradients)
        return loss

    return step


def _function_around(model: Callable[[jax.Array], jax.Array]) -> Callable[..., Any]:
    return lambda x: (model(x), model(x + 1))


@pytest.mark.parametrize(
    "create",
    [
        _Count,
        _PythonCount,
        _Difference,
        _Record,
        _Several,
        _Complex,
        _Jit,
        _Shared,
        _Layers,
        _FunctionMemory,
        _Functions,
        _Decoder,
        _training_step,
        lambda: _function_around(_Several()),
        lambda: _function_around(_Functions()),
    ],
)
def test_the_state_goes_from_run_to_run(create: Callable[[], Any]) -> None:
    model = assert_runs_match_jax(create, _INPUTS, rtol=1e-4, atol=1e-4)
    (_, *state) = _names(model.graph.input)
    assert state
    # Every new value has an input for the next run.
    outputs = _names(model.graph.output)
    assert outputs[-len(state) :] == [f"new_{name}" for name in state]


@pytest.mark.parametrize("wrap", [jax.random.key, jax.random.PRNGKey])
def test_a_random_key_goes_from_run_to_run(wrap: Callable[[int], jax.Array]) -> None:
    def create() -> _Key:
        return _Key(wrap(0))

    assert_runs_match_jax(create, _INPUTS, prng_mode="threefry", atol=1e-5)


def test_random_numbers_go_on() -> None:
    def create() -> nnx.Module:
        rngs = nnx.Rngs(params=0, noise=1)
        return nnx.Sequential(_Noise(rngs), _FunctionNoise(rngs))

    model = assert_runs_match_jax(create, _INPUTS, prng_mode="threefry", atol=1e-5)
    count = "state.layers.0.rngs.noise.count"
    assert _names(model.graph.input) == ["in_0", count]
    assert _names(model.graph.output) == ["out_0", f"new_{count}"]


class _Noise(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.rngs = rngs

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + jax.random.normal(self.rngs.noise(), x.shape)


@onnx_function
class _FunctionNoise(_Noise):
    pass


def test_the_model_starts_with_its_present_state() -> None:
    def create() -> _Count:
        model = _Count()
        for x in _INPUTS[:2]:
            model(jnp.asarray(x))
        return model

    model = assert_runs_match_jax(create, _INPUTS)
    assert _names(model.graph.input) == ["in_0", "state.calls"]
    assert _names(model.graph.output) == ["out_0", "new_state.calls"]
    (default,) = (x for x in model.graph.initializer if x.name == "state.calls")
    assert onnx.numpy_helper.to_array(default) == 2

    session = ort.InferenceSession(model.SerializeToString())
    assert _names(session.get_inputs()) == ["in_0"]
    assert _names(session.get_overridable_initializers()) == ["state.calls"]


def test_a_copy_of_the_model_starts_again_in_every_run() -> None:
    model = _Several()
    exported = to_onnx(lambda x: nnx.clone(model)(x), [(4, 3)])
    assert _names(exported.graph.input) == ["in_0"]
    assert _names(exported.graph.output) == ["out_0"]


def test_a_merged_model_can_share_its_variables() -> None:
    def create() -> Callable[[jax.Array], jax.Array]:
        model = _Record()
        return lambda x: nnx.merge(*nnx.split(model))(x)

    model = assert_runs_match_jax(create, _INPUTS)
    assert _names(model.graph.output) == ["out_0", "new_state.largest"]


class _Holder:
    """An object of the program that holds a model, but is no module."""

    def __init__(self, model: Callable[[jax.Array], jax.Array]) -> None:
        self.model = model

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.model(x)


def _merged(model: nnx.Module) -> Callable[[jax.Array], jax.Array]:
    graphdef, state = nnx.split(model)
    return lambda x: nnx.merge(graphdef, state)(x)  # type: ignore[operator]


# Ways to export the same model.
_PROGRAMS: tuple[Callable[[Any], Any], ...] = (
    lambda model: model,
    lambda model: model.__call__,
    lambda model: lambda x: model(x),
    lambda model: functools.partial(lambda module, x: module(x), model),
    lambda model: _Holder(_Holder(model)),
    _merged,
)


@pytest.mark.parametrize(
    ("create", "name"),
    [(_Count, "calls"), (_Difference, "last"), (_Jit, "block.calls")],
)
def test_the_state_has_the_same_name_in_every_program(
    create: Callable[[], Any], name: str, tmp_path: Path
) -> None:
    for number, program in enumerate(_PROGRAMS):
        path = _exported(lambda: program(create()), tmp_path)
        model = onnx.load(path)
        assert _names(model.graph.input) == ["in_0", f"state.{name}"]
        assert _names(model.graph.output) == ["out_0", f"new_state.{name}"]
        other = _PROGRAMS[number - 1](create())
        matches, message = allclose(other, path, [_INPUTS[0]])
        assert matches, message


def test_the_names_of_the_state_tell_several_models_apart() -> None:
    first, second = _Count(), _Difference()
    exported = to_onnx(lambda x: first(second(x)), [(4, 3)])
    names = ["state.first.calls", "state.second.last"]
    assert _names(exported.graph.input) == ["in_0", *names]

    layers = [_Count(), _Count()]
    exported = to_onnx(lambda x: layers[1](layers[0](x)), [(4, 3)])
    names = ["state.layers.0.calls", "state.layers.1.calls"]
    assert _names(exported.graph.input) == ["in_0", *names]

    rngs = nnx.Rngs(0)  # is no further model
    exported = to_onnx(
        lambda x: second(x) + rngs.normal((4, 3)), [(4, 3)], prng_mode="threefry"
    )
    names = ["state.last", "state.rngs.default.count"]
    assert _names(exported.graph.input) == ["in_0", *names]


def test_an_export_changes_no_model() -> None:
    model = _Several()
    before = jax.tree.leaves(nnx.state(model)), model.pair, model.scale
    with jax.checking_leaks():
        to_onnx(model, [(4, 3)])
    after = jax.tree.leaves(nnx.state(model)), model.pair, model.scale
    assert all(new is old for new, old in zip(after[0], before[0], strict=True))
    assert after[1] is before[1] and after[2] is before[2]


@onnx_function
class _Switched(nnx.Module):
    """Uses a flag of the model for its state."""

    def __init__(self) -> None:
        self.total = nnx.Variable(jnp.zeros(3))

    def __call__(self, x: jax.Array, train: bool | jax.Array = False) -> jax.Array:
        total = self.total[...] + x.sum(axis=0)
        self.total[...] = jnp.where(train, total, self.total[...])
        return x + total


def test_state_has_its_place_among_the_inputs_and_outputs() -> None:
    model = to_onnx(
        _Switched(),
        [("B", 3)],
        input_params={"train": True},
        input_names=["x"],
        output_names=["y"],
    )
    assert _names(model.graph.input) == ["x", "state.total", "train"]
    assert _names(model.graph.output) == ["y", "new_state.total"]
    session = ort.InferenceSession(model.SerializeToString())
    for train in (True, False):
        x = np.ones((5, 3), np.float32)
        feeds = {"x": x, "train": np.asarray(train), "state.total": 2 * x[0]}
        result, total = session.run(None, feeds)
        np.testing.assert_array_equal(result, 8 * x)
        np.testing.assert_array_equal(total, (7 if train else 2) * x[0])


def test_an_output_can_have_the_name_of_a_state() -> None:
    model = to_onnx(_Count(), [(4, 3)], output_names=["new_state.calls"])
    assert _names(model.graph.input) == ["in_0", "state.calls_1"]
    assert _names(model.graph.output) == ["new_state.calls", "new_state.calls_1"]


def test_double_precision_state() -> None:
    with jax.enable_x64(True):
        model = assert_runs_match_jax(
            _PythonCount, [x.astype(np.float64) for x in _INPUTS]
        )
    state = model.graph.input[1].type.tensor_type.elem_type
    assert state == onnx.TensorProto.INT64


# ------------------------------------------------------------------ Declared state


def test_declared_state_gets_its_new_value() -> None:
    model = _Functions()
    second = model.second.cache.get_value()
    exported = to_onnx(model, [(4, 3)], state=[StateInput(second, "memory")])
    state = [
        "state.first.cache",
        "state.first.calls",
        "state.first.table.last",
        "state.second.calls",
        "state.second.table.last",
    ]
    assert _names(exported.graph.input) == ["in_0", "memory", *state]
    state.insert(3, "memory")  # Its place in the model is second.cache.
    assert _names(exported.graph.output) == ["out_0", *(f"new_{n}" for n in state)]


def test_declared_state_that_is_only_written_stays_an_input() -> None:
    model = _Record()
    state = [StateInput(model.largest.get_value(), "largest")]
    for options in ({}, {"allow_unused_state": True}):
        exported = to_onnx(model, [(4, 3)], state=state, **options)
        assert _names(exported.graph.input) == ["in_0", "largest"]
        assert _names(exported.graph.output) == ["out_0", "new_largest"]


def test_a_fixed_weight_cannot_change() -> None:
    model = _Record()
    state = [StateInput(model.largest.get_value(), "largest", overridable=False)]
    with pytest.raises(StateCaptureError, match="'largest' changes while"):
        to_onnx(model, [(4, 3)], state=state)


# ------------------------------- State in containers, arguments, results, and Linen


class _Table(nnx.Module):
    """Two attributes and a variable hold dictionaries and lists."""

    def __init__(self) -> None:
        table = {"sum": jnp.zeros(3), "calls": 0}
        self.table, self.same_table = nnx.data(table), nnx.data(table)
        self.steps = nnx.data(([jnp.ones(3), jnp.ones(3)], 1))
        self.cache = nnx.Cache({"last": jnp.zeros(3)})

    def __call__(self, x: jax.Array) -> jax.Array:
        self.table["sum"] = self.table["sum"] * 0.5 + x.sum(axis=0)
        self.table["calls"] += 1
        self.steps[0][1] = self.steps[0][0] * self.same_table["sum"]
        result = x + self.steps[0][1] * self.cache["last"] * self.table["calls"]
        self.cache["last"] = x[0]
        return result


@onnx_function
class _FunctionTable(_Table):
    pass


@pytest.mark.parametrize("kind", [_Table, _FunctionTable])
def test_the_content_of_dictionaries_and_lists_is_state(kind: type[_Table]) -> None:
    model = assert_runs_match_jax(kind, _INPUTS, rtol=1e-5, atol=1e-5)
    state = ["cache.last", "steps.0.1", "table.calls", "table.sum"]
    assert _names(model.graph.input) == ["in_0", *(f"state.{name}" for name in state)]


def test_a_result_can_also_be_state() -> None:
    class Average(nnx.Module):
        def __init__(self) -> None:
            self.mean = nnx.Variable(jnp.zeros(3))

        def __call__(self, x: jax.Array) -> jax.Array:
            self.mean[...] = 0.5 * (self.mean[...] + x[0])
            return self.mean[...]

    model = assert_runs_match_jax(Average, _INPUTS)
    assert _names(model.graph.output) == ["out_0", "new_state.mean"]


def test_an_input_can_become_the_state() -> None:
    class Difference(nnx.Module):
        def __init__(self) -> None:
            self.last = nnx.Variable(jnp.zeros((4, 3)))

        def __call__(self, x: jax.Array) -> jax.Array:
            result = x - self.last[...]
            self.last[...] = x
            return result

    model = assert_runs_match_jax(Difference, _INPUTS)
    assert _names(model.graph.output) == ["out_0", "new_state.last"]


def test_a_module_can_be_an_argument() -> None:
    def program(x: jax.Array, model: _Record) -> jax.Array:
        return model(x) * 2

    exported = to_onnx(program, [(4, 3), _Record()])
    assert _names(exported.graph.input) == ["in_0", "in_1.largest"]
    assert _names(exported.graph.output) == ["out_0", "new_in_1.largest"]


class _LinenAverage(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x = nn.Dense(3)(x)
        mean = self.variable("cache", "mean", jnp.zeros, 3)
        mean.value = 0.5 * (mean.value + x.mean(axis=0))
        return x - mean.value


def test_a_bound_linen_model_has_state() -> None:
    def create() -> Callable[[jax.Array], jax.Array]:
        module = nn.Sequential([_LinenAverage(), nn.relu, _LinenAverage()])
        variables = module.init(jax.random.key(0), jnp.ones((4, 3)))
        return module.bind(variables, mutable=["cache"])

    model = assert_runs_match_jax(create, _INPUTS, rtol=1e-5, atol=1e-5)
    state = ["state.layers_0.mean", "state.layers_2.mean"]
    assert _names(model.graph.input) == ["in_0", *state]


def test_a_first_call_of_a_bound_linen_model_can_create_the_state() -> None:
    module = _LinenAverage()
    variables = module.init(jax.random.key(0), jnp.ones((4, 3)))

    def create() -> nn.Module:
        return module.bind({"params": variables["params"]}, mutable=["cache"])

    def called() -> nn.Module:
        model = create()
        model(jnp.ones((4, 3)))
        return model

    with pytest.raises(
        UnfaithfulExportError, match="or replaces its state 'mean'"
    ) as e:
        to_onnx(create(), [(4, 3)])
    once, copy, _ = e.value.choices
    assert "call the model once before the export" in once
    assert "model.apply(variables, x, mutable=...)" in copy
    assert_runs_match_jax(called, _INPUTS, rtol=1e-5, atol=1e-5)


def test_a_bound_linen_model_can_create_a_table() -> None:
    class Positions(nn.Module):
        @nn.compact
        def __call__(self, x: jax.Array) -> jax.Array:
            table = self.variable("cache", "table", lambda: jnp.sin(jnp.arange(3.0)))
            return x + table.value

    exported = to_onnx(Positions().bind({}, mutable=["cache"]), [(4, 3)])
    assert _names(exported.graph.input) == ["in_0"]


class _SetupState(nn.Module):
    """``setup`` reads the state, writes it, and creates a part of it."""

    def setup(self) -> None:
        self.mean = self.variable("cache", "mean", jnp.zeros, 3)
        self.start = self.mean.value
        self.mean.value = 2 * self.start + 1
        ones = lambda: (jnp.ones(3), jnp.ones(3))  # noqa: E731
        self.steps = self.variable("cache", "steps", ones)

    def __call__(self, x: jax.Array) -> jax.Array:
        first, second = self.steps.value
        self.steps.value = (0.5 * first, second)
        self.mean.value += x[0]
        return x * first + second * self.mean.value - self.start


@onnx_function
class _FunctionSetupState(_SetupState):
    pass


class _SetupLayers(nn.Module):
    kind: type[_SetupState]

    def setup(self) -> None:
        self.first, self.last = self.kind(), self.kind()

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.last(self.first(x)) + self.first(2 * x)


@pytest.mark.parametrize("is_called", [False, True])
@pytest.mark.parametrize("kind", [_SetupState, _FunctionSetupState])
def test_setup_of_a_linen_model_finds_the_present_state(
    kind: type[_SetupState], is_called: bool, tmp_path: Path
) -> None:
    """Flax runs ``setup`` once, so the next calls do not compute its values again."""

    def create() -> Callable[[jax.Array], jax.Array]:
        module = _SetupLayers(kind)
        variables = module.init(jax.random.key(0), jnp.ones((4, 3)))
        del variables["cache"]["first"]["steps"]
        model = module.bind(variables, mutable=["cache"])
        if is_called:
            model(jnp.ones((4, 3)))
        return model

    assert_runs_match_jax(create, _INPUTS, rtol=1e-5, atol=1e-5)
    matches, message = allclose(create(), _exported(create, tmp_path), [_INPUTS[0]])
    assert matches, message


class _Offset(nn.Module):
    """Its ``setup`` uses a variable of the module around it."""

    change: Callable[[jax.Array], jax.Array]

    def setup(self) -> None:
        self.offset = self.change(self.parent.mean.value)

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + self.offset


class _OffsetByMean(nn.Module):
    change: Callable[[jax.Array], jax.Array]

    def setup(self) -> None:
        self.mean = self.variable("cache", "mean", jnp.zeros, 3)
        self.offset = _Offset(self.change)

    def __call__(self, x: jax.Array) -> jax.Array:
        self.mean.value = 0.5 * (self.mean.value + x[0])
        return self.offset(x)


@pytest.mark.parametrize("change", [jnp.negative, lambda mean: mean])
def test_setup_that_uses_a_value_of_the_first_call_is_explained(
    change: Callable[[jax.Array], jax.Array],
) -> None:
    def create(is_called: bool = True) -> Callable[[jax.Array], jax.Array]:
        module = _OffsetByMean(change)
        variables = module.init(jax.random.key(0), jnp.ones((4, 3)))
        model = module.bind(variables, mutable=["cache"])
        if is_called:
            model(jnp.ones((4, 3)))
        return model

    with pytest.raises(UnfaithfulExportError, match="that the call has computed") as e:
        to_onnx(create(is_called=False), [(4, 3)])
    assert e.value.operation == "_Offset at 'offset'"
    assert "call the model once before the export" in e.value.choices[0]
    assert_runs_match_jax(create, _INPUTS)


class _LinenNoise(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return x + jax.random.normal(self.make_rng("noise"), x.shape)


class _LinenOffset(nn.Module):
    """Draws its numbers only once."""

    def setup(self) -> None:
        self.offset = jax.random.normal(self.make_rng("noise"), (3,))

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + self.offset


class _LinenOffsets(nn.Module):
    """The ``setup`` of a layer draws numbers when the layer is used for the first time."""

    first: nn.Module = _LinenOffset()
    second: nn.Module = _LinenOffset()

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return self.first(x)

    def both(self, x: jax.Array) -> jax.Array:
        return self.second(self(x))


@pytest.mark.parametrize("is_called", [False, True])
def test_a_bound_linen_model_that_draws_numbers_is_explained(is_called: bool) -> None:
    def bound(kind: type[nn.Module]) -> Any:
        model = kind().bind({}, rngs={"noise": jax.random.key(0)})
        if is_called:  # Flax gives the module another scope with the same numbers.
            model(jnp.ones((4, 3)))
        return model

    with pytest.raises(UnfaithfulExportError, match="other random numbers") as caught:
        to_onnx(bound(_LinenNoise), [(4, 3)])
    assert caught.value.operation == "_LinenNoise"
    assert len(caught.value.choices) == 2
    # These programs have the same numbers in every call, or new ones in every run.
    assert_runs_match_jax(lambda: bound(_LinenOffset), _INPUTS)
    assert_runs_match_jax(lambda: bound(_LinenOffsets).both, _INPUTS)
    assert_runs_match_jax(lambda: lambda x: bound(_LinenNoise)(x), _INPUTS)
    to_onnx(bound(_LinenNoise), [(4, 3)], prng_mode="onnx")


# ----------------------------------------------------------------------- allclose


def _exported(create: Callable[[], Any], folder: Path, **options: Any) -> Any:
    path = folder / "model.onnx"
    return to_onnx(create(), [(4, 3)], return_mode="file", output_path=path, **options)


@pytest.mark.parametrize("create", [_Count, _Several, _Functions, _training_step])
def test_allclose_uses_the_present_state(
    create: Callable[[], Any], tmp_path: Path
) -> None:
    path = _exported(create, tmp_path)
    model = create()
    for x in _INPUTS:
        # It does not change the model, so the second call gives the same result.
        for _ in range(2):
            matches, message = allclose(model, path, [x], rtol=1e-4, atol=1e-4)
            assert matches, message
        model(jnp.asarray(x))


def test_allclose_compares_the_new_state(tmp_path: Path) -> None:
    class Forgets(_Record):
        def __call__(self, x: jax.Array) -> jax.Array:
            self.largest[...] = x.max(axis=0) + 1
            return x * 2

    path = _exported(_Record, tmp_path)
    matches, message = allclose(Forgets(), path, [_INPUTS[0]])
    assert not matches
    assert "new_state.largest" in message
    matches, message = allclose(lambda x: x * 2, path, [_INPUTS[0]])
    assert not matches
    assert "state that the JAX function does not change: state.largest." in message


def test_allclose_finds_declared_state(tmp_path: Path) -> None:
    model = _Functions()
    state = [StateInput(model.second.cache.get_value(), "memory")]
    path = tmp_path / "model.onnx"
    to_onnx(model, [(4, 3)], state=state, return_mode="file", output_path=path)
    for x in _INPUTS:
        matches, message = allclose(model, path, [x], rtol=1e-4, atol=1e-4)
        assert matches, message
        model(jnp.asarray(x))


def test_allclose_passes_state_that_the_model_does_not_store(tmp_path: Path) -> None:
    """ONNX Runtime Web needs such models, because it cannot replace a default value."""
    path = _exported(_Record, tmp_path)
    exported = onnx.load(path)
    inputs = _names(exported.graph.input)
    weights = [t for t in exported.graph.initializer if t.name not in inputs]
    del exported.graph.initializer[:]
    exported.graph.initializer.extend(weights)
    onnx.save(exported, path)

    model = _Record()
    for x in _INPUTS:
        matches, message = allclose(model, path, [x])
        assert matches, message
        model(jnp.asarray(x))
    with pytest.raises(ValueError, match="needs a list of 1 inputs"):
        allclose(model, path, [])


# ---------------------------------------------------- State that cannot be carried


class _Growing(nnx.Module):
    def __init__(self) -> None:
        self.seen = nnx.Variable(jnp.zeros((1, 3)))

    def __call__(self, x: jax.Array) -> jax.Array:
        self.seen.value = jnp.concatenate([self.seen[...], x])
        return self.seen[...].sum(axis=0)


class _Deciding(_PythonCount):
    def __call__(self, x: jax.Array) -> jax.Array:
        self.calls += 1
        return x if self.calls > 2 else x * 2


class _Starting(nnx.Module):
    """Starts with the mean of the first input, in a variable that exists before."""

    def __init__(self) -> None:
        self.is_first = True
        self.mean = nnx.Variable(jnp.zeros(3))

    def __call__(self, x: jax.Array) -> jax.Array:
        if self.is_first:
            self.mean[...] = x.mean(axis=0)
            self.is_first = False
        self.mean[...] = 0.9 * self.mean[...] + 0.1 * x.mean(axis=0)
        return x - self.mean[...]


class _Creating(nnx.Module):
    """Starts with the mean of the first input."""

    def __call__(self, x: jax.Array) -> jax.Array:
        if not hasattr(self, "mean"):
            self.mean = nnx.Variable(x.mean(axis=0))
        self.mean[...] = 0.9 * self.mean[...] + 0.1 * x.mean(axis=0)
        return x - self.mean[...]


class _Replacing(nnx.Module):
    def __init__(self) -> None:
        self.mean = nnx.Variable(jnp.zeros(3))

    def __call__(self, x: jax.Array) -> jax.Array:
        self.mean = nnx.Variable(0.9 * self.mean[...] + 0.1 * x.mean(axis=0))
        return x * self.mean[...]


class _Appending(nnx.Module):
    def __init__(self) -> None:
        self.steps = nnx.List([])

    def __call__(self, x: jax.Array) -> jax.Array:
        self.steps.append(nnx.Variable(x))
        return x * 2


class _Inserting(nnx.Module):
    def __init__(self) -> None:
        self.table = nnx.data({"sum": jnp.zeros(3)})

    def __call__(self, x: jax.Array) -> jax.Array:
        self.table["last"] = x[0]
        return x


class _Separating(nnx.Module):
    """``nnx.jit`` gives each of the two attributes its own dictionary."""

    def __init__(self) -> None:
        table = {"sum": jnp.zeros(3)}
        self.first, self.second = nnx.data(table), nnx.data(table)

    @nnx.jit
    def __call__(self, x: jax.Array) -> jax.Array:
        self.first["sum"] = self.first["sum"] + x[0]
        return x + self.second["sum"]


@pytest.mark.parametrize(
    ("create", "operation", "difference"),
    [
        (
            _Growing,
            "_Growing",
            r"the shape of its state 'seen' changes from \(1, 3\) to \(5, 3\)",
        ),
        (_Deciding, "_Deciding", "its state 'calls' .* Python code reads it"),
        (_Starting, "_Starting", "state 'mean', 'is_first' .* Python code reads it"),
        (_Creating, "_Creating", "it creates or replaces its state 'mean'"),
        (_Replacing, "_Replacing", "it creates or replaces its state 'mean'"),
        (
            _Appending,
            "nnx.List at 'steps'",
            "it creates or replaces its state 'steps'",
        ),
        (_Separating, "_Separating", "it creates or replaces its state 'first.sum'"),
        (_Inserting, "_Inserting", "it creates or replaces its state 'table.last'"),
    ],
)
def test_other_changes_are_explained(
    create: Callable[[], Any], operation: str, difference: str
) -> None:
    model = create()
    with pytest.raises(UnfaithfulExportError, match=difference) as caught:
        to_onnx(model, [(4, 3)])
    assert caught.value.operation == operation
    assert any("nnx.clone(model)(x)" in choice for choice in caught.value.choices)
    # The advice helps.
    to_onnx(lambda x: nnx.clone(model)(x), [(4, 3)])


@pytest.mark.parametrize("kind", [_Creating, _Starting])
def test_the_first_call_can_create_the_state(kind: type[nnx.Module]) -> None:
    def create() -> nnx.Module:
        model = kind()
        model(jnp.zeros((4, 3)))
        return model

    with pytest.raises(UnfaithfulExportError) as caught:
        to_onnx(kind(), [(4, 3)])
    advice = "call the model once before the export"
    assert any(advice in choice for choice in caught.value.choices)
    model = assert_runs_match_jax(create, _INPUTS)
    assert _names(model.graph.output) == ["out_0", "new_state.mean"]


def test_a_replaced_variable_is_explained() -> None:
    with pytest.raises(UnfaithfulExportError) as caught:
        to_onnx(_Replacing(), [(4, 3)])
    assert "self.total[...] = value" in caught.value.choices[0]
