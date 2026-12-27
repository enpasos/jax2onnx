# tests/extra_tests/faithful/test_module_state.py

"""Flax NNX modules that write to their own variables while they run."""

from __future__ import annotations

from collections.abc import Callable
import functools
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import pytest

from jax2onnx import StateInput, UnfaithfulExportError, onnx_function, to_onnx
from tests.extra_tests.helpers.runtime import assert_matches_jax


class _Jit(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(3, 3, rngs=rngs)

    @nnx.jit
    def __call__(self, x: jax.Array) -> jax.Array:
        return self.linear(x) + 1


class _Remat(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(3, 3, rngs=rngs)

    @nnx.remat
    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.tanh(self.linear(x))


@onnx_function
class _FunctionRemat(_Remat):
    pass


class _Scan(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        @nnx.split_rngs(splits=4)
        @nnx.vmap(in_axes=(0,), out_axes=0)
        def create(rngs: nnx.Rngs) -> _Remat:
            return _Remat(rngs)

        self.layers = create(rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        @nnx.scan(in_axes=(0, nnx.Carry), out_axes=nnx.Carry)
        def forward(layer: _Remat, hidden: jax.Array) -> jax.Array:
            return layer(hidden)

        return forward(self.layers, x)


class _Vmap(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(3, 3, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return nnx.vmap(lambda layer, row: layer(row), in_axes=(None, 0))(
            self.linear, x
        )


class _Cond(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(3, 3, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return nnx.cond(
            x.sum() > 0,
            lambda layer, value: layer(value),
            lambda layer, value: value,
            self.linear,
            x,
        )


@onnx_function
class _FunctionBlock(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(3, 3, rngs=rngs)

    @nnx.remat
    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.tanh(self.linear(x))


class _Functions(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.first = _FunctionBlock(rngs)
        self.second = _FunctionBlock(rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.second(self.first(x))


class _SameValue(nnx.Module):
    """Writes the value that the variable already has."""

    def __init__(self, rngs: nnx.Rngs) -> None:
        self.offset = nnx.Param(jnp.arange(3.0))

    def __call__(self, x: jax.Array) -> jax.Array:
        self.offset.value = self.offset.value
        return x + self.offset.value


def _state(model: nnx.Module) -> tuple[list[Any], dict[int, set[str]]]:
    names = {
        id(module): {str(name) for name in vars(module)}
        for _, module in nnx.iter_graph(model)
        if isinstance(module, nnx.Module)
    }
    return jax.tree.leaves(nnx.state(model)), names


def _run(model: Any, x: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(model.SerializeToString())
    (result,) = session.run(None, {session.get_inputs()[0].name: x})
    return np.asarray(result)


_MODELS: list[type[nnx.Module]] = [
    _Jit,
    _Remat,
    _FunctionRemat,
    _Scan,
    _Vmap,
    _Cond,
    _Functions,
    _SameValue,
]


@pytest.mark.parametrize("use", ["module", "function", "copy"])
@pytest.mark.parametrize("kind", _MODELS)
def test_modules_may_use_nnx_transforms(kind: Callable[..., Any], use: str) -> None:
    model = kind(nnx.Rngs(0))
    parts = nnx.split(model)
    fn: Callable[[jax.Array], jax.Array] = {
        "module": model,
        "function": lambda value: model(value) * 2,
        "copy": lambda value: nnx.merge(*parts)(value),
    }[use]
    x = np.random.default_rng(0).normal(size=(2, 3)).astype(np.float32)
    arrays, attributes = _state(model)

    exported = to_onnx(fn, [("B", 3)])

    # The export leaves the model as it was.
    after, attributes_after = _state(model)
    assert attributes_after == attributes
    assert all(before is now for before, now in zip(arrays, after, strict=True))
    np.testing.assert_allclose(_run(exported, x), np.asarray(fn(x)), atol=1e-6)


class _TrainingNorm(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.norm = nnx.BatchNorm(3, rngs=rngs)

    @nnx.jit
    def __call__(self, x: jax.Array) -> jax.Array:
        return self.norm(x)


class _TrainingDropout(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.dropout = nnx.Dropout(0.5, rngs=rngs)

    @nnx.remat
    def __call__(self, x: jax.Array) -> jax.Array:
        return self.dropout(x)


class _Cache(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.total = nnx.Cache(jnp.zeros(3))

    @nnx.jit
    def __call__(self, x: jax.Array) -> jax.Array:
        self.total.value = self.total.value + x.sum(axis=0)
        return self.total.value


class _Attribute(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.calls = 0

    def __call__(self, x: jax.Array) -> jax.Array:
        self.calls += 1
        return x * self.calls


@onnx_function
class _FunctionCache(_Cache):
    pass


@onnx_function
class _FunctionSow(nnx.Module):
    """Creates a variable, and stores it in two attributes."""

    def __init__(self, rngs: nnx.Rngs) -> None:
        pass

    def __call__(self, x: jax.Array) -> jax.Array:
        self.sow(nnx.Intermediate, "hidden", x * 2)
        self.latest = self.hidden
        return x + 1


class _Containers(nnx.Module):
    """Changes dictionaries and lists that its attributes and variables hold."""

    def __init__(self, rngs: nnx.Rngs) -> None:
        table = {"sum": jnp.zeros(3), "count": 0}
        self.table, self.same_table = nnx.data(table), nnx.data(table)
        self.steps = nnx.data(([jnp.ones(3)], 1))
        self.cache = nnx.Cache({"last": jnp.zeros(3)})

    def __call__(self, x: jax.Array) -> jax.Array:
        self.table["sum"] = self.table["sum"] * 0.5 + x.sum(axis=0)
        self.steps[0].append(self.same_table["sum"] * 2)
        self.cache["last"] = self.cache["last"] + x[0]
        self.cache["first"] = x[-1]
        return x + self.steps[0][-1] * self.cache["last"] + self.cache["first"]


@onnx_function
class _FunctionContainers(_Containers):
    pass


@onnx_function
class _FunctionList(nnx.Module):
    """Replaces an entry in a list of Flax."""

    def __init__(self, rngs: nnx.Rngs) -> None:
        self.values = nnx.List([nnx.data(jnp.ones(3)), nnx.data(jnp.zeros(3))])

    def __call__(self, x: jax.Array) -> jax.Array:
        self.values[1] = self.values[0] + x[0]
        return x * self.values[1]


@onnx_function
def _values(model: nnx.Module, x: jax.Array) -> Any:
    return model(x), nnx.to_pure_dict(nnx.state(model))


def _sown(model: _FunctionSow, x: jax.Array) -> Any:
    model(x)
    state = nnx.state(model)
    return state, model.latest, model.hidden, nnx.pop(model, nnx.Intermediate)


@pytest.mark.parametrize(
    ("kind", "program"),
    [
        (_Jit, None),
        (_Functions, None),
        (_FunctionRemat, None),
        (_FunctionCache, lambda model, x: (model(x), model.total.value)),
        (_FunctionContainers, lambda model, x: (model(x), nnx.state(model))),
        (_FunctionSow, _sown),
    ],
)
def test_an_export_leaks_no_traced_values(
    kind: Callable[..., Any], program: Callable[..., Any] | None
) -> None:
    model = kind(nnx.Rngs(0))
    layers = nnx.Sequential(nnx.Dropout(0.5, rngs=nnx.Rngs(1)), model)
    layers.eval()
    with jax.checking_leaks():
        to_onnx(layers if program is None else lambda x: program(model, x), [(2, 3)])


@pytest.mark.parametrize(
    ("kinds", "program"),
    [
        ((_Cache, _FunctionCache), lambda model, x: (nnx.state(model), model(x))),
        ((_Cache, _FunctionCache), lambda model, x: (-model(x), model)),
        ((_Cache, _FunctionCache), lambda model, x: [model(x), nnx.split(model)[1]]),
        ((_Cache, _FunctionCache), lambda model, x: model(x) is not x and model.total),
        (
            (_Containers, _FunctionContainers),
            lambda model, x: (model(model(x)), nnx.state(model)),
        ),
        ((_Containers, _FunctionContainers), lambda model, x: (model(x), model)),
        ((_Cache, _FunctionCache, _Containers, _FunctionContainers), _values),
        ((_FunctionList,), lambda model, x: (model(x), nnx.state(model))),
        ((_FunctionSow,), _sown),
    ],
)
def test_a_result_can_be_a_part_of_the_changed_model(
    kinds: tuple[Callable[..., Any], ...], program: Callable[..., Any]
) -> None:
    x = np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32)
    for kind in kinds:
        model = kind(nnx.Rngs(0))
        before = _state(model)
        exported = to_onnx(lambda x: program(model, x), [(4, 3)])
        after = _state(model)
        assert after[1] == before[1]
        assert all(new is old for new, old in zip(after[0], before[0], strict=True))

        session = ort.InferenceSession(exported.SerializeToString())
        actual = session.run(None, {session.get_inputs()[0].name: x})
        expected = jax.tree.leaves(program(model, jnp.asarray(x)))
        for value, wanted in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, wanted, rtol=1e-6)


class _Last(nnx.Module):
    """Keeps its last input in a dictionary."""

    def __init__(self) -> None:
        self.cache = nnx.data({"last": jnp.zeros(3)})

    def __call__(self, x: jax.Array) -> jax.Array:
        self.cache["last"] = x[0] * 2
        return x


@onnx_function
class _FunctionLast(_Last):
    pass


@pytest.mark.parametrize("kind", [_Last, _FunctionLast])
def test_lost_content_of_a_dictionary_is_an_error(kind: type[_Last]) -> None:
    model = kind()
    with pytest.raises(UnfaithfulExportError, match="its attribute 'cache'"):
        to_onnx(lambda x: model(x), [(4, 3)])
    to_onnx(lambda x: (model(x), model.cache["last"]), [(4, 3)])
    to_onnx(lambda x: nnx.clone(model)(x), [(4, 3)])


class _Positions(nnx.Module):
    """Stores a table that it needs again."""

    def __init__(self) -> None:
        self.tables: dict[int, jax.Array] = {}

    def __call__(self, x: jax.Array) -> jax.Array:
        size = x.shape[-1]
        if size not in self.tables:
            self.tables[size] = jnp.sin(jnp.arange(float(size)))
        return x + self.tables[size]


@onnx_function
class _FunctionPositions(_Positions):
    pass


@pytest.mark.parametrize("kind", [_Positions, _FunctionPositions])
def test_a_stored_table_is_not_lost(kind: type[_Positions]) -> None:
    model = kind()
    exported = to_onnx(lambda x: model(model(x)), [(4, 3)])
    assert model.tables == {}
    x = np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32)
    np.testing.assert_allclose(_run(exported, x), model(model(jnp.asarray(x))), 1e-6)


class _Tree(nnx.Module):
    """Has dictionaries that refer to each other, which JAX cannot flatten."""

    def __init__(self, rngs: nnx.Rngs) -> None:
        self.tree: dict[str, Any] = {"below": []}

    def __call__(self, x: jax.Array) -> jax.Array:
        self.tree["below"].append({"above": self.tree})
        return x * len(self.tree["below"])


@onnx_function
class _FunctionTree(_Tree):
    pass


@pytest.mark.parametrize("kind", [_Tree, _FunctionTree])
def test_dictionaries_can_refer_to_each_other(kind: Callable[..., Any]) -> None:
    model = kind(nnx.Rngs(0))
    exported = to_onnx(lambda x: model(model(x)), [(2, 3)])
    assert model.tree == {"below": []}
    x = np.ones((2, 3), np.float32)
    np.testing.assert_array_equal(_run(exported, x), 2 * x)


@onnx_function
class _FunctionLayers(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.attention = nnx.MultiHeadAttention(2, 4, decode=False, rngs=rngs)
        self.dense = nnx.Linear(4, 3, rngs=rngs)

    def hidden(self, x: jax.Array) -> jax.Array:
        return x + self.attention(x)

    def __call__(self, x: jax.Array) -> jax.Array:
        self.sow(nnx.Intermediate, "input", x)
        return self.dense(self.hidden(x))


@pytest.mark.skipif(not hasattr(nnx, "capture"), reason="Flax 0.12.1 has no capture")
@pytest.mark.parametrize("options", [{}, {"method_outputs": nnx.Intermediate}])
def test_results_inside_of_a_function_can_be_captured(options: dict[str, Any]) -> None:
    model = _FunctionLayers(nnx.Rngs(0))
    program = nnx.capture(model, nnx.Intermediate, **options)
    x = np.random.default_rng(0).normal(size=(2, 5, 4)).astype(np.float32)
    assert_matches_jax(program, x, rtol=1e-4, atol=1e-5)


@onnx_function
class _FunctionNorm(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.norm = nnx.BatchNorm(3, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.norm(x)


class _FunctionTraining(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.block = _FunctionNorm(rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.block(x)


@pytest.mark.parametrize(
    ("kind", "operation", "difference"),
    [
        (_TrainingNorm, "nnx.BatchNorm at 'norm' in training mode", "statistics"),
        (_TrainingDropout, "nnx.Dropout at 'dropout'", "random"),
        (_Cache, "_Cache", "assigns a new value to a Cache"),
        (_Attribute, "_Attribute", "changes its attribute 'calls'"),
        (
            _FunctionTraining,
            "nnx.BatchNorm at 'block.norm' in training mode",
            "statistics",
        ),
    ],
)
def test_lost_state_is_explained(
    kind: Callable[..., Any], operation: str, difference: str
) -> None:
    model = kind(nnx.Rngs(0))
    arrays, _ = _state(model)
    with pytest.raises(UnfaithfulExportError) as caught:
        to_onnx(model, [(4, 3)])
    assert caught.value.operation == operation
    assert difference in caught.value.difference
    after, _ = _state(model)
    assert all(before is now for before, now in zip(arrays, after, strict=True))


class _Noise(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.rngs = rngs

    @nnx.jit
    def __call__(self, x: jax.Array) -> jax.Array:
        return x + jax.random.normal(self.rngs.noise(), x.shape)


@onnx_function
class _FunctionNoise(_Noise):
    pass


@pytest.mark.parametrize("kind", [_Noise, _FunctionNoise])
def test_random_operators_of_onnx_need_no_state(kind: Callable[..., Any]) -> None:
    model = nnx.Sequential(kind(nnx.Rngs(0)))
    with pytest.raises(UnfaithfulExportError, match="random numbers") as caught:
        to_onnx(model, [(4, 3)], prng_mode="threefry")
    assert any('prng_mode="onnx"' in choice for choice in caught.value.choices)

    exported = to_onnx(model, [(4, 3)], prng_mode="onnx", opset=21)
    session = ort.InferenceSession(exported.SerializeToString())
    feed = {"in_0": np.zeros((4, 3), np.float32)}
    assert not np.array_equal(session.run(None, feed), session.run(None, feed))


@onnx_function
class _FunctionNoises(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.noise = _FunctionNoise(rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.noise(self.noise(x))


@pytest.mark.parametrize("kind", [_Noise, _FunctionNoise, _FunctionNoises])
def test_every_draw_from_a_stream_gives_new_numbers(kind: Callable[..., Any]) -> None:
    model = kind(nnx.Rngs(0))

    def program(x: jax.Array) -> Any:
        copy = nnx.clone(model)
        return copy(copy(x)), nnx.state(copy, nnx.RngCount)

    x = np.zeros((4, 3), np.float32)
    exported = to_onnx(program, [(4, 3)], prng_mode="threefry")
    actual = ort.InferenceSession(exported.SerializeToString()).run(None, {"in_0": x})
    expected = jax.tree.leaves(program(jnp.asarray(x)))
    for value, wanted in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, wanted, atol=1e-6)
    with pytest.raises(UnfaithfulExportError, match="random numbers"):
        to_onnx(lambda x: model(model(x)), [(4, 3)], prng_mode="threefry")


@onnx_function
class _FunctionDropout(nnx.Module):
    """Has a random stream that inference does not use, and returns its counter."""

    def __init__(self, rngs: nnx.Rngs) -> None:
        self.dropout = nnx.Dropout(0.5, deterministic=True, rngs=rngs)

    def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        count = self.dropout.rngs.count[...]
        return nnx.remat(lambda dropout, x: dropout(x) + 1)(self.dropout, x), count


def test_an_unused_random_stream_does_not_change() -> None:
    model = _FunctionDropout(nnx.Rngs(0))

    def program(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        x, _ = nnx.remat(lambda model, x: model(x))(model, x)
        return model(x)

    x = np.zeros((4, 3), np.float32)
    session = ort.InferenceSession(to_onnx(program, [(4, 3)]).SerializeToString())
    result, count = session.run(None, {"in_0": x})
    np.testing.assert_array_equal(result, x + 2)
    assert count == 0


def test_a_function_can_return_the_counter_of_a_random_stream() -> None:
    model = _FunctionDropout(nnx.Rngs(0))
    exported = to_onnx(lambda x: model(x)[1], [(4, 3)])
    session = ort.InferenceSession(exported.SerializeToString())
    assert session.run(None, {"in_0": np.zeros((4, 3), np.float32)})[0] == 0


def test_declared_state_does_not_hide_a_lost_update() -> None:
    model = _TrainingNorm(nnx.Rngs(0))
    state = [StateInput(model.norm.scale.get_value(), "scale")]
    with pytest.raises(UnfaithfulExportError, match="BatchNorm at 'norm'"):
        to_onnx(model, [(4, 3)], state=state)

    model.eval()
    exported = to_onnx(model, [(4, 3)], state=state)
    x = np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32)
    np.testing.assert_allclose(_run(exported, x), np.asarray(model(x)), atol=1e-6)


def test_state_may_come_from_an_input_and_return_as_an_output() -> None:
    model = _Cache(nnx.Rngs(0))

    def step(total: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        model.total.value = total
        result = model(x)
        return result * 2, model.total.value

    x = np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32)
    total = np.ones(3, np.float32)
    session = ort.InferenceSession(to_onnx(step, [(3,), (4, 3)]).SerializeToString())
    result, updated = session.run(None, {"in_0": total, "in_1": x})
    np.testing.assert_allclose(updated, total + x.sum(axis=0), rtol=1e-6)
    np.testing.assert_allclose(result, updated * 2)


def test_a_module_in_a_python_object_keeps_its_state() -> None:
    model = _Jit(nnx.Rngs(0))

    class Holder:
        __slots__ = ("_model",)

        def predict(self, x: jax.Array) -> jax.Array:
            return self._model(x)  # type: ignore[attr-defined, no-any-return]

    holder = Holder()
    holder._model = model  # type: ignore[attr-defined]
    x = np.random.default_rng(0).normal(size=(2, 3)).astype(np.float32)
    exported = to_onnx(holder.predict, [(2, 3)])
    np.testing.assert_allclose(_run(exported, x), np.asarray(model(x)), rtol=1e-6)


def test_a_module_that_the_function_hides_is_explained() -> None:
    @functools.cache
    def cached_model() -> _Jit:
        return _Jit(nnx.Rngs(0))

    cached_model()
    with pytest.raises(UnfaithfulExportError, match="does not own") as caught:
        to_onnx(lambda x: cached_model()(x), [(2, 3)])
    assert any("nnx.clone" in choice for choice in caught.value.choices)
