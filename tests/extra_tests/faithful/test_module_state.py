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


@pytest.mark.parametrize("kind", [_Jit, _Functions, onnx_function(_Remat)])
def test_an_export_leaks_no_traced_values(kind: Callable[..., Any]) -> None:
    dropout = nnx.Dropout(0.5, rngs=nnx.Rngs(1))
    model = nnx.Sequential(dropout, kind(rngs=nnx.Rngs(0)))
    model.eval()
    with jax.checking_leaks():
        to_onnx(model, [(2, 3)])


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
