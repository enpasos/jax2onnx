# tests/extra_tests/faithful/test_state_updates.py

"""Models that update their own state while they run."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import equinox as eqx
from flax import linen as nn
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
import pytest

from jax2onnx import UnfaithfulExportError, allclose, to_onnx

_STEPS = 3


def _batches(features: int) -> list[np.ndarray]:
    generator = np.random.default_rng(0)
    # Different batch sizes exercise the symbolic batch axis.
    return [
        generator.normal(size=(size, features)).astype(np.float32)
        for size in (4, 7, 2)[:_STEPS]
    ]


def _words(value: Any) -> np.ndarray:
    if jnp.issubdtype(value.dtype, jax.dtypes.prng_key):
        value = jax.random.key_data(value)
    return np.asarray(value)


def _assert_steps_match(
    step: Callable[[Any, Any], tuple[Any, Any]],
    state: Any,
    batches: Sequence[np.ndarray],
    **options: Any,
) -> list[np.ndarray]:
    """Run several steps, feeding the state of each step to the next one."""
    model = to_onnx(
        step, [state, ("B", batches[0].shape[1])], input_names=["state", "x"], **options
    )
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    names = [entry.name for entry in session.get_inputs()]
    leaves = [_words(leaf) for leaf in jax.tree.leaves(state)]
    results = []
    for batch in batches:
        expected, state = step(state, batch)
        actual, *leaves = session.run(
            None, dict(zip(names, [*leaves, batch], strict=True))
        )
        np.testing.assert_allclose(actual, np.asarray(expected), rtol=2e-5, atol=2e-5)
        for got, want in zip(leaves, jax.tree.leaves(state), strict=True):
            np.testing.assert_allclose(got, _words(want), rtol=2e-5, atol=2e-5)
        results.append(actual)
    return results


class _Block(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(6, 4, rngs=rngs)
        self.norm = nnx.BatchNorm(4, momentum=0.8, rngs=rngs)
        self.dropout = nnx.Dropout(0.5, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.dropout(self.norm(self.linear(x)))


class _Model(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.blocks = nnx.List([_Block(rngs)])

    def __call__(self, x: jax.Array) -> jax.Array:
        for block in self.blocks:
            x = block(x)
        return x


class _Counter(nnx.Module):
    def __init__(self) -> None:
        self.calls = nnx.Variable(jnp.zeros((), jnp.int32))

    def __call__(self, x: jax.Array) -> jax.Array:
        self.calls.value += 1
        return x * self.calls.value


def test_nnx_training_state_is_input_and_output() -> None:
    model = _Model(nnx.Rngs(0))
    graphdef, params, state = nnx.split(model, nnx.Param, ...)

    def step(state: nnx.State, x: jax.Array) -> tuple[jax.Array, nnx.State]:
        model = nnx.merge(graphdef, params, state)
        y = model(x)
        return y, nnx.state(model, nnx.Not(nnx.Param))

    results = _assert_steps_match(step, state, _batches(6))
    # A new dropout mask on every call: the key stream advances in the state.
    masks = [result[0] == 0 for result in results]
    assert any(not np.array_equal(masks[0], mask) for mask in masks[1:])


def test_nnx_state_names_follow_the_module_paths() -> None:
    graphdef, params, state = nnx.split(_Model(nnx.Rngs(0)), nnx.Param, ...)

    def step(state: nnx.State, x: jax.Array) -> jax.Array:
        return nnx.merge(graphdef, params, state)(x)

    model = to_onnx(step, [state, ("B", 6)])
    assert [value.name for value in model.graph.input] == [
        "in_0.blocks.0.dropout.rngs.count",
        "in_0.blocks.0.dropout.rngs.key",
        "in_0.blocks.0.norm.mean",
        "in_0.blocks.0.norm.var",
        "in_1",
    ]


def test_linen_batch_stats_are_input_and_output() -> None:
    class Model(nn.Module):
        @nn.compact
        def __call__(self, x: jax.Array) -> jax.Array:
            x = nn.Dense(4)(x)
            x = nn.BatchNorm(use_running_average=False, momentum=0.8)(x)
            return nn.relu(x)

    model = Model()
    batches = _batches(6)
    variables = model.init(jax.random.key(0), batches[0])

    def step(batch_stats: Any, x: jax.Array) -> tuple[jax.Array, Any]:
        y, updates = model.apply(
            {"params": variables["params"], "batch_stats": batch_stats},
            x,
            mutable=["batch_stats"],
        )
        return y, updates["batch_stats"]

    _assert_steps_match(step, variables["batch_stats"], batches)


@pytest.mark.parametrize("mode", ["ema", "batch"])
def test_equinox_state_is_input_and_output(mode: str) -> None:
    norm, state = eqx.nn.make_with_state(eqx.nn.BatchNorm)(
        4, axis_name="batch", momentum=0.8, mode=mode
    )

    def step(state: Any, x: jax.Array) -> tuple[jax.Array, Any]:
        return jax.vmap(norm, axis_name="batch", in_axes=(0, None), out_axes=(0, None))(
            x, state
        )

    _assert_steps_match(step, state, _batches(4))


def test_allclose_accepts_a_pytree_and_typed_keys(tmp_path: Any) -> None:
    def fn(state: dict[str, Any], x: jax.Array) -> dict[str, Any]:
        key, sample_key = jax.random.split(state["key"])
        noise = jax.random.normal(sample_key, x.shape)
        return {"key": key, "y": state["scale"] * x + noise}

    state = {"key": jax.random.key(3), "scale": np.float32([1.0, 2.0])}
    path = to_onnx(
        fn,
        [state, ("B", 2)],
        return_mode="file",
        output_path=tmp_path / "model.onnx",
    )
    for batch in (1, 5):
        matches, message = allclose(fn, path, [state, np.ones((batch, 2), np.float32)])
        assert matches, message


def test_layouts_refer_to_arguments() -> None:
    def fn(state: dict[str, jax.Array], image: jax.Array) -> jax.Array:
        return image * state["scale"]

    model = to_onnx(
        fn, [{"offset": (3,), "scale": (3,)}, (1, 8, 6, 3)], inputs_as_nchw=[1]
    )
    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in model.graph.input
    }
    assert shapes == {"in_0.offset": [3], "in_0.scale": [3], "in_1": [1, 3, 8, 6]}
    with pytest.raises(ValueError, match="Input 0 is a pytree"):
        to_onnx(fn, [{"scale": (3,)}, (1, 8, 6, 3)], inputs_as_nchw=[0])


@pytest.mark.parametrize(
    ("prepare", "operation", "difference"),
    [
        (
            lambda model: None,
            "nnx.BatchNorm at 'blocks.0.norm' in training mode",
            "running statistics",
        ),
        (
            lambda model: setattr(model.blocks[0].norm, "use_running_average", True),
            "nnx.Dropout at 'blocks.0.dropout' in training mode",
            "random",
        ),
    ],
)
def test_training_mode_is_explained(
    prepare: Callable[[_Model], None], operation: str, difference: str
) -> None:
    model = _Model(nnx.Rngs(0))
    prepare(model)
    with pytest.raises(UnfaithfulExportError) as caught:
        to_onnx(model, [("B", 6)])
    assert caught.value.operation == operation
    assert difference in caught.value.difference
    assert any("model.eval()" in choice for choice in caught.value.choices)
    assert "faithful_inference" in str(caught.value)


def test_eval_mode_exports_inference() -> None:
    model = _Model(nnx.Rngs(0))
    model.eval()
    exported = to_onnx(model, [("B", 6)])
    batch = _batches(6)[0]
    session = ort.InferenceSession(exported.SerializeToString())
    (actual,) = session.run(None, {"in_0": batch})
    np.testing.assert_allclose(actual, np.asarray(model(batch)), rtol=1e-5, atol=1e-5)


def test_assigned_variables_are_explained() -> None:
    with pytest.raises(UnfaithfulExportError, match="assigns a new value") as caught:
        to_onnx(_Counter(), [(2, 3)])
    assert caught.value.operation == "_Counter"

    counter = _Counter()
    graphdef, state = nnx.split(counter)

    def step(state: nnx.State, x: jax.Array) -> tuple[jax.Array, nnx.State]:
        counter = nnx.merge(graphdef, state)
        return counter(x), nnx.state(counter)

    _assert_steps_match(step, state, _batches(3))


@pytest.mark.parametrize(
    ("fn", "operation"),
    [
        (lambda x: jax.pure_callback(np.sin, x, x), "jax.pure_callback"),
        (
            lambda x: jax.experimental.io_callback(np.sin, x, x),
            "jax.experimental.io_callback",
        ),
        (lambda x: (jax.debug.callback(print, x), x)[1], "jax.debug.callback"),
    ],
)
def test_python_callbacks_are_explained(
    fn: Callable[[jax.Array], jax.Array], operation: str
) -> None:
    with pytest.raises(UnfaithfulExportError) as caught:
        to_onnx(fn, [(2, 3)])
    assert caught.value.operation == operation
    # The error names the line that made the call.
    assert any("test_state_updates.py" in note for note in caught.value.__notes__)


def test_the_error_is_a_not_implemented_error() -> None:
    error = UnfaithfulExportError("op", "it differs.", ["first", "second"])
    assert isinstance(error, NotImplementedError)
    assert str(error) == (
        "op: it differs.\nTo proceed, choose one:\n  - first\n  - second"
    )
