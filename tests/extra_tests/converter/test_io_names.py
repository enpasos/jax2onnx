# tests/extra_tests/converter/test_io_names.py

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import logging
from typing import Any, NamedTuple

import equinox as eqx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest

from jax2onnx import StateInput, onnx_function
from jax2onnx.converter import conversion_api
from jax2onnx.user_interface import to_onnx
from tests.extra_tests.helpers.runtime import assert_matches_jax, model_nodes


def _add(x, y):
    return x + y


def _identity(x):
    return x


def _plus_one(x):
    return x + 1


def _identity_with_flag(x, deterministic: bool = True):
    return x if deterministic else x


def _constant_pair():
    return jnp.array([1.0], dtype=jnp.float32), jnp.array([2.0], dtype=jnp.float32)


def _names(values: Any) -> list[str]:
    return [value.name for value in values]


def test_custom_io_names_proto_mode():
    model = to_onnx(
        _add,
        inputs=[(2, 3), (2, 3)],
        input_names=["lhs", "rhs"],
        output_names=["sum_out"],
    )

    assert [value.name for value in model.graph.input] == ["lhs", "rhs"]
    assert [value.name for value in model.graph.output] == ["sum_out"]


def test_custom_io_names_ir_mode():
    ir_model = to_onnx(
        _add,
        inputs=[(2, 3), (2, 3)],
        input_names=["lhs", "rhs"],
        output_names=["sum_out"],
        return_mode="ir",
    )

    assert [value.name for value in ir_model.graph.inputs] == ["lhs", "rhs"]
    assert [value.name for value in ir_model.graph.outputs] == ["sum_out"]


def test_custom_io_names_with_nchw_boundary():
    model = to_onnx(
        _plus_one,
        inputs=[(1, 8, 8, 3)],
        inputs_as_nchw=[0],
        outputs_as_nchw=[0],
        input_names=["image"],
        output_names=["image_nchw"],
    )

    assert [value.name for value in model.graph.input] == ["image"]
    assert [value.name for value in model.graph.output] == ["image_nchw"]


def test_custom_output_names_support_swapping_constant_initializers():
    baseline = to_onnx(_constant_pair, inputs=[], return_mode="ir")
    assert _names(baseline.graph.outputs) == ["out_0", "out_1"]
    assert all(value.is_initializer() for value in baseline.graph.outputs)

    # Inside the model, the two constants are called const_0 and const_1.
    swapped_names = ["const_1", "const_0"]
    ir_model = to_onnx(
        _constant_pair,
        inputs=[],
        output_names=swapped_names,
        return_mode="ir",
    )

    assert [value.name for value in ir_model.graph.outputs] == swapped_names
    assert sorted(ir_model.graph.initializers.keys()) == sorted(swapped_names)
    values = [value.const_value.numpy().item() for value in ir_model.graph.outputs]
    assert values == [1.0, 2.0]


def test_custom_output_names_delegate_to_onnx_ir_rename_helper(monkeypatch):
    calls: list[list[str]] = []

    def _fake_rename(values, names):
        calls.append(list(names))
        temp_names = [f"__fake_tmp_{idx}" for idx, _ in enumerate(values)]
        for value, temp_name in zip(values, temp_names):
            value.name = temp_name
        for value, name in zip(values, names):
            value.name = name

    monkeypatch.setattr(ir.convenience, "rename_values", _fake_rename, raising=False)

    swapped_names = ["const_1", "const_0"]
    ir_model = to_onnx(
        _constant_pair,
        inputs=[],
        output_names=swapped_names,
        return_mode="ir",
    )

    assert calls == [swapped_names]
    assert [value.name for value in ir_model.graph.outputs] == swapped_names


def test_custom_output_names_support_tmp_prefix_targets():
    target_names = ["__j2o_tmp_io_name_1", "const_0"]

    ir_model = to_onnx(
        _constant_pair,
        inputs=[],
        output_names=target_names,
        return_mode="ir",
    )

    assert [value.name for value in ir_model.graph.outputs] == target_names
    assert sorted(ir_model.graph.initializers.keys()) == sorted(target_names)


def _run(model, **inputs):
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return session.run(None, inputs)


@pytest.mark.parametrize("input_names", [["x"], None])
def test_an_output_that_is_an_input_has_its_own_name(input_names):
    model = to_onnx(
        lambda x: (x, x + 1),
        inputs=[(2,)],
        input_names=input_names,
        output_names=["same", "next"],
    )
    onnx.checker.check_model(model, full_check=True)

    (name,) = [value.name for value in model.graph.input]
    assert name == ("in_0" if input_names is None else "x")
    assert [value.name for value in model.graph.output] == ["same", "next"]
    x = np.asarray([1, 2], np.float32)
    same, following = _run(model, **{name: x})
    np.testing.assert_array_equal(same, x)
    np.testing.assert_array_equal(following, x + 1)


def test_an_input_and_an_output_can_share_a_name():
    model = to_onnx(_identity, inputs=[(2,)], input_names=["x"], output_names=["x"])

    assert [value.name for value in model.graph.input] == ["x"]
    assert [value.name for value in model.graph.output] == ["x"]
    assert not model.graph.node


def test_equal_outputs_have_their_own_names():
    def twice(x):
        back = jnp.transpose(jnp.transpose(x))
        return back, back, jnp.zeros(2), jnp.zeros(2)

    model = to_onnx(twice, inputs=[(2, 3)], output_names=["a", "b", "c", "d"])
    onnx.checker.check_model(model, full_check=True)

    assert [value.name for value in model.graph.output] == ["a", "b", "c", "d"]
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    for actual, expected in zip(
        _run(model, in_0=x), (x, x, np.zeros(2), np.zeros(2)), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)


class _Pair(NamedTuple):
    value: Any
    logits: Any


@jax.tree_util.register_dataclass
@dataclass
class _Statistics:
    mean: Any
    count: Any


@jax.tree_util.register_pytree_node_class
class _Box:
    """A container without names, whose constructor accepts arrays only."""

    def __init__(self, *arrays: Any) -> None:
        self.arrays = [jnp.asarray(array) for array in arrays]

    def tree_flatten(self) -> tuple[list[Any], None]:
        return self.arrays, None

    @classmethod
    def tree_unflatten(cls, _: None, arrays: Any) -> _Box:
        return cls(*arrays)


class _Module(eqx.Module):
    scale: Any
    offsets: tuple[Any, Any]


@pytest.mark.parametrize(
    "function, names",
    [
        (lambda x: x + 1, ["out_0"]),
        (lambda x: x, ["out_0"]),
        (lambda x: (jnp.sin(x), x + 1), ["out_0", "out_1"]),
        (lambda x: [x, x, jnp.ones(2)], ["out_0", "out_1", "out_2"]),
        (lambda x: (None, x * 2), ["out_1"]),
        (lambda x: {"std": x + 1, "mean": x}, ["mean", "std"]),
        (lambda x: OrderedDict(std=x + 1, mean=x), ["std", "mean"]),
        (lambda x: {7: x + 1}, ["7"]),
        (
            lambda x: (x, {"mean": x + 1, "all": [x, x * 2]}),
            ["out_0", "out_1.all.0", "out_1.all.1", "out_1.mean"],
        ),
        (lambda x: _Pair(x, x * 2), ["value", "logits"]),
        (lambda x: {"head": _Pair(x, x * 2)}, ["head.value", "head.logits"]),
        (lambda x: _Statistics(x + 1, x * 2), ["mean", "count"]),
        (
            lambda x: _Module(x + 1, (x, x * 2)),
            ["scale", "offsets.0", "offsets.1"],
        ),
        (lambda x: _Box(x + 1, x * 2), ["out_0", "out_1"]),
        (lambda x: nnx.Param(x + 1), ["out_0"]),
        (lambda x: (x, nnx.Param(x + 1)), ["out_0", "out_1"]),
        (lambda x: {"scale": nnx.Param(x + 1)}, ["scale"]),
        (
            lambda x: {"cache": nnx.Variable({"key": x + 1, "value": x * 2})},
            ["cache.key", "cache.value"],
        ),
        (lambda x: {"a": {"b": x + 1}, "a.b": x * 2}, ["a.b", "a.b_1"]),
        (lambda x: {"in_0": x + 1, "": x * 2}, ["out_0", "in_0_1"]),
        (lambda x: jax.lax.complex(x, x + 1), ["out_0"]),
    ],
)
def test_outputs_are_named_after_their_place_in_the_result(
    function: Callable[[Any], Any], names: list[str]
) -> None:
    model = assert_matches_jax(function, np.asarray([0.25, -2], np.float32))
    assert _names(model.graph.input) == ["in_0"]
    assert _names(model.graph.output) == names


def test_outputs_of_a_module_state() -> None:
    model = nnx.BatchNorm(2, use_running_average=True, rngs=nnx.Rngs(0))
    exported = to_onnx(lambda x: (model(x), nnx.state(model)), [("B", 2)])
    assert _names(exported.graph.output) == [
        "out_0",
        "out_1.bias",
        "out_1.mean",
        "out_1.scale",
        "out_1.var",
    ]


def test_outputs_that_are_random_keys() -> None:
    def split(words: Any) -> Any:
        first, second = jax.random.split(jax.random.wrap_key_data(words))
        return {"next": first, "used": second}

    words = jax.random.key_data(jax.random.key(3))
    model = assert_matches_jax(split, words)
    assert _names(model.graph.output) == ["next", "used"]


def test_a_call_parameter_and_an_output_can_have_the_same_name() -> None:
    dropout = nnx.Dropout(0.5, rngs=nnx.Rngs(0))
    options: dict[str, Any] = {"input_params": {"deterministic": True}}

    model = to_onnx(
        lambda x, deterministic: {"deterministic": x + 1}, [(2,)], **options
    )
    assert _names(model.graph.input) == ["in_0"]
    assert _names(model.graph.output) == ["deterministic"]

    model = to_onnx(
        lambda x, deterministic: {
            "deterministic": dropout(x, deterministic=deterministic)
        },
        [(2,)],
        **options,
    )
    assert _names(model.graph.input) == ["in_0", "deterministic"]
    assert _names(model.graph.output) == ["deterministic_1"]


class _ReturnsItsKernel(nnx.Module):
    def __init__(self) -> None:
        self.linear = nnx.Linear(2, 2, rngs=nnx.Rngs(0))

    def __call__(self, x: Any) -> Any:
        return self.linear(x), self.linear.kernel[...]


def test_declared_state_that_is_an_output() -> None:
    module = _ReturnsItsKernel()
    state = [StateInput(module.linear.kernel[...], "kernel")]
    model = to_onnx(module, [(3, 2)], state=state)
    onnx.checker.check_model(model, full_check=True)

    assert _names(model.graph.input) == ["in_0", "kernel"]
    assert _names(model.graph.output) == ["out_0", "out_1"]
    kernel = np.asarray(module.linear.kernel[...])
    (_, returned) = _run(model, in_0=np.ones((3, 2), np.float32))
    np.testing.assert_array_equal(returned, kernel)


@onnx_function
def _layer_function(x: Any) -> Any:
    return jnp.tanh(x) + 1


def test_inner_values_give_way() -> None:
    # The layer names its result out_0, also in the bodies of the loop and the branch.
    linear = nnx.Linear(3, 3, rngs=nnx.Rngs(0))

    def step(carry: Any, row: Any) -> tuple[Any, Any]:
        carry = jnp.tanh(linear(carry + row))
        carry = jax.lax.cond(carry.sum() > 0, linear, lambda c: c - 1, carry)
        return carry, linear(row)

    def program(x: Any) -> Any:
        last, rows = jax.lax.scan(step, x[0], x)
        return linear(last), _layer_function(rows)

    x = np.linspace(-1, 1, 12, dtype=np.float32).reshape(4, 3)
    model = assert_matches_jax(program, x)
    assert _names(model.graph.output) == ["out_0", "out_1"]

    def inner_names(model: onnx.ModelProto) -> set[str]:
        inputs, outputs = _names(model.graph.input), _names(model.graph.output)
        # A function has its own names.
        del model.functions[:]
        found = [name for node in model_nodes(model) for name in node.output if name]
        assert max(Counter(found).values()) == 1
        return {*found, *_names(model.graph.initializer)} - {*inputs, *outputs}

    # Every name inside the model can be the name of an output.
    names = sorted(inner_names(model))
    for first, second in zip(names[::2], names[1::2]):
        given = to_onnx(program, [(4, 3)], output_names=[first, second])
        assert _names(given.graph.output) == [first, second]
        assert not {first, second} & inner_names(given)


def test_an_unused_input_in_nchw_layout_stays() -> None:
    shapes = [(1, 4, 5, 3), (2,)]
    model = to_onnx(lambda image, x: x + 1, shapes, inputs_as_nchw=[0])
    assert _names(model.graph.input) == ["in_0_nchw", "in_1"]
    model = to_onnx(
        lambda image, x: x + 1, shapes, inputs_as_nchw=[0], input_names=["image", "x"]
    )
    assert _names(model.graph.input) == ["image", "x"]


def test_outputs_in_nchw_layout_have_default_names() -> None:
    model = to_onnx(
        _plus_one, [("B", 8, 6, 3)], inputs_as_nchw=[0], outputs_as_nchw=[0]
    )
    assert _names(model.graph.input) == ["in_0_nchw"]
    assert _names(model.graph.output) == ["out_0"]


def test_an_output_cannot_have_the_name_of_an_input():
    with pytest.raises(ValueError, match="More than one input or output .* in_0"):
        to_onnx(_plus_one, inputs=[(2,)], output_names=["in_0"])


def test_input_names_length_mismatch_raises():
    with pytest.raises(ValueError, match="input_names length"):
        to_onnx(_identity, inputs=[(2,)], input_names=["x", "y"])


def test_output_names_length_mismatch_raises():
    with pytest.raises(ValueError, match="output_names length"):
        to_onnx(_identity, inputs=[(2,)], output_names=["y0", "y1"])


@pytest.mark.parametrize(
    ("given", "names"),
    [
        (["y", "stats"], ["y", "stats.max", "stats.mean"]),
        (["y", "largest", "average"], ["y", "largest", "average"]),
    ],
)
def test_output_names_for_returned_elements_or_for_arrays(given, names):
    def program(x):
        return x + 1, {"mean": x.mean(), "max": x.max()}

    model = to_onnx(program, [(3,)], output_names=given)
    assert [output.name for output in model.graph.output] == names


def test_one_output_name_for_a_dictionary():
    model = to_onnx(lambda x: {"b": x + 1, "a": x}, [(3,)], output_names=["y"])
    assert [output.name for output in model.graph.output] == ["y.a", "y.b"]


@pytest.mark.parametrize(
    ("given", "names"),
    [
        (None, ["in_0.a.0", "in_0.b", "in_1"]),
        (["state", "x"], ["state.a.0", "state.b", "x"]),
    ],
)
def test_inputs_are_named_after_their_place_in_an_argument(given, names):
    def program(state, x):
        return state["a"][0] * x + state["b"]

    inputs = [{"b": (3,), "a": [(1,)]}, ("B", 3)]
    model = to_onnx(program, inputs, input_names=given)
    assert [value.name for value in model.graph.input] == names


def test_duplicate_custom_names_raises():
    with pytest.raises(ValueError, match="must be unique"):
        to_onnx(_add, inputs=[(2,), (2,)], input_names=["x", "x"])


def test_empty_custom_name_raises():
    with pytest.raises(ValueError, match="non-empty string"):
        to_onnx(_identity, inputs=[(2,)], output_names=[""])


def test_input_names_do_not_collide_with_input_params():
    with pytest.raises(ValueError, match="input_names collide"):
        to_onnx(
            _identity_with_flag,
            inputs=[(2,)],
            input_params={"deterministic": True},
            input_names=["deterministic"],
        )


def test_invalid_inputs_as_nchw_index_raises():
    with pytest.raises(ValueError, match="inputs_as_nchw index 1 is out of range"):
        to_onnx(_identity, inputs=[(1, 8, 8, 3)], inputs_as_nchw=[1])


def test_invalid_outputs_as_nchw_index_raises():
    with pytest.raises(ValueError, match="outputs_as_nchw index 1 is out of range"):
        to_onnx(_identity, inputs=[(1, 8, 8, 3)], outputs_as_nchw=[1])


def test_nonfatal_optimize_graph_failure_is_logged(monkeypatch, caplog):
    def _boom(_model):
        raise RuntimeError("optimizer boom")

    monkeypatch.setattr(conversion_api, "optimize_graph", _boom)

    with caplog.at_level(logging.WARNING, logger=conversion_api.__name__):
        model = to_onnx(_identity, inputs=[(2,)], return_mode="ir")

    assert model is not None
    assert "optimize_graph skipped after RuntimeError: optimizer boom" in caplog.text


def test_strict_optimize_graph_failure_env_reraises(monkeypatch):
    def _boom(_model):
        raise RuntimeError("optimizer boom")

    monkeypatch.setattr(conversion_api, "optimize_graph", _boom)
    monkeypatch.setenv("JAX2ONNX_STRICT_OPTIMIZER_FAILURES", "1")

    with pytest.raises(RuntimeError, match="optimizer boom"):
        to_onnx(_identity, inputs=[(2,)], return_mode="ir")
