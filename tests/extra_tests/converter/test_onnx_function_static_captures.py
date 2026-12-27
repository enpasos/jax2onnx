# tests/extra_tests/converter/test_onnx_function_static_captures.py

"""Static configuration must select the matching specialized function body."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import onnx_function, to_onnx


@onnx_function
def _ragged_configuration(x, *, axes):
    return x + axes[0][0]


@onnx_function(unique=True)
def _unique_ragged_configuration(x, *, axes):
    return x + axes[0][0]


def _call_ragged_configuration(x):
    return (
        _ragged_configuration(x, axes=((0,), (1, 2))),
        _ragged_configuration(x, axes=((1,), (0, 2))),
    )


def _call_unique_ragged_configuration(x):
    return (
        _unique_ragged_configuration(x, axes=((0,), (1, 2))),
        _unique_ragged_configuration(x, axes=((1,), (0, 2))),
    )


@onnx_function(unique=True)
def _dictionary_configuration(x, *, config):
    return x * config["scale"] + config["bias"]


def _call_dictionary_configuration(x):
    return (
        _dictionary_configuration(x, config={"scale": 2.0, "bias": 1.0}),
        _dictionary_configuration(x, config={"scale": 2.0, "bias": 1.0}),
        _dictionary_configuration(x, config={"scale": 2.0, "bias": 3.0}),
    )


def _call_mutated_dictionary_configuration(x):
    config = {"scale": 2.0, "bias": 1.0}
    first = _dictionary_configuration(x, config=config)
    config["bias"] = 3.0
    second = _dictionary_configuration(x, config=config)
    return first, second


@onnx_function(unique=True)
def _array_configuration(x, *, config):
    return x + config[0]


def _call_mutated_array_configuration(x):
    config = np.asarray([1.0, 2.0], dtype=np.float32)
    first = _array_configuration(x, config=config)
    config[0] = 3.0
    second = _array_configuration(x, config=config)
    return first, second


@onnx_function(unique=True)
def _ordered_dictionary_configuration(x, *, config):
    return x + next(iter(config.values()))


def _call_ordered_dictionary_configuration(x):
    return (
        _ordered_dictionary_configuration(x, config={"first": 1.0, "second": 2.0}),
        _ordered_dictionary_configuration(x, config={"second": 2.0, "first": 1.0}),
    )


@onnx_function(unique=True)
def _static_mode(x, *, mode):
    return x + 1.0 if mode == "left" else x * 2.0


def _call_static_mode(x):
    return _static_mode(x, mode="left"), _static_mode(x, mode="right")


@onnx_function(unique=True)
def _static_boolean(x, *, add):
    return x + 1.0 if add else x * 2.0


def _call_static_boolean(x):
    return _static_boolean(x, add=True), _static_boolean(x, add=False)


@onnx_function(unique=True)
def _static_axes(x, *, axes):
    return jnp.transpose(x, axes)


def _call_static_axes(x):
    return _static_axes(x, axes=(1, 0)), _static_axes(x, axes=(0, 1))


@onnx_function(unique=True)
def _static_weak_scalar(x, *, config):
    return x + config["scalar"]


@pytest.fixture
def _float32_jax_configuration():
    previous = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", False)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


def test_static_jax_arrays_with_equal_contents_keep_distinct_weakness(
    _float32_jax_configuration,
):
    weak = jnp.asarray(2048.0)
    strong = jnp.asarray(2048.0, dtype=weak.dtype)
    assert weak.weak_type and not strong.weak_type

    def call_pair(x):
        return (
            _static_weak_scalar(x, config={"scalar": weak}),
            _static_weak_scalar(x, config={"scalar": strong}),
        )

    x = np.asarray([1.0], dtype=np.float16)
    model = to_onnx(call_pair, [x], input_names=["x"])
    onnx.checker.check_model(model, full_check=True)
    native_input = jnp.asarray(x)
    expected = call_pair(native_input)

    def fresh_call(values):
        return call_pair(values)

    compiled = jax.jit(fresh_call)
    for result in (compiled(native_input), compiled(native_input)):
        for actual, reference in zip(result, expected):
            assert actual.dtype == reference.dtype
            assert actual.shape == reference.shape
            np.testing.assert_array_equal(actual, reference)

    assert len(model.functions) == 2
    assert expected[0].dtype == np.float16
    assert expected[1].dtype == np.float32
    np.testing.assert_array_equal(expected[0], np.asarray([2048.0], dtype=np.float16))
    np.testing.assert_array_equal(expected[1], np.asarray([2049.0], dtype=np.float32))
    for optimization in (
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    ):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = optimization
        session = ort.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        results = session.run(None, {"x": x})
        for actual, reference in zip(results, expected):
            assert actual.dtype == reference.dtype
            assert actual.shape == reference.shape
            np.testing.assert_array_equal(actual, reference)


def _export_session(target, input_shape=(2,)):
    model = to_onnx(
        target,
        inputs=[jax.ShapeDtypeStruct(input_shape, jnp.float32)],
        input_names=["x"],
    )
    onnx.checker.check_model(model, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    return model, session


@pytest.mark.parametrize("under_jit", [False, True], ids=["direct", "jit"])
@pytest.mark.parametrize(
    "target,transposes",
    [
        (_call_static_mode, False),
        (_call_static_boolean, False),
        (_call_static_axes, True),
    ],
    ids=["string-mode", "python-bool", "transpose-axes"],
)
def test_static_configuration_remains_static_during_abstract_eval(
    target, transposes, under_jit
):
    original_target = target
    if under_jit:

        def target(x):
            return jax.jit(original_target)(x)

    model, session = _export_session(target, input_shape=(2, 3))
    assert len(model.functions) == 2
    x = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    first, second = session.run(None, {"x": x})
    expected_first, expected_second = (x.T, x) if transposes else (x + 1.0, x * 2.0)
    np.testing.assert_array_equal(first, expected_first)
    np.testing.assert_array_equal(second, expected_second)


@pytest.mark.parametrize(
    "target", [_call_ragged_configuration, _call_unique_ragged_configuration]
)
def test_distinct_ragged_static_arguments_use_distinct_function_bodies(target):
    model, session = _export_session(target)
    assert len(model.functions) == 2
    for values in ([2.0, 3.0], [-4.0, 7.0]):
        x = np.asarray(values, dtype=np.float32)
        first, second = session.run(None, {"x": x})
        np.testing.assert_array_equal(first, x)
        np.testing.assert_array_equal(second, x + 1.0)


def test_equal_dictionary_configuration_reuses_only_the_matching_function():
    model, session = _export_session(_call_dictionary_configuration)
    assert len(model.functions) == 2
    x = np.asarray([2.0, 3.0], dtype=np.float32)
    first, repeated, distinct = session.run(None, {"x": x})
    np.testing.assert_array_equal(first, x * 2.0 + 1.0)
    np.testing.assert_array_equal(repeated, first)
    np.testing.assert_array_equal(distinct, x * 2.0 + 3.0)


def test_dictionary_iteration_order_can_select_a_different_function_body():
    model, session = _export_session(_call_ordered_dictionary_configuration)
    assert len(model.functions) == 2
    x = np.asarray([2.0, 3.0], dtype=np.float32)
    first, reordered = session.run(None, {"x": x})
    np.testing.assert_array_equal(first, x + 1.0)
    np.testing.assert_array_equal(reordered, x + 2.0)


@pytest.mark.parametrize(
    "target, scale",
    [
        (_call_mutated_dictionary_configuration, 2.0),
        (_call_mutated_array_configuration, 1.0),
    ],
)
def test_each_call_snapshots_its_mutable_static_configuration(target, scale):
    model, session = _export_session(target)
    assert len(model.functions) == 2
    x = np.asarray([2.0, 3.0], dtype=np.float32)
    first, changed = session.run(None, {"x": x})
    np.testing.assert_array_equal(first, x * scale + 1.0)
    np.testing.assert_array_equal(changed, x * scale + 3.0)
