# tests/extra_tests/converter/test_io_names.py

from __future__ import annotations

import logging

import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest
import jax.numpy as jnp

from jax2onnx.converter import conversion_api
from jax2onnx.user_interface import to_onnx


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
    baseline_names = [value.name for value in baseline.graph.outputs]
    assert len(baseline_names) == 2
    assert all(value.is_initializer() for value in baseline.graph.outputs)

    swapped_names = [baseline_names[1], baseline_names[0]]
    ir_model = to_onnx(
        _constant_pair,
        inputs=[],
        output_names=swapped_names,
        return_mode="ir",
    )

    assert [value.name for value in ir_model.graph.outputs] == swapped_names
    assert sorted(ir_model.graph.initializers.keys()) == sorted(swapped_names)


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

    baseline = to_onnx(_constant_pair, inputs=[], return_mode="ir")
    baseline_names = [value.name for value in baseline.graph.outputs]
    swapped_names = [baseline_names[1], baseline_names[0]]

    ir_model = to_onnx(
        _constant_pair,
        inputs=[],
        output_names=swapped_names,
        return_mode="ir",
    )

    assert calls == [swapped_names]
    assert [value.name for value in ir_model.graph.outputs] == swapped_names


def test_custom_output_names_support_tmp_prefix_targets():
    baseline = to_onnx(_constant_pair, inputs=[], return_mode="ir")
    baseline_names = [value.name for value in baseline.graph.outputs]
    target_names = ["__j2o_tmp_io_name_1", baseline_names[0]]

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


def test_default_names_unchanged_when_no_custom_names():
    model = to_onnx(_identity, inputs=[(2,)])
    assert [value.name for value in model.graph.input] == ["in_0"]


def test_input_names_length_mismatch_raises():
    with pytest.raises(ValueError, match="input_names length"):
        to_onnx(_identity, inputs=[(2,)], input_names=["x", "y"])


def test_output_names_length_mismatch_raises():
    with pytest.raises(ValueError, match="output_names length"):
        to_onnx(_identity, inputs=[(2,)], output_names=["y0", "y1"])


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
