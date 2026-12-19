# tests/extra_tests/loop/test_sub_byte_loop_state.py

"""ONNX Runtime has no Loop kernel for INT4, UINT4, INT2 or UINT2 state."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from jax2onnx import StateInput, to_onnx

ort: Any = pytest.importorskip("onnxruntime")

_CODES = np.arange(-8, 8).reshape(4, 4)
_X = np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(3, 4)
_SUB_BYTE = {
    onnx.TensorProto.INT4,
    onnx.TensorProto.UINT4,
    onnx.TensorProto.INT2,
    onnx.TensorProto.UINT2,
}


def _weights(dtype: Any) -> jax.Array:
    """Return the codes of ``_CODES`` that fit ``dtype``, wrapped around its range."""
    info = jnp.iinfo(dtype)
    low, size = int(info.min), int(info.max) - int(info.min) + 1
    return jnp.asarray(low + (_CODES - _CODES.min()) % size, dtype)


def _loops(graph: onnx.GraphProto) -> list[onnx.NodeProto]:
    found = []
    for node in graph.node:
        if node.op_type == "Loop":
            found.append(node)
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.GRAPH:
                found += _loops(attribute.g)
    return found


def _check(model: onnx.ModelProto, fn: Callable[[Any], Any]) -> None:
    onnx.checker.check_model(model, full_check=True)
    for loop in _loops(model.graph):
        (body,) = [a.g for a in loop.attribute if a.name == "body"]
        types = {value.type.tensor_type.elem_type for value in body.input}
        assert not types & _SUB_BYTE
    for level in (
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    ):
        options = ort.SessionOptions()
        options.graph_optimization_level = level
        session = ort.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        (actual,) = session.run(None, {session.get_inputs()[0].name: _X})
        np.testing.assert_allclose(actual, fn(_X), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("dtype", "opset"),
    [
        pytest.param(jnp.int4, 21, id="int4"),
        pytest.param(jnp.uint4, 21, id="uint4"),
        pytest.param(jnp.int2, 25, id="int2"),
        pytest.param(jnp.uint2, 25, id="uint2"),
    ],
)
def test_mapped_body_closes_over_sub_byte_codes(dtype: Any, opset: int) -> None:
    weights = _weights(dtype)

    def fn(xs: Any) -> Any:
        return jax.lax.map(lambda x: x @ weights.astype(jnp.float32), xs)

    _check(to_onnx(fn, [_X], opset=opset), fn)


def test_scan_over_stacked_four_bit_codes_casts_back_each_step() -> None:
    stacked = jnp.stack([_weights(jnp.int4)] * 3) // jnp.int4(2)

    def fn(xs: Any) -> Any:
        def step(carry: Any, weight: Any) -> tuple[Any, None]:
            return carry @ weight.astype(jnp.float32), None

        return jax.lax.scan(step, xs, stacked)[0]

    model = to_onnx(fn, [_X], opset=21)

    _check(model, fn)
    (loop,) = _loops(model.graph)
    (body,) = [a.g for a in loop.attribute if a.name == "body"]
    # Only the step that the body takes is cast back, not the whole sequence.
    gather = next(node for node in body.node if node.op_type == "Gather")
    readers = [node.op_type for node in body.node if gather.output[0] in node.input]
    assert readers == ["Cast"]


def test_fixed_four_bit_state_keeps_its_initializer() -> None:
    weights = _weights(jnp.int4)

    def fn(weights: Any, xs: Any) -> Any:
        return jax.lax.map(lambda x: x @ weights.astype(jnp.float32), xs)

    model = to_onnx(
        jax.tree_util.Partial(fn, weights),
        [_X],
        state=[StateInput(weights, "weights", overridable=False)],
        opset=21,
    )

    (stored,) = [t for t in model.graph.initializer if t.name == "weights"]
    assert stored.data_type == onnx.TensorProto.INT4
    _check(model, lambda xs: fn(weights, xs))
