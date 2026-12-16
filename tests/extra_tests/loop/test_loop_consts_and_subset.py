# tests/extra_tests/loop/test_loop_consts_and_subset.py

import jax
import numpy as np
import onnx
import onnxruntime as ort
import jax.numpy as jnp
import pytest
from jax import lax

from jax2onnx.user_interface import to_onnx


def _fn_subset_outputs():
    dt1 = jnp.asarray(0.1, dtype=jnp.float64)
    dt2 = jnp.asarray(0.2, dtype=jnp.float64)

    def simulate():
        def step(carry, _):
            carry = carry + dt1 + dt2
            y1 = carry
            y2 = 2.0 * carry
            return carry, (y1, y2)

        _, ys = lax.scan(step, jnp.array(0.0, jnp.float64), xs=None, length=3)
        y1, _ = ys
        return y1

    return simulate


def test_loop_consts_and_subset_loads(tmp_path):
    with jax.enable_x64(True):
        model = to_onnx(
            _fn_subset_outputs(),
            inputs=[],
            model_name="loop_subset_ir",
        )
        out_path = tmp_path / "loop_subset_ir.onnx"
        onnx.save_model(model, out_path)
        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        (out,) = sess.run(None, {})
        assert out.shape == (3,)


def _padded_rows(x):
    return lax.map(lambda row: jnp.concatenate([row, jnp.zeros((3,), row.dtype)]), x)


def _padded_rows_of_each_item(x):
    return lax.map(_padded_rows, x)


def _initializers_nothing_reads(graph: onnx.GraphProto) -> list[str]:
    def read_in(scope: onnx.GraphProto) -> set[str]:
        names = {value.name for value in scope.output}
        for node in scope.node:
            names.update(node.input)
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    names |= read_in(attr.g)
        return names

    names = read_in(graph)
    unread = [tensor.name for tensor in graph.initializer if tensor.name not in names]
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                unread += _initializers_nothing_reads(attr.g)
    return unread


@pytest.mark.parametrize(
    ("fn", "shape"),
    [(_padded_rows, (5, 4)), (_padded_rows_of_each_item, (2, 5, 4))],
    ids=["one loop", "a loop in a loop body"],
)
def test_loop_bodies_hold_no_initializer_that_nothing_reads(fn, shape):
    model = to_onnx(fn, inputs=[shape], model_name="loop_body_initializers")

    assert _initializers_nothing_reads(model.graph) == []
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (out,) = sess.run(None, {sess.get_inputs()[0].name: x})
    np.testing.assert_array_equal(out, np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, 3)]))
