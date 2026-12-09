# tests/extra_tests/converter/test_symbolic_size_expression_opset.py

from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx


@pytest.mark.parametrize("opset", [11, 14, 15, 23])
def test_size_computed_from_a_symbolic_dimension_is_valid(opset: int) -> None:
    """``Shape(start, end)`` exists from opset 15 on, so older opsets need Gather."""
    model = to_onnx(lambda x: x * (2 * x.shape[0] + 1), [("B", 4)], opset=opset)

    onnx.checker.check_model(model, full_check=True)
    shape_nodes = [node for node in model.graph.node if node.op_type == "Shape"]
    assert shape_nodes
    if opset < 15:
        assert all(not node.attribute for node in shape_nodes)

    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    for batch in (1, 3):
        x = np.arange(batch * 4, dtype=np.float32).reshape(batch, 4)
        (actual,) = session.run(None, {session.get_inputs()[0].name: x})
        np.testing.assert_array_equal(actual, x * (2 * batch + 1))
