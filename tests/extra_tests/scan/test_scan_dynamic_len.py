# tests/extra_tests/scan/test_scan_dynamic_len.py

from __future__ import annotations

import numpy as np
import pytest

from jax2onnx.plugins.jax.lax.scan import _two_scans_diff_len_f32
from jax2onnx.user_interface import to_onnx


def test_independent_scans_do_not_share_a_trip_dimension():
    ort = pytest.importorskip("onnxruntime")

    model = to_onnx(
        _two_scans_diff_len_f32,
        [],
        model_name="two_scans_diff",
        opset=21,
    )
    short, long = (out.type.tensor_type.shape.dim[0] for out in model.graph.output)
    assert not short.dim_param or short.dim_param != long.dim_param

    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    for actual, expected in zip(
        session.run(None, {}), _two_scans_diff_len_f32(), strict=True
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
