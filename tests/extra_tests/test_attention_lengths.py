# tests/extra_tests/test_attention_lengths.py

"""Attention accepts the sequence lengths of only the queries or only the keys."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx


@pytest.mark.parametrize(
    "lengths",
    [
        {"query_seq_lengths": np.array([5, 3, 1], np.int32)},
        {"key_value_seq_lengths": np.array([1, 3, 4], np.int32)},
        {
            "query_seq_lengths": np.array([5, 3, 1], np.int32),
            "key_value_seq_lengths": np.array([1, 3, 4], np.int32),
        },
    ],
    ids=["queries", "keys", "both"],
)
def test_sequence_lengths(lengths: dict[str, Any]) -> None:
    rng = np.random.default_rng(0)
    query = rng.normal(size=(3, 5, 2, 4)).astype(np.float32)
    memory = rng.normal(size=(3, 4, 2, 4)).astype(np.float32)

    def attention(query: jax.Array, memory: jax.Array) -> jax.Array:
        return jax.nn.dot_product_attention(query, memory, memory, **lengths)

    model = to_onnx(attention, [query.shape, memory.shape])
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, {"in_0": query, "in_1": memory})
    np.testing.assert_allclose(actual, attention(query, memory), atol=1e-5)
