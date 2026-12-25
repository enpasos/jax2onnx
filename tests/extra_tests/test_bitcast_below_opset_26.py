# tests/extra_tests/test_bitcast_below_opset_26.py

"""Check integer-to-float ``bitcast_convert_type`` below opset 26 bit for bit."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import onnx
import pytest

from jax2onnx.user_interface import to_onnx

ort = pytest.importorskip("onnxruntime")


def _run(fn: Any, x: np.ndarray, opset: int) -> np.ndarray:
    model = to_onnx(fn, [jax.ShapeDtypeStruct(x.shape, x.dtype)], opset=opset)
    onnx.checker.check_model(model, full_check=True)
    assert "BitCast" not in {node.op_type for node in model.graph.node}
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (got,) = session.run(None, {session.get_inputs()[0].name: x})
    result: np.ndarray = np.asarray(got)
    return result


def _assert_same_bits(got: np.ndarray, expected: np.ndarray, uint: Any) -> None:
    """Every non-NaN result is bit-exact; NaN stays NaN without its payload."""
    nan = np.isnan(expected.astype(np.float64))
    np.testing.assert_array_equal(
        got.view(uint)[~nan], expected.view(uint)[~nan], strict=True
    )
    assert np.isnan(got[nan].astype(np.float64)).all()


_ALL_16: np.ndarray = np.arange(2**16, dtype=np.uint32).astype(np.uint16)


@pytest.mark.parametrize("opset", [18, 25])
@pytest.mark.parametrize("src", [np.uint16, np.int16])
def test_every_float16_bit_pattern(src: Any, opset: int) -> None:
    x = _ALL_16.view(src)
    got = _run(lambda v: jax.lax.bitcast_convert_type(v, jnp.float16), x, opset)
    assert got.dtype == np.float16
    _assert_same_bits(got, x.view(np.float16), np.uint16)


def test_every_bfloat16_bit_pattern() -> None:
    # CPU ONNX Runtime returns no bfloat16 arrays; widening to float32 is exact.
    def fn(v: jax.Array) -> jax.Array:
        return jax.lax.bitcast_convert_type(v, jnp.bfloat16).astype(jnp.float32)

    got = _run(fn, _ALL_16, 21)
    _assert_same_bits(
        got, _ALL_16.view(ml_dtypes.bfloat16).astype(np.float32), np.uint32
    )


def _float32_patterns(src: Any) -> np.ndarray:
    rng = np.random.default_rng(0)
    edges = np.array(
        [
            0x00000000,
            0x80000000,
            0x00000001,
            0x007FFFFF,
            0x00800000,
            0x3F800000,
            0x3FFFFFFF,
            0x7F7FFFFF,
            0x7F800000,
            0xFF800000,
            0x7FC00000,
            0xFFFFFFFF,
        ],
        dtype=np.uint32,
    )
    # Every exponent with random sign and mantissa, plus uniform bit patterns.
    exponents = np.repeat(np.arange(256, dtype=np.uint32), 64) << np.uint32(23)
    fields = rng.integers(0, 2**32, exponents.size, dtype=np.uint32)
    by_exponent = exponents | (fields & np.uint32(0x807FFFFF))
    uniform = rng.integers(0, 2**32, 1 << 16, dtype=np.uint32)
    patterns: np.ndarray = np.concatenate([edges, by_exponent, uniform])
    return patterns.view(src)


@pytest.mark.parametrize("opset", [18, 25])
@pytest.mark.parametrize("src", [np.uint32, np.int32])
def test_float32_bit_patterns(src: Any, opset: int) -> None:
    x = _float32_patterns(src)
    got = _run(lambda v: jax.lax.bitcast_convert_type(v, jnp.float32), x, opset)
    assert got.dtype == np.float32
    _assert_same_bits(got, x.view(np.float32), np.uint32)


def test_float64_bit_patterns() -> None:
    rng = np.random.default_rng(1)
    exponents = np.repeat(np.arange(2048, dtype=np.uint64), 16) << np.uint64(52)
    fields = rng.integers(0, 2**64, exponents.size, dtype=np.uint64)
    x = np.concatenate(
        [
            exponents | (fields & np.uint64(0x800FFFFFFFFFFFFF)),
            np.array([0, 1 << 63, 1, 0x7FF0000000000000], dtype=np.uint64),
        ]
    )
    with jax.enable_x64(True):
        got = _run(lambda v: jax.lax.bitcast_convert_type(v, jnp.float64), x, 21)
    assert got.dtype == np.float64
    _assert_same_bits(got, x.view(np.float64), np.uint64)


@pytest.mark.parametrize("opset", [18, 25])
@pytest.mark.parametrize("target", [jnp.int32, jnp.uint32])
def test_float32_to_integer(target: Any, opset: int) -> None:
    # Every exponent and both signs, with the lowest and highest mantissa bits.
    exponents = np.arange(256, dtype=np.uint32) << np.uint32(23)
    mantissas = np.array([0, 1, 0x400000, 0x7FFFFF], dtype=np.uint32)
    bits = (exponents[:, None] | mantissas).reshape(-1)
    x = np.concatenate([bits, bits | np.uint32(1 << 31)]).view(np.float32)
    x = x[~np.isnan(x)]
    got = _run(lambda v: jax.lax.bitcast_convert_type(v, target), x, opset)
    np.testing.assert_array_equal(got, x.view(got.dtype), strict=True)


def test_width_change_below_opset_26_still_names_the_limit() -> None:
    with pytest.raises(NotImplementedError, match="opset 26"):
        to_onnx(
            lambda v: jax.lax.bitcast_convert_type(v, jnp.float16),
            [jax.ShapeDtypeStruct((3,), jnp.uint32)],
            opset=25,
        )


@pytest.mark.parametrize("opset", [13, 17])
def test_integer_to_float_below_opset_18_names_the_limit(opset: int) -> None:
    # The fields are extracted with BitwiseAnd, which entered ONNX in opset 18.
    with pytest.raises(NotImplementedError, match="opset 18"):
        to_onnx(
            lambda v: jax.lax.bitcast_convert_type(v, jnp.float32),
            [jax.ShapeDtypeStruct((3,), jnp.uint32)],
            opset=opset,
        )
