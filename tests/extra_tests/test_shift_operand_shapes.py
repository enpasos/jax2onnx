# tests/extra_tests/test_shift_operand_shapes.py

"""Shifts preserve the source shape, dtype and bit pattern."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
import pytest

from jax2onnx import to_onnx

_VALUES = np.array([-16, -1, 16, 31, -(2**31), 2**31 - 1], dtype=np.int32)
_AMOUNTS = np.array([1, 2, 31, 0, 31, 3], dtype=np.int32)


def _run(model: onnx.ModelProto, *feeds: np.ndarray) -> list[np.ndarray]:
    # The full check runs shape inference, which compares the inferred shape
    # of every intermediate value with the declared one.
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    names = [value.name for value in session.get_inputs()]
    return list(session.run(None, dict(zip(names, feeds, strict=True))))


@pytest.mark.parametrize(
    ("value", "amount"),
    [
        (_VALUES, _AMOUNTS),
        (_VALUES, np.array(3, dtype=np.int32)),
        (np.array(-33, dtype=np.int32), _AMOUNTS),
        (np.array(-33, dtype=np.int32), np.array(4, dtype=np.int32)),
    ],
    ids=["vector-vector", "vector-scalar", "scalar-vector", "scalar-scalar"],
)
def test_shift_right_arithmetic_broadcasts_a_scalar_operand(
    value: np.ndarray, amount: np.ndarray
) -> None:
    def fn(x: jax.Array, s: jax.Array) -> jax.Array:
        return jax.lax.shift_right_arithmetic(x, s)

    model = to_onnx(fn, [value, amount])
    (actual,) = _run(model, value, amount)

    expected = np.asarray(fn(jnp.asarray(value), jnp.asarray(amount)))
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def test_logical_uint16_shift_uses_a_uint32_kernel() -> None:
    value = np.array(0xFFFF, dtype=np.uint16)
    amount = np.array([0, 1, 6, 15, 16, 31, 32, 65535], dtype=np.uint16)
    model = to_onnx(jax.lax.shift_right_logical, [value, amount])
    (actual,) = _run(model, value, amount)
    expected = np.asarray(jax.lax.shift_right_logical(value, amount))
    assert actual.dtype == np.uint16
    np.testing.assert_array_equal(actual, expected)

    (shift,) = (node for node in model.graph.node if node.op_type == "BitShift")
    (intermediate,) = (v for v in model.graph.value_info if v.name == shift.output[0])
    assert intermediate.type.tensor_type.elem_type == onnx.TensorProto.UINT32


@pytest.mark.parametrize(
    "dtype",
    [
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    ],
)
@pytest.mark.parametrize(
    "shift",
    [
        lambda x, s: jax.lax.shift_left(x, s),
        lambda x, s: jax.lax.shift_right_logical(x, s),
        lambda x, s: jax.lax.shift_right_arithmetic(x, s),
        lambda x, s: jnp.left_shift(x, s),
        lambda x, s: jnp.right_shift(x, s),
    ],
    ids=["shl", "srl", "sra", "jnp-left", "jnp-right"],
)
def test_shifts_match_jax_for_every_integer_type_and_amount(
    shift: Callable[[jax.Array, jax.Array], jax.Array], dtype: type[np.integer]
) -> None:
    info = np.iinfo(dtype)
    top_bit_set = info.min if info.min else info.max // 2 + 1
    values = np.array(
        [info.min, info.max, top_bit_set, info.max // 3, 0, 1, 5], dtype=dtype
    )[:, None]
    # Zero, in range, at least the bit width, and the extremes of the type.
    # Negative amounts exist for signed types only.
    amounts = [0, 1, info.bits // 2, info.bits - 1, info.bits, info.bits + 1, info.max]
    if info.min:
        amounts += [-1, -info.bits, info.min]
    value, amount = (
        grid.copy()
        for grid in np.broadcast_arrays(values, np.array(amounts, dtype=dtype))
    )

    with jax.enable_x64(True):
        model = to_onnx(shift, [value, amount])
        expected = np.asarray(shift(jnp.asarray(value), jnp.asarray(amount)))
    (actual,) = _run(model, value, amount)

    assert actual.dtype == expected.dtype == dtype
    np.testing.assert_array_equal(actual, expected)

    # ONNX Runtime 1.31 has no 16-bit BitShift, and no version up to 1.32 has a
    # 16-bit Min or Max.
    types = {v.name: v.type.tensor_type.elem_type for v in model.graph.value_info}
    types |= {v.name: v.type.tensor_type.elem_type for v in model.graph.input}
    for node in model.graph.node:
        if node.op_type in {"BitShift", "Min", "Max"}:
            assert types[node.input[0]] not in {
                onnx.TensorProto.INT16,
                onnx.TensorProto.UINT16,
            }


@pytest.mark.parametrize("batch", [1, 2, 7])
def test_arithmetic_right_shift_in_a_scan_with_a_symbolic_batch(batch: int) -> None:
    def fn(x: jax.Array) -> jax.Array:
        def step(carry: jax.Array, amount: jax.Array) -> tuple[jax.Array, jax.Array]:
            shifted = jax.lax.shift_right_arithmetic(
                carry, jnp.broadcast_to(amount, carry.shape)
            )
            return shifted, shifted

        return jax.lax.scan(step, x, jnp.array([1, 2, -1], dtype=x.dtype))[1]

    model = to_onnx(fn, [jax.ShapeDtypeStruct(("B", 3), np.int16)])
    x = np.arange(-9, 3 * batch - 9, dtype=np.int16).reshape(batch, 3) * 1000
    (actual,) = _run(model, x)
    np.testing.assert_array_equal(actual, np.asarray(fn(jnp.asarray(x))))


@pytest.mark.parametrize(
    ("name", "fn"),
    [
        ("signbit", lambda x: jnp.signbit(x)),
        ("right_shift", lambda x: jax.lax.bitcast_convert_type(x, jnp.int32) >> 31),
    ],
    ids=["signbit", "right-shift"],
)
def test_sign_bit_of_a_float_exports_from_the_bitcast_opset(
    name: str, fn: Callable[[jax.Array], jax.Array]
) -> None:
    # Both shift a vector by a scalar amount. BitCast needs opset 26.
    x = np.array(
        [-1.5, 2.25, np.inf, -np.inf, -0.0, 0.0, np.nan, -np.nan], dtype=np.float32
    )

    model = to_onnx(fn, [x], opset=26)
    (actual,) = _run(model, x)

    expected = np.asarray(fn(jnp.asarray(x)))
    assert actual.dtype == expected.dtype, name
    np.testing.assert_array_equal(actual, expected)
