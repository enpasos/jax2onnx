# tests/extra_tests/test_arange_integer_dtypes.py

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from jax2onnx.user_interface import to_onnx

ort = pytest.importorskip("onnxruntime")

_X32_INT_DTYPES = ("int8", "int16", "int32", "uint8", "uint16", "uint32")
_X64_INT_DTYPES = _X32_INT_DTYPES + ("int64", "uint64")

# From JAX 0.8.2 jnp.arange computes ``start + step * iota`` and converts each
# bound by its own type. JAX 0.8.1 calls NumPy, which rejects a bound outside
# the dtype and derives the step from the first two elements. The export
# follows the current rule on every JAX version.
_JAX_ARANGE_USES_IOTA = tuple(jax.__version_info__[:3]) >= (0, 8, 2)


def _run(
    fn: Callable[..., jax.Array],
    specs: list[jax.ShapeDtypeStruct],
    feeds: list[np.ndarray],
) -> np.ndarray:
    model = to_onnx(fn, specs)
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    names = [inp.name for inp in session.get_inputs()]
    (got,) = session.run(None, dict(zip(names, feeds)))
    return np.asarray(got)


def _assert_same(got: np.ndarray, expected: Any) -> None:
    expected = np.asarray(expected)
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)


def _int_dtypes(enable_x64: bool) -> tuple[str, ...]:
    return _X64_INT_DTYPES if enable_x64 else _X32_INT_DTYPES


@pytest.mark.parametrize("enable_x64", [False, True])
@pytest.mark.parametrize(
    "args",
    [(4,), (3.5,), (1, 10, 3), (0.5, 3.5), (1.5, 7, 2), (0, 3, 0.5), (0.2, 3, 0.7)],
)
def test_static_arange_integer_dtypes_match_jax(
    args: tuple[float, ...], enable_x64: bool
) -> None:
    with jax.enable_x64(enable_x64):
        for name in _int_dtypes(enable_x64):
            dtype = jnp.dtype(name)
            got = _run(lambda dtype=dtype: jnp.arange(*args, dtype=dtype), [], [])
            _assert_same(got, jnp.arange(*args, dtype=dtype))


@pytest.mark.parametrize("enable_x64", [False, True])
def test_dynamic_integer_stop_wraps_like_jax(enable_x64: bool) -> None:
    with jax.enable_x64(enable_x64):
        stop_dtype = jnp.dtype(jnp.int64 if enable_x64 else jnp.int32)
        for name in _int_dtypes(enable_x64):
            dtype = jnp.dtype(name)
            got = _run(
                lambda stop, dtype=dtype: jnp.arange(stop, dtype=dtype),
                [jax.ShapeDtypeStruct((), stop_dtype)],
                [np.asarray(258, stop_dtype)],
            )
            _assert_same(got, jnp.arange(258, dtype=dtype))
            assert got.shape == (258,)
            if name == "uint8":
                np.testing.assert_array_equal(got[-4:], [254, 255, 0, 1])


@pytest.mark.parametrize("dtype", [jnp.int32, jnp.uint8])
def test_dynamic_float_stop_keeps_jax_length(dtype: Any) -> None:
    got = _run(
        lambda stop: jnp.arange(stop, dtype=dtype),
        [jax.ShapeDtypeStruct((), jnp.float32)],
        [np.asarray(3.5, np.float32)],
    )
    _assert_same(got, jnp.arange(3.5, dtype=dtype))


@pytest.mark.parametrize(
    ("args", "dtype", "expected"),
    [
        # An integer bound wraps, also beside a float bound.
        ((-3, 3.5), "uint8", [253, 254, 255, 0, 1, 2, 3]),
        ((-3, 3, 0.5), "uint8", [253] * 12),
        ((300, 305.5), "uint8", [44, 45, 46, 47, 48, 49]),
        ((200, 203.5), "int8", [-56, -55, -54, -53]),
        # A float bound saturates and is truncated toward zero.
        ((-2.5, 3), "uint8", [0, 1, 2, 3, 4, 5]),
        ((300.7, 305), "uint8", [255, 0, 1, 2, 3]),
        ((1.5, 7, 1.5), "int32", [1, 2, 3, 4]),
        # Integer bounds beyond a dtype that ONNX Range supports.
        ((32760, 32770), "int16", [*range(32760, 32768), -32768, -32767]),
        ((0, 70000, 30000), "int16", [0, 30000, -5536]),
    ],
)
def test_static_bounds_are_converted_like_jax(
    args: tuple[float, ...], dtype: str, expected: list[int]
) -> None:
    np_dtype = jnp.dtype(dtype)
    got = _run(lambda: jnp.arange(*args, dtype=np_dtype), [], [])
    _assert_same(got, np.asarray(expected, dtype=np_dtype))
    if _JAX_ARANGE_USES_IOTA:
        _assert_same(got, jnp.arange(*args, dtype=np_dtype))


def test_dynamic_integer_start_wraps_beside_float_stop() -> None:
    got = _run(
        lambda start: jnp.arange(start, 3.5, dtype=jnp.uint8),
        [jax.ShapeDtypeStruct((), jnp.int32)],
        [np.asarray(-3, np.int32)],
    )
    _assert_same(got, np.asarray([253, 254, 255, 0, 1, 2, 3], dtype=np.uint8))


def test_negative_float_start_saturates_for_uint64() -> None:
    expected = np.arange(6, dtype=np.uint64)
    with jax.enable_x64(True):
        static = _run(lambda: jnp.arange(-2.5, 3, dtype=jnp.uint64), [], [])
        dynamic = _run(
            lambda start: jnp.arange(start, 3, dtype=jnp.uint64),
            [jax.ShapeDtypeStruct((), jnp.float64)],
            [np.asarray(-2.5, np.float64)],
        )
        _assert_same(static, expected)
        _assert_same(dynamic, expected)
        if _JAX_ARANGE_USES_IOTA:
            _assert_same(static, jnp.arange(-2.5, 3, dtype=jnp.uint64))


@pytest.mark.parametrize("dtype", [jnp.int32, jnp.uint8])
def test_dynamic_stop_keeps_jax_length_with_static_float_bounds(dtype: Any) -> None:
    # The traced literals 0.2 and 0.7 are float32 and would give five elements.
    got = _run(
        lambda stop: jnp.arange(0.2, stop, 0.7, dtype=dtype),
        [jax.ShapeDtypeStruct((), jnp.float32)],
        [np.asarray(3.0, np.float32)],
    )
    _assert_same(got, jnp.arange(0.2, 3.0, 0.7, dtype=dtype))
    assert got.shape == (4,)


@pytest.mark.parametrize("enable_x64", [False, True])
def test_stop_beyond_int16_wraps_like_jax(enable_x64: bool) -> None:
    with jax.enable_x64(enable_x64):
        stop_dtype = jnp.dtype(jnp.int64 if enable_x64 else jnp.int32)
        static = _run(lambda: jnp.arange(40000, dtype=jnp.int16), [], [])
        dynamic = _run(
            lambda stop: jnp.arange(stop, dtype=jnp.int16),
            [jax.ShapeDtypeStruct((), stop_dtype)],
            [np.asarray(70000, stop_dtype)],
        )
        _assert_same(static, jnp.arange(40000, dtype=jnp.int16))
        _assert_same(dynamic, jnp.arange(70000, dtype=jnp.int16))
        assert static.shape == (40000,)
        assert dynamic.shape == (70000,)


def test_dynamic_int64_stop_beyond_int32_wraps_like_jax() -> None:
    expected = [2147483646, 2147483647, -2147483648, -2147483647, -2147483646]
    with jax.enable_x64(True):
        got = _run(
            lambda stop: jnp.arange(2**31 - 2, stop, dtype=jnp.int32),
            [jax.ShapeDtypeStruct((), jnp.int64)],
            [np.asarray(2**31 + 3, np.int64)],
        )
        _assert_same(got, np.asarray(expected, dtype=np.int32))
        if _JAX_ARANGE_USES_IOTA:
            _assert_same(got, jnp.arange(2**31 - 2, 2**31 + 3, dtype=jnp.int32))
