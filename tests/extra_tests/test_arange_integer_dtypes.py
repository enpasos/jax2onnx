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
