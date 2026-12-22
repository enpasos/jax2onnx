# tests/extra_tests/test_cumlogsumexp.py

"""``lax.cumlogsumexp`` matches JAX where ``Log(CumSum(Exp(x)))`` does not."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx


def _run(fn: Any, x: np.ndarray, spec: Any = None) -> np.ndarray:
    model = to_onnx(fn, [spec or jax.ShapeDtypeStruct(x.shape, x.dtype)])
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    result: np.ndarray = session.run(None, {session.get_inputs()[0].name: x})[0]
    return result


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "entries",
    [
        [100.0, 0.0, 101.0, 100.0],
        [-200.0, -201.0, -200.0, -500.0],
        [-1e30, 1e30, 0.0, 1e30],
        [0.0, -20.0, -25.0, -30.0],
        [-np.inf, -np.inf, 3.0, -np.inf],
        [1.0, np.inf, np.inf, -np.inf],
        [1.0, np.nan, 2.0, np.inf],
    ],
)
def test_extreme_entries_match_jax(entries: list[float], reverse: bool) -> None:
    x = np.asarray(entries, np.float32)

    def fn(x: Any) -> Any:
        return jax.lax.cumlogsumexp(x, reverse=reverse)

    np.testing.assert_allclose(_run(fn, x), fn(x), rtol=1e-6, atol=0)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_long_axis_stays_accurate(dtype: Any) -> None:
    x = np.zeros((2, 4096), dtype)
    with jax.enable_x64(dtype == np.float64):
        result = _run(lambda x: jax.lax.cumlogsumexp(x, axis=1), x)

    assert result.dtype == dtype
    expected = np.log(np.arange(1, 4097, dtype=np.float64))
    eps = float(np.finfo(dtype).eps)
    np.testing.assert_allclose(result[1], expected, rtol=4 * eps, atol=4 * eps)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("shape", [(1, 5), (4, 5), (0, 5)])
def test_symbolic_batch_matches_jax(axis: int, shape: tuple[int, int]) -> None:
    x = 90 * np.random.default_rng(0).standard_normal(shape).astype(np.float32)

    def fn(x: Any) -> Any:
        return jax.lax.cumlogsumexp(x, axis=axis)

    result = _run(fn, x, ("B", 5))

    np.testing.assert_allclose(result, fn(jnp.asarray(x)), rtol=1e-6, atol=1e-6)


def test_vmap_matches_jax() -> None:
    x = 90 * np.random.default_rng(1).standard_normal((3, 4, 2)).astype(np.float32)
    fn = jax.vmap(lambda x: jax.lax.cumlogsumexp(x, axis=0), in_axes=2)
    np.testing.assert_allclose(_run(fn, x), fn(x), rtol=1e-6, atol=1e-6)
