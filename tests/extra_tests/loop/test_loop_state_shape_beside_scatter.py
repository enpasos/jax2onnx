# tests/extra_tests/loop/test_loop_state_shape_beside_scatter.py

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx

# Six update rows: a size no loop state in these tests has.
_UPDATES = np.arange(24, dtype=np.float32).reshape(6, 4)
_ROWS = np.arange(6)


def _scattered(dtype: np.dtype) -> jax.Array:
    return jnp.zeros((8, 4), dtype).at[_ROWS].add(_UPDATES)


def _scan_without_xs(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    def body(carry: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
        carry = carry * 2.0 + _scattered(x.dtype)[:1]
        return carry, jnp.square(carry) + carry[:1]

    return jax.lax.scan(body, x, None, length=3)


def _scan_with_xs(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    def body(carry: jax.Array, step: jax.Array) -> tuple[jax.Array, jax.Array]:
        rows = _scattered(x.dtype) * step
        carry = carry * 0.5 + rows[:1] + jnp.broadcast_to(rows[1], carry.shape)
        return carry, jnp.square(carry)[:, :2]

    return jax.lax.scan(body, x, jnp.arange(3, dtype=x.dtype))


def _fori_loop(x: jax.Array) -> jax.Array:
    def body(_: jax.Array, carry: jax.Array) -> jax.Array:
        first = jnp.broadcast_to(carry[:1], carry.shape)
        return jnp.square(carry) * 0.5 + _scattered(x.dtype)[:1] + first

    return jax.lax.fori_loop(0, 3, body, x)


@pytest.mark.parametrize("leading", [1, 3, "B"], ids=["one", "three", "symbolic"])
@pytest.mark.parametrize(
    "fn",
    [_scan_without_xs, _scan_with_xs, _fori_loop],
    ids=["scan-without-xs", "scan-with-xs", "fori-loop"],
)
def test_scatter_in_loop_body_leaves_state_shape_alone(
    fn: Callable[[jax.Array], object], leading: int | str
) -> None:
    example = np.linspace(-1.0, 3.0, 7 * 4, dtype=np.float32).reshape(7, 4)
    spec = jax.ShapeDtypeStruct((leading, 4), example.dtype)
    model = to_onnx(fn, [spec], opset=21)
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (name,) = (arg.name for arg in session.get_inputs())

    # Smaller than, equal to and larger than the six update rows.
    sizes = (1, 2, 6, 7) if isinstance(leading, str) else (leading,)
    for size in sizes:
        x = example[:size]
        actual = session.run(None, {name: x})
        expected = jax.tree_util.tree_leaves(fn(jnp.asarray(x)))
        for got, want in zip(actual, expected, strict=True):
            assert got.shape == want.shape
            assert got.dtype == want.dtype
            np.testing.assert_allclose(got, np.asarray(want), rtol=1e-5, atol=1e-6)
