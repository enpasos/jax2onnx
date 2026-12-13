# tests/extra_tests/test_symbolic_batch_shapes.py

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx


def _check_batches(fn: Callable[..., jax.Array], *inputs: np.ndarray) -> None:
    specs = [jax.ShapeDtypeStruct(("B", *x.shape[1:]), x.dtype) for x in inputs]
    model = to_onnx(fn, specs, opset=18)
    onnx.checker.check_model(model, full_check=True)
    assert model.graph.output[0].type.tensor_type.shape.dim[0].dim_param == "B"
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    names = [arg.name for arg in session.get_inputs()]
    for size in (1, 2, 3):
        batch = [x[:size] for x in inputs]
        (actual,) = session.run(None, dict(zip(names, batch, strict=True)))
        expected = np.asarray(fn(*map(jnp.asarray, batch)))
        np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize(
    ("fn", "dtype"),
    [
        (lambda x: jax.lax.pad(x, jnp.float32(0), ((0, 0, 0), (1, 2, 0))), np.float32),
        (lambda x: jax.vmap(lambda r: jnp.pad(r, (0, 2)))(x), np.float32),
        (lambda x: jax.lax.rem(x, jnp.int32(3)), np.int32),
        (lambda x: jax.lax.rem(x, jnp.float32(3)), np.float32),
        (lambda x: jax.lax.rem(jnp.int32(17), 2 * x + 1), np.int32),
        (lambda x: jax.vmap(lambda r: r // 3)(x), np.int32),
        (lambda x: jax.lax.clamp(jnp.float32(-1), x, jnp.float32(1)), np.float32),
    ],
    ids=[
        "pad",
        "vmap-pad",
        "rem-int",
        "rem-float",
        "rem-scalar-lhs",
        "vmap-floor-div",
        "clamp",
    ],
)
def test_symbolic_batch_primitive(
    fn: Callable[[jax.Array], jax.Array], dtype: type
) -> None:
    _check_batches(fn, np.arange(-15, 15, dtype=dtype).reshape(3, 10))


@pytest.mark.parametrize("use_scan", [True, False], ids=["map", "nested-vmap"])
def test_scatter_keeps_batch_independent_of_frame_count(use_scan: bool) -> None:
    def one_example(frames: jax.Array, indices: jax.Array) -> jax.Array:
        def pool(pair: tuple[jax.Array, jax.Array]) -> jax.Array:
            frame, idx = pair
            return jnp.zeros((5, 4), dtype=frame.dtype).at[idx].add(frame)

        if use_scan:
            return jax.lax.map(pool, (frames, indices))
        return jax.vmap(pool)((frames, indices))

    frames = np.arange(3 * 2 * 6 * 4, dtype=np.float32).reshape(3, 2, 6, 4)
    indices = np.arange(3 * 2 * 6, dtype=np.int32).reshape(3, 2, 6) % 5
    _check_batches(jax.vmap(one_example), frames, indices)


def test_scan_without_xs_keeps_captured_batch_independent_of_length() -> None:
    def one_example(frame: jax.Array, idx: jax.Array) -> jax.Array:
        def body(carry: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
            pooled = jnp.zeros((5, 4), dtype=frame.dtype).at[idx].add(carry)
            return carry + 1, pooled

        return jax.lax.scan(body, frame, None, length=2)[1]

    frames = np.arange(3 * 6 * 4, dtype=np.float32).reshape(3, 6, 4)
    indices = np.arange(3 * 6, dtype=np.int32).reshape(3, 6) % 5
    _check_batches(jax.vmap(one_example), frames, indices)
