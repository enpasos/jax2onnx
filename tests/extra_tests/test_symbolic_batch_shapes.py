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
from tests.extra_tests.helpers.runtime import assert_matches_jax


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


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: jnp.sort(x, axis=0),
        lambda x: jnp.sort(x, axis=0, descending=True),
        lambda x: jnp.argsort(x, axis=0),
        lambda x: jax.lax.sort_key_val(x, 2 * x, dimension=0)[1],
        lambda x: jnp.searchsorted(jnp.sort(x[:, 0]), x[:, 1]),
        lambda x: jnp.digitize(x[:, 1], jnp.sort(x[:, 0])),
        lambda x: jnp.digitize(x[:, 1], -jnp.sort(-x[:, 0])),
    ],
    ids=[
        "sort",
        "sort-descending",
        "argsort",
        "sort-pairs",
        "searchsorted",
        "digitize",
        "digitize-decreasing",
    ],
)
def test_order_along_a_symbolic_axis(fn: Callable[[jax.Array], jax.Array]) -> None:
    # Values that repeat show whether the order of equal entries is kept.
    values = np.random.default_rng(0).integers(0, 4, (3, 5))
    _check_batches(fn, values.astype(np.float32))


def _attention_with_unknown_heads(x: jax.Array) -> jax.Array:
    y = jnp.stack([x, x + 1.0], axis=-1)[None]
    return jax.nn.dot_product_attention(y, y, y)


@pytest.mark.parametrize("shape", [(2, 4), (5, 3)])
@pytest.mark.parametrize(
    "fn",
    [
        lambda x: jnp.split(x, [1], axis=1),
        lambda x: jnp.split(jnp.concatenate([x, x], axis=1), 2, axis=1),
        lambda x: jnp.pad(x, ((0, x.shape[0]), (1, x.shape[1]))),
        lambda x: jax.lax.top_k(x, x.shape[1]),
        lambda x: jnp.abs(jnp.fft.fft(x, 6)),
        lambda x: jnp.outer(x, x[:1]),
        _attention_with_unknown_heads,
    ],
    ids=["split", "halves", "pad", "top_k", "fft", "outer", "attention"],
)
def test_every_axis_can_have_an_unknown_size(
    fn: Callable[[jax.Array], object], shape: tuple[int, int]
) -> None:
    x = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    assert_matches_jax(fn, x, specs=[jax.ShapeDtypeStruct(("B", "N"), jnp.float32)])


@pytest.mark.parametrize("size", [1, 4, 5])
@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x[: -(-x.shape[0] // 2)],
        lambda x: jnp.zeros(3 + (x.shape[0] - 5) // 2) + x[0],
        lambda x: x + (-x.shape[0]) // 3,
        lambda x: x + (-x.shape[0]) % 3,
        lambda x: jnp.pad(x, (0, -x.shape[0] % 4)),
        lambda x: jnp.resize(x, (2, 3)),
    ],
    ids=["ceil", "floor", "number", "remainder", "to-a-multiple", "resize"],
)
def test_divided_sizes_round_as_in_python(
    fn: Callable[[jax.Array], jax.Array], size: int
) -> None:
    x = np.random.default_rng(0).normal(size=size).astype(np.float32)
    assert_matches_jax(fn, x, specs=[jax.ShapeDtypeStruct(("B",), jnp.float32)])


@pytest.mark.parametrize("fn", [jnp.cumprod, jnp.cumsum], ids=["prod", "sum"])
def test_cumulative_over_all_axes(fn: Callable[[jax.Array], jax.Array]) -> None:
    name = fn.__name__
    model = to_onnx(lambda x: getattr(jnp, name)(x), [("B", 4)])
    session = ort.InferenceSession(model.SerializeToString())
    for size in (1, 3):
        x = np.linspace(0.5, 1.5, 4 * size, dtype=np.float32).reshape(size, 4)
        (actual,) = session.run(None, {session.get_inputs()[0].name: x})
        np.testing.assert_allclose(actual, fn(jnp.asarray(x)), rtol=1e-6, strict=True)


@pytest.mark.parametrize("batch", [1, 2, 7])
def test_median_along_a_symbolic_axis(batch: int) -> None:
    def fn(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jnp.median(x, axis=0), jnp.quantile(x, 0.3, axis=0)

    session = ort.InferenceSession(to_onnx(fn, [("B", 4)]).SerializeToString())
    x = np.random.default_rng(1).normal(size=(batch, 4)).astype(np.float32)
    actual = session.run(None, {session.get_inputs()[0].name: x})
    for got, want in zip(actual, fn(jnp.asarray(x)), strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-6, strict=True)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: jnp.pad(x, ((0, 0), (0, 1)), mode="edge"),
        lambda x: jnp.repeat(x[:, :1], 0, axis=1),
        lambda x: -jnp.broadcast_to(x[:, :1], (x.shape[0], 0)),
    ],
    ids=["pad-edge", "repeat", "broadcast"],
)
def test_empty_axis_beside_a_symbolic_one(
    fn: Callable[[jax.Array], jax.Array],
) -> None:
    _check_batches(fn, np.arange(15, dtype=np.float32).reshape(3, 5))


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
