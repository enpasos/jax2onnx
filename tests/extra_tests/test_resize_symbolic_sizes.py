# tests/extra_tests/test_resize_symbolic_sizes.py

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.image as jimage
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import onnx_function, to_onnx

_HAS_AREA = hasattr(jimage.ResizeMethod, "AREA")
_HAS_CUBIC_PYTORCH = hasattr(jimage.ResizeMethod, "CUBIC_PYTORCH")
_needs_area = pytest.mark.skipif(not _HAS_AREA, reason="this JAX has no area resize")
_needs_cubic_pytorch = pytest.mark.skipif(
    not _HAS_CUBIC_PYTORCH, reason="this JAX has no cubic-pytorch resize"
)


def _assert_matches_jax(
    fn: Callable[[Any], jax.Array],
    spec: Sequence[object],
    runtime_shapes: Sequence[tuple[int, ...]],
    *,
    opset: int = 23,
) -> onnx.ModelProto:
    """Export ``fn`` once for ``spec`` and compare it with JAX at each shape."""
    model = to_onnx(fn, [spec], opset=opset)
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(0)
    for shape in runtime_shapes:
        image = rng.random(shape).astype(np.float32)
        expected = np.asarray(fn(image))
        (actual,) = session.run(None, {session.get_inputs()[0].name: image})
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    return model


# Sizes that shrink, grow, stay, and mix both directions against (8, 8).
_IMAGE_SHAPES = [(4, 4, 3), (20, 5, 3), (8, 8, 3), (3, 30, 3), (16, 12, 3)]


@pytest.mark.parametrize(
    ("method", "antialias"),
    [
        ("linear", False),
        ("linear", True),
        ("cubic", False),
        ("cubic", True),
        pytest.param("cubic-pytorch", False, marks=_needs_cubic_pytorch),
        pytest.param("cubic-pytorch", True, marks=_needs_cubic_pytorch),
        ("nearest", False),
    ],
)
def test_image_of_unknown_size_is_resized_as_in_jax(
    method: str, antialias: bool
) -> None:
    model = _assert_matches_jax(
        lambda x: jimage.resize(x, (8, 8, 3), method=method, antialias=antialias),
        ("H", "W", 3),
        _IMAGE_SHAPES,
    )
    op_types = [node.op_type for node in model.graph.node]
    if method == "nearest":
        # (16, 12) -> (8, 8) is a size pair where Resize rounds differently.
        assert "Resize" not in op_types
    else:
        assert op_types.count("Resize") == 1


@pytest.mark.parametrize(
    "method",
    [
        "linear",
        "nearest",
        "lanczos3",
        pytest.param("area", marks=_needs_area),
    ],
)
def test_batch_of_unknown_size_is_kept(method: str) -> None:
    _assert_matches_jax(
        lambda x: jimage.resize(x, (x.shape[0], 5, 7, 3), method=method),
        ("B", 8, 8, 3),
        [(1, 8, 8, 3), (4, 8, 8, 3)],
    )


def test_empty_batch_runs() -> None:
    model = to_onnx(
        lambda x: jimage.resize(x, (x.shape[0], 8, 8, 3), method="linear"),
        [("B", 4, 4, 3)],
    )
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    empty: np.ndarray = np.zeros((0, 4, 4, 3), dtype=np.float32)
    (actual,) = session.run(None, {session.get_inputs()[0].name: empty})
    assert actual.shape == (0, 8, 8, 3)


@pytest.mark.parametrize("method", ["linear", "cubic", "nearest", "lanczos3"])
def test_empty_result_with_a_batch_of_unknown_size(method: str) -> None:
    # JAX returns an empty array; a Resize node would fail on the zero size.
    model = _assert_matches_jax(
        lambda x: jimage.resize(x, (x.shape[0], 0, 6, 3), method=method),
        ("B", 4, 4, 3),
        [(1, 4, 4, 3), (5, 4, 4, 3)],
    )
    assert "Resize" not in {node.op_type for node in model.graph.node}


@pytest.mark.parametrize("method", ["linear", "cubic", "nearest"])
@pytest.mark.parametrize("opset", [13, 23])
def test_target_size_can_depend_on_the_input_size(method: str, opset: int) -> None:
    # Opset 13 has no Shape(start, end), which symbolic sizes used to emit.
    _assert_matches_jax(
        lambda x: jimage.resize(
            x, (x.shape[0], 2 * x.shape[1], 2 * x.shape[2], 4), method=method
        ),
        ("B", "H", "W", 4),
        [(1, 4, 4, 4), (2, 3, 7, 4)],
        opset=opset,
    )


def test_folded_axes_of_unknown_size() -> None:
    _assert_matches_jax(
        lambda x: jimage.resize(
            x, (x.shape[0], x.shape[1], 8, 8, 3), method="linear", antialias=False
        ),
        ("B", "T", 4, 4, 3),
        [(1, 2, 4, 4, 3), (3, 1, 4, 4, 3)],
    )


@onnx_function
def _upsample_batch(x: jax.Array) -> jax.Array:
    return jimage.resize(x, (x.shape[0], 2 * x.shape[1], 6, 3), method="linear")


def test_inside_an_onnx_function() -> None:
    # A Function body has no initializers, so the shape vectors are Constants.
    model = _assert_matches_jax(
        lambda x: _upsample_batch(x) + 1.0,
        ("B", "H", 4, 3),
        [(1, 4, 4, 3), (3, 7, 4, 3)],
    )
    (function,) = model.functions
    assert "Resize" in {node.op_type for node in function.node}


@pytest.mark.parametrize(
    ("method", "antialias", "opset", "reason"),
    [
        ("lanczos3", False, 23, "the method 'lanczos3'"),
        pytest.param("area", False, 23, "the method 'area'", marks=_needs_area),
        ("linear", True, 17, "antialias below opset 18"),
        ("linear", False, 10, "opsets below 11"),
    ],
)
def test_unknown_size_without_a_resize_node_is_rejected(
    method: str, antialias: bool, opset: int, reason: str
) -> None:
    with pytest.raises(NotImplementedError, match="unknown at export") as error:
        to_onnx(
            lambda x: jimage.resize(x, (8, 8, 3), method=method, antialias=antialias),
            [("H", "W", 3)],
            opset=opset,
        )
    assert reason in str(error.value)


def test_float64_image_of_unknown_size_is_rejected() -> None:
    with jax.enable_x64(True):
        with pytest.raises(NotImplementedError, match="a float64 result"):
            to_onnx(
                lambda x: jimage.resize(x, (8, 8), method="linear", antialias=False),
                [jax.ShapeDtypeStruct(("H", "W"), np.float64)],
            )
