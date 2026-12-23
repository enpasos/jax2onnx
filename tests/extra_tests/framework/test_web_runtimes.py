# tests/extra_tests/framework/test_web_runtimes.py

"""ONNX Runtime Web in Node.js and in browsers.

A runtime that is not installed is skipped, except for the one that
``JAX2ONNX_ONNXRUNTIME_WEB_RUNNER`` names while
``JAX2ONNX_VALIDATE_ONNXRUNTIME_WEB`` is set.
"""

from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import allclose, allclose_onnxruntime_web, to_onnx
from jax2onnx._comparison import _web_runtime
from jax2onnx._web import WebModel, WebRuntimeError, run_on_web

_ELEMENT_TYPES = (
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "float32",
    "float64",
)


@pytest.fixture(scope="module", params=["node", "chromium", "firefox", "webkit"])
def runtime(request: pytest.FixtureRequest) -> str:
    name: str = request.param
    required = os.getenv("JAX2ONNX_VALIDATE_ONNXRUNTIME_WEB") and name == _web_runtime(
        os.getenv("JAX2ONNX_ONNXRUNTIME_WEB_RUNNER", "node")
    )
    try:
        versions = run_on_web([], name).versions
    except WebRuntimeError as error:
        if required:
            raise
        pytest.skip(str(error).splitlines()[0])
    assert versions["onnxruntime-web"]
    return name


def _model(path: Path) -> str:
    return to_onnx(
        lambda x: (jnp.sin(x) @ jnp.ones((4, 2)), x > 0),
        [("B", 4)],
        output_names=["product", "positive"],
        return_mode="file",
        output_path=str(path / "model.onnx"),
        export_mode="web",
    )


def test_arrays_of_every_type_arrive_unchanged(runtime: str, tmp_path: Path) -> None:
    values = np.asarray([0, 1, 100, 1, 0, 1], dtype=np.uint8).reshape(2, 3)
    arrays = [values.astype(name) for name in _ELEMENT_TYPES]
    arrays += [
        np.asarray([0.0, -0.0, np.nan, np.inf, -np.inf, 1e-7], dtype=name)
        for name in ("float16", "float32", "float64")
    ]
    arrays += [
        np.asarray(2**63 + 1, dtype=np.uint64),
        np.asarray([-(2**63), 2**63 - 1], dtype=np.int64),
        np.zeros((0, 3), dtype=np.float32),
    ]
    with jax.enable_x64(True):
        path = to_onnx(
            lambda *arguments: arguments,
            arrays,
            return_mode="file",
            output_path=str(tmp_path / "identity.onnx"),
        )
    feeds = {f"in_{index}": array for index, array in enumerate(arrays)}
    [answer] = run_on_web([WebModel(path, [feeds])], runtime).models
    assert not isinstance(answer, str), answer
    [outputs] = answer
    assert len(outputs) == len(arrays)
    for expected, output in zip(arrays, outputs.values()):
        assert output.dtype == expected.dtype
        assert output.shape == expected.shape
        assert output.tobytes() == expected.tobytes()


def test_one_request_runs_models_with_several_sizes(
    runtime: str, tmp_path: Path
) -> None:
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"no model")
    path = _model(tmp_path)
    arrays = [np.full((size, 4), 0.5, dtype=np.float32) for size in (1, 3)]
    feeds = [{"in_0": array} for array in arrays]
    answers = run_on_web(
        [
            WebModel(path, feeds),
            WebModel(broken, [{}]),
            WebModel(path, feeds, optimize=True),
        ],
        runtime,
    ).models
    first, error, last = answers
    assert isinstance(error, str) and "protobuf" in error
    for answer in (first, last):
        assert not isinstance(answer, str), answer
        for array, outputs in zip(arrays, answer, strict=True):
            product = np.sin(array) @ np.ones((4, 2), dtype=np.float32)
            np.testing.assert_allclose(outputs["product"], product, rtol=1e-6)
            assert outputs["positive"].dtype == np.bool_ and outputs["positive"].all()


def test_allclose_compares_a_browser_with_jax(runtime: str, tmp_path: Path) -> None:
    path = _model(tmp_path)
    inputs = [np.linspace(-1, 1, 12, dtype=np.float32).reshape(3, 4)]

    def function(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jnp.sin(x) @ jnp.ones((4, 2)), x > 0

    passed, message = allclose(function, path, inputs, runtime=runtime)
    assert passed, message
    passed, message = allclose(function, path, inputs, runtime=runtime, optimize=True)
    assert passed, message
    passed, message = allclose(
        lambda x: (jnp.cos(x) @ jnp.ones((4, 2)), x > 0), path, inputs, runtime=runtime
    )
    assert not passed and "Output 0 (product) mismatch" in message

    passed, message = allclose_onnxruntime_web(path, inputs, runner=runtime)
    assert passed, message


def test_missing_tools_are_explained(tmp_path: Path) -> None:
    path = _model(tmp_path)
    inputs = [np.zeros((1, 4), dtype=np.float32)]
    passed, message = allclose_onnxruntime_web(
        path, inputs, runner="node", node_command="no-such-command"
    )
    assert not passed and "Node.js was not found" in message
    passed, message = allclose_onnxruntime_web(path, inputs, runner="lynx")
    assert not passed and "chromium, firefox, webkit" in message


def test_missing_npm_packages_are_explained(runtime: str, tmp_path: Path) -> None:
    passed, message = allclose_onnxruntime_web(
        _model(tmp_path),
        [np.zeros((1, 4), dtype=np.float32)],
        runner=runtime,
        npm_directory=tmp_path,
    )
    assert not passed and "npm install onnxruntime-web" in message
