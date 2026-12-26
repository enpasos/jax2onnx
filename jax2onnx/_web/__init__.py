# jax2onnx/_web/__init__.py

"""Run models in ONNX Runtime Web, in Node.js or in a browser.

The scripts in this directory are part of the package. The npm packages
``onnxruntime-web`` and ``playwright`` are those of the user.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Final

import numpy as np

_SCRIPTS: Final[Path] = Path(__file__).resolve().parent
BROWSERS: Final[tuple[str, ...]] = (
    "chromium",
    "firefox",
    "webkit",
    "chrome",
    "msedge",
)
_TYPES: Final[frozenset[str]] = frozenset(
    {
        "bool",
        "float16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    }
)


class WebRuntimeError(RuntimeError):
    """ONNX Runtime Web did not start."""


@dataclass(frozen=True)
class WebModel:
    """A model file and the inputs of its runs."""

    path: str | os.PathLike[str]
    feeds: Sequence[Mapping[str, np.ndarray]]
    # Whether to use the graph optimizations and the memory planning of a default
    # session. Otherwise every node runs as it was exported.
    optimize: bool = False


@dataclass(frozen=True)
class WebAnswers:
    """The outputs of each run of each model, or the error of the model."""

    versions: Mapping[str, str]
    models: Sequence[list[dict[str, np.ndarray]] | str]


def _tensor(name: str, value: np.ndarray) -> dict[str, Any]:
    array = np.ascontiguousarray(value)
    if array.dtype.name not in _TYPES:
        raise TypeError(f"ONNX Runtime Web has no tensors of the type {array.dtype}")
    return {
        "name": name,
        "type": array.dtype.name,
        "dims": list(value.shape),
        "data": base64.b64encode(array.tobytes()).decode("ascii"),
    }


def _array(tensor: Mapping[str, Any]) -> np.ndarray:
    data = base64.b64decode(tensor["data"])
    flat: np.ndarray = np.frombuffer(data, dtype=tensor["type"])
    return flat.reshape(tensor["dims"])


def _advice(runtime: str, message: str) -> str:
    """What to install, if ``message`` says that something is missing."""
    packages = "onnxruntime-web" if runtime == "node" else "onnxruntime-web playwright"
    if "Cannot find package" in message:
        return f"\nInstall the npm packages: npm install {packages}"
    if "playwright install" in message:
        return f"\nInstall the browser: npx playwright install --with-deps {runtime}"
    return ""


def run_on_web(
    models: Sequence[WebModel],
    runtime: str = "node",
    *,
    npm_directory: str | os.PathLike[str] | None = None,
    node_command: str = "node",
) -> WebAnswers:
    """Run ``models`` with the WebAssembly backend of ONNX Runtime Web.

    Args:
        models: The models with the inputs of their runs.
        runtime: ``"node"`` or one of ``BROWSERS``.
        npm_directory: Where the npm packages are installed; the working directory
            if omitted. Node.js also searches the directories above it.
        node_command: The executable of Node.js 20 or later.

    Raises:
        WebRuntimeError: If Node.js, an npm package or the browser is missing.
    """
    if runtime != "node" and runtime not in BROWSERS:
        choices = ", ".join(("cpu", "node", *BROWSERS))
        raise ValueError(f"Unknown runtime {runtime!r}; choose one of {choices}")
    request = {
        "models": [
            {
                "path": str(Path(model.path).resolve()),
                "feeds": [
                    [_tensor(name, value) for name, value in feed.items()]
                    for feed in model.feeds
                ],
                "optimize": model.optimize,
            }
            for model in models
        ]
    }
    script = _SCRIPTS / ("node.mjs" if runtime == "node" else "browser.mjs")
    with tempfile.TemporaryDirectory() as directory:
        request_path = Path(directory, "request.json")
        answer_path = Path(directory, "answer.json")
        request_path.write_text(json.dumps(request), encoding="utf-8")
        command = [
            node_command,
            "--input-type=module",
            "-",
            (_SCRIPTS / "session.mjs").as_uri(),
            str(request_path),
            str(answer_path),
            runtime,
        ]
        try:
            process = subprocess.run(
                command,
                input=script.read_text(encoding="utf-8"),
                capture_output=True,
                encoding="utf-8",
                cwd=npm_directory,
                check=False,
            )
        except FileNotFoundError as error:
            raise WebRuntimeError(f"Node.js was not found: {error}") from error
        if process.returncode != 0 or not answer_path.exists():
            message = process.stderr.strip() or f"exit code {process.returncode}"
            # Playwright explains in a box of its own how to install a browser.
            summary = message.partition("\n╔")[0]
            raise WebRuntimeError(
                f"ONNX Runtime Web did not start in {runtime}: {summary}"
                f"{_advice(runtime, message)}"
            )
        answer = json.loads(answer_path.read_text(encoding="utf-8"))
    return WebAnswers(
        versions=answer["versions"],
        models=[
            (
                entry["error"]
                if "error" in entry
                else [
                    {tensor["name"]: _array(tensor) for tensor in run}
                    for run in entry["runs"]
                ]
            )
            for entry in answer["answers"]
        ],
    )
