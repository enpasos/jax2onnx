# tests/extra_tests/framework/test_public_types.py

"""A type checker understands programs that use the public interface."""

from __future__ import annotations

from importlib.resources import files
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

import jax2onnx

_PROGRAM = """\
from pathlib import Path
from typing import Literal, assert_type

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnx_ir as ir

from jax2onnx import (
    StateInput,
    UnfaithfulExportError,
    allclose,
    onnx_function,
    to_onnx,
)


@onnx_function
def scaled(x: jax.Array, factor: float = 2.0) -> jax.Array:
    return jnp.sin(x) * factor


@onnx_function(unique=True, type="Block")
class Block(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(3, 3, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return scaled(self.linear(x))


# The decorator keeps the types.
assert_type(scaled(jnp.ones(3), factor=1.0), jax.Array)
scaled("text")  # expect-error: arg-type
model = Block(nnx.Rngs(0))
assert_type(model, Block)

# The arguments decide the return type.
shapes = [("B", 3)]
assert_type(to_onnx(model, shapes), onnx.ModelProto)
assert_type(to_onnx(model, inputs=shapes, return_mode="proto"), onnx.ModelProto)
assert_type(to_onnx(model, shapes, return_mode="ir"), ir.Model)
path = to_onnx(model, shapes, return_mode="file", output_path=Path("m.onnx"))
assert_type(path, str)
to_onnx(model, shapes, return_mode="file")  # expect-error: call-overload
to_onnx(model, shapes, return_mode="text")  # expect-error: call-overload
to_onnx(model)  # expect-error: call-overload


def in_memory(mode: Literal["proto", "ir"]) -> onnx.ModelProto | ir.Model:
    return to_onnx(model, shapes, return_mode=mode)


def in_any_mode(
    mode: Literal["proto", "ir", "file"], path: Path | None
) -> onnx.ModelProto | ir.Model | str:
    return to_onnx(model, shapes, return_mode=mode, output_path=path)


# Every kind of input is accepted.
to_onnx(scaled, [np.ones((2, 3), np.float32), 3.0])
to_onnx(scaled, [jnp.ones((2, 3))])
to_onnx(lambda state, x: x * state["a"], [{"a": (3,)}, ("B", 3)])
to_onnx(model, shapes, state=[StateInput(model.linear.kernel[...], "kernel")])

try:
    to_onnx(model, shapes, input_params={"deterministic": True})
except UnfaithfulExportError as error:
    assert_type(error.operation, str)

matches, message = allclose(model, Path(path), [np.ones((2, 3), np.float32)])
assert_type(matches, bool)
assert_type(message, str)
"""


def test_the_package_declares_its_types() -> None:
    assert files("jax2onnx").joinpath("py.typed").is_file()
    assert set(jax2onnx.__all__) == {
        name
        for name, value in vars(jax2onnx).items()
        if not name.startswith("_") and callable(value)
    }


def test_a_type_checker_understands_the_public_interface(tmp_path: Path) -> None:
    pytest.importorskip("mypy")
    program = tmp_path / "program.py"
    program.write_text(_PROGRAM, encoding="utf-8")
    source = str(Path(jax2onnx.__file__).parents[1])
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--strict",
            "--config-file=",
            "--follow-imports=silent",
            f"--cache-dir={os.devnull}",
            "--no-pretty",
            "--show-error-codes",
            str(program),
        ],
        cwd=tmp_path,
        env={**os.environ, "MYPYPATH": source},
        capture_output=True,
        text=True,
        check=False,
    )
    found = set(re.findall(r"program\.py:(\d+): error: .*\[([\w-]+)\]", result.stdout))
    expected = {
        (str(number), match.group(1))
        for number, line in enumerate(_PROGRAM.splitlines(), start=1)
        if (match := re.search(r"# expect-error: ([\w-]+)", line))
    }
    assert found == expected, result.stdout + result.stderr
