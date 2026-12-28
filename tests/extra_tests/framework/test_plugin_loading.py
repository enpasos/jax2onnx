# tests/extra_tests/framework/test_plugin_loading.py

"""Loading the plugins stays cheap and needs only JAX."""

from __future__ import annotations

import importlib
import logging
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import textwrap
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import pytest

from jax2onnx.plugins import _optional_libraries, plugin_system

_ROOT = Path(__file__).resolve().parents[3]


def _run_in_new_process(program: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)],
        cwd=_ROOT,
        env={**os.environ, "JAX_PLATFORMS": "cpu", "JAX_ENABLE_X64": "0"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return result.stdout


def test_plugins_compute_nothing_while_they_load() -> None:
    """A model or a JAX array in test metadata would slow down every first export.

    Build models with ``construct_and_call`` and write inputs with NumPy.
    """
    output = _run_in_new_process(
        """
        import traceback
        import jax.monitoring

        def report(event, seconds, **_):
            if event.endswith("backend_compile_duration"):
                lines = [
                    f"{frame.filename}:{frame.lineno}"
                    for frame in traceback.extract_stack()
                    if "/plugins/" in frame.filename.replace("\\\\", "/")
                    and not frame.filename.endswith("plugin_system.py")
                ]
                print("compiled by", lines[-1:])

        jax.monitoring.register_event_duration_secs_listener(report)

        from jax2onnx.plugins.plugin_system import import_all_plugins

        import_all_plugins()

        import jax

        jax.jit(lambda x: x + 1)(1.0)
        """
    )
    # The last line shows that the listener works.
    assert output.splitlines() == ["compiled by []"]


def test_an_export_loads_no_examples() -> None:
    output = _run_in_new_process(
        """
        import sys
        from jax2onnx import to_onnx

        to_onnx(lambda x: x + 1, [(2,)])
        print([name for name in sys.modules if name.startswith("jax2onnx.plugins.examples")])
        """
    )
    assert output.strip() == "[]"


@pytest.mark.parametrize(
    "missing", [["flax"], ["equinox"], ["dm_pix"], ["flax", "equinox", "dm_pix"]]
)
def test_export_without_optional_libraries(missing: list[str]) -> None:
    output = _run_in_new_process(
        f"""
        import logging
        import sys

        for name in {missing!r}:
            sys.modules[name] = None  # makes every import of it fail

        import jax
        import jax.numpy as jnp
        import numpy as np
        import onnxruntime as ort

        from jax2onnx import onnx_function, to_onnx

        logging.basicConfig(level=logging.WARNING, stream=sys.stdout)

        @onnx_function
        def block(x):
            return jax.nn.gelu(x @ jnp.ones((4, 4)))

        def model(x):
            total, rows = jax.lax.scan(lambda c, y: (c + y, jnp.tanh(c)), x[0], block(x))
            return jax.nn.softmax(total), jnp.take(rows, jnp.array([1, 0]), axis=0)

        x = np.linspace(-1, 1, 12, dtype=np.float32).reshape(3, 4)
        exported = to_onnx(model, [x])
        session = ort.InferenceSession(exported.SerializeToString())
        for got, want in zip(session.run(None, {{exported.graph.input[0].name: x}}), model(x)):
            np.testing.assert_allclose(got, want, rtol=1e-5)
        print("done", [name for name in {missing!r} if sys.modules[name] is not None])
        """
    )
    assert output.splitlines() == ["done []"]


def test_the_documented_installation_without_them_is_complete() -> None:
    """Each requirement is either installed or left out by the documented commands."""
    page = (_ROOT / "docs/about/dependencies.md").read_text(encoding="utf-8")
    (command,) = re.findall(r"^pip install (\S+ ml_dtypes .*)$", page, re.M)
    (excluded,) = re.findall(r"^(exclude-dependencies = \[.*?\])", page, re.M | re.S)
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    required = {
        canonicalize_name(requirement.name): requirement.specifier
        for requirement in map(Requirement, project["project"]["dependencies"])
    }
    installed = {
        canonicalize_name(requirement.name): requirement.specifier
        for requirement in map(Requirement, shlex.split(command))
    }
    left_out = set(tomllib.loads(excluded)["exclude-dependencies"])
    assert sorted([*installed, *left_out]) == sorted(required)
    # pip does not know the limits of jax2onnx here.
    for name, specifier in required.items():
        if name in installed:
            limits = {limit for limit in specifier if limit.operator in {"<", "<="}}
            assert limits == set(installed[name])


def test_a_broken_library_is_reported_with_the_repair(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def import_module(name: str) -> object:
        raise ImportError(f"cannot load {name}")

    monkeypatch.setattr(importlib, "import_module", import_module)
    # The undecorated function, because the result is kept for the process.
    is_usable = _optional_libraries.is_usable.__wrapped__

    with caplog.at_level(logging.WARNING):
        assert not is_usable("flax")
        assert is_usable("jax")

    (record,) = caplog.records
    assert "cannot load flax.nnx" in record.getMessage()
    assert 'pip install --upgrade jax2onnx "jax<0.12.2"' in record.getMessage()


def test_every_library_folder_is_known() -> None:
    folders = {
        path.name
        for path in plugin_system._PLUGINS_DIR.iterdir()
        if path.is_dir() and path.name != "__pycache__"
    }
    # lignax plugins load without the library.
    assert folders - {"examples", "jax", "lignax"} == set(
        _optional_libraries.OPTIONAL_LIBRARIES
    )
