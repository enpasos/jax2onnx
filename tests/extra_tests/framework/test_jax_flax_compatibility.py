# tests/extra_tests/framework/test_jax_flax_compatibility.py

"""Guard users and the lockfile against JAX versions that Flax cannot import."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import pytest
from packaging.markers import Marker
from packaging.version import Version

from jax2onnx.plugins import plugin_system

_ROOT = Path(__file__).resolve().parents[3]


def test_unimportable_flax_names_the_cause_and_the_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A None entry makes Python raise an ImportError for that module.
    monkeypatch.setitem(sys.modules, "flax.nnx", None)
    monkeypatch.setattr(plugin_system, "_already_imported_plugins", False)

    with pytest.raises(ImportError, match="cannot import Flax NNX") as error:
        plugin_system.import_all_plugins()

    assert 'pip install --upgrade jax2onnx "jax<0.12.2"' in str(error.value)


@pytest.mark.parametrize(
    ("python", "minor"),
    [("3.11", (0, 10)), ("3.12", (0, 10)), ("3.13", (0, 12)), ("3.14", (0, 12))],
)
def test_lockfile_keeps_both_jax_stacks(python: str, minor: tuple[int, int]) -> None:
    # ``poetry lock`` can resolve every Python version to the older JAX without
    # an error. CI would then no longer test the newer one.
    lock = tomllib.loads((_ROOT / "poetry.lock").read_text(encoding="utf-8"))
    environment = {"python_version": python, "python_full_version": f"{python}.0"}
    locked = [
        Version(package["version"])
        for package in lock["package"]
        if package["name"] == "jax"
        and Marker(package.get("markers", "python_version > '3'")).evaluate(environment)
    ]

    assert [(v.major, v.minor) for v in locked] == [minor], (
        f"poetry.lock resolves JAX {[str(v) for v in locked]} on Python {python}; "
        "restore the previous jax, jaxlib and scipy entries and lock again"
    )
