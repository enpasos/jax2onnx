# tests/extra_tests/framework/test_jax_flax_compatibility.py

"""Guard the lockfile against losing one of the two JAX versions."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.markers import Marker
from packaging.version import Version

_ROOT = Path(__file__).resolve().parents[3]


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
