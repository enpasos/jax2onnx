# jax2onnx/_version.py

"""The version of the package that is running."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
import tomllib
from typing import Final

_SOURCE_TREE_PYPROJECT: Final[Path] = (
    Path(__file__).resolve().parents[1] / "pyproject.toml"
)


def source_tree_version() -> str | None:
    """Return the static project version when imported from a source tree."""
    try:
        with _SOURCE_TREE_PYPROJECT.open("rb") as pyproject_file:
            pyproject = tomllib.load(pyproject_file)
    except (OSError, tomllib.TOMLDecodeError):
        return None

    project = pyproject.get("project")
    if not isinstance(project, dict) or project.get("name") != "jax2onnx":
        return None
    version = project.get("version")
    return version if isinstance(version, str) and version else None


def package_version() -> str | None:
    """Return the version without trusting an unrelated installation."""
    source_version = source_tree_version()
    if source_version is not None:
        return source_version

    try:
        return importlib.metadata.version("jax2onnx")
    except importlib.metadata.PackageNotFoundError:
        return None
