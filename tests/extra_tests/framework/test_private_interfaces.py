# tests/extra_tests/framework/test_private_interfaces.py

"""The package uses private interfaces of other libraries only in ``_compat``."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

import jax2onnx

_PACKAGE = Path(jax2onnx.__file__).parent
_LIBRARIES = frozenset({"jax", "jaxlib", "flax", "equinox", "onnx_ir", "onnx"})


def _imported_modules(tree: ast.Module) -> Iterator[tuple[int, str]]:
    """The full names of all modules and names that a file imports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from ((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                yield node.lineno, f"{node.module}.{alias.name}"


def _private_attributes(tree: ast.Module) -> Iterator[tuple[int, str]]:
    """Names such as ``ir._core``, read from the module of a library."""
    modules = {
        alias.asname or alias.name.partition(".")[0]: alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            module = modules.get(node.value.id)
            if module is not None and node.attr.startswith("_"):
                yield node.lineno, f"{module}.{node.attr}"


def _is_private(name: str) -> bool:
    library, *parts = name.split(".")
    return library in _LIBRARIES and any(
        part.startswith("_") and not part.startswith("__") for part in parts
    )


def _uses(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = [*_imported_modules(tree), *_private_attributes(tree)]
    return [f"{path}:{line}: {name}" for line, name in found if _is_private(name)]


@pytest.mark.parametrize("folder", ["", "converter", "plugins", "utils", "validation"])
def test_no_private_interface_outside_of_compat(folder: str) -> None:
    directory = _PACKAGE / folder
    files = directory.rglob("*.py") if folder else directory.glob("*.py")
    # The examples replace parts of models that are written for an accelerator.
    files = [path for path in files if "examples" not in path.parts]
    uses = [use for path in files for use in _uses(path)]
    assert not uses, "Move these to jax2onnx/_compat:\n" + "\n".join(uses)


def test_the_check_finds_private_interfaces(tmp_path: Path) -> None:
    path = tmp_path / "example.py"
    path.write_text(
        "import onnx_ir as ir\nfrom jax._src import core\nimport jax\n"
        "ir._core\njax.__version__\nir.Value\n"
    )
    assert [use.rpartition(" ")[2] for use in _uses(path)] == [
        "jax._src.core",
        "onnx_ir._core",
    ]
