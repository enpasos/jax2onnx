# tests/extra_tests/framework/test_type_queries.py

"""The converter asks JAX, not NumPy, for the kind of a type.

``np.issubdtype(bfloat16, np.floating)`` is False, as for the 4-bit integers and
``np.integer``. ``jnp.floor_divide`` did not round down in bfloat16 for this reason.
"""

from __future__ import annotations

import ast
from pathlib import Path

import jax2onnx

_PACKAGE = Path(jax2onnx.__file__).resolve().parent
_KINDS = {
    "floating",
    "inexact",
    "integer",
    "number",
    "signedinteger",
    "unsignedinteger",
}


def _numpy_queries(source: str) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) in ("np.issubdtype", "numpy.issubdtype")
        and isinstance(kind := node.args[1], ast.Attribute)
        and kind.attr in _KINDS
    ]


def test_kinds_of_types_come_from_jax() -> None:
    found = [
        f"{path.relative_to(_PACKAGE)}:{line}"
        for folder in ("converter", "plugins")
        for path in sorted((_PACKAGE / folder).rglob("*.py"))
        for line in _numpy_queries(path.read_text(encoding="utf-8"))
    ]
    assert not found, f"use jnp.issubdtype, which knows bfloat16 and int4: {found}"


def test_the_query_is_recognized() -> None:
    assert _numpy_queries("np.issubdtype(x.dtype, np.floating)") == [1]
    assert not _numpy_queries("jnp.issubdtype(x.dtype, jnp.floating)")
