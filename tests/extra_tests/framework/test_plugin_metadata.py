# tests/extra_tests/framework/test_plugin_metadata.py

"""The generated coverage pages link the operators that the metadata names."""

from __future__ import annotations

import re

import onnx.defs

from jax2onnx.plugins.plugin_system import PLUGIN_REGISTRY, import_all_plugins


def test_plugins_name_only_operators_that_onnx_defines() -> None:
    import_all_plugins()
    defined = {schema.name for schema in onnx.defs.get_all_schemas_with_history()}
    unknown: dict[str, set[str]] = {}
    for name, plugin in PLUGIN_REGISTRY.items():
        for entry in (getattr(plugin, "metadata", None) or {}).get("onnx") or []:
            # Such as "MatMul/Gemm" and "ScatterND(reduction='add')".
            operators = re.sub(r"\(.*?\)", "", entry["component"]).split("/")
            if missing := set(operators) - defined:
                unknown[name] = missing

    assert not unknown
