# tests/extra_tests/framework/test_patching.py

"""An export replaces functions of JAX, Flax and Equinox, and restores them."""

from __future__ import annotations

from typing import Any

import equinox as eqx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx import onnx_function, to_onnx
from jax2onnx.plugins import _patching
from jax2onnx.plugins.plugin_system import (
    PLUGIN_REGISTRY,
    PrimitiveLeafPlugin,
    import_all_plugins,
)


class _Double(nnx.Module):
    def __call__(self, x: jax.Array) -> jax.Array:
        return x * 2


@onnx_function
class _InheritsItsCall(_Double):
    pass


class _EquinoxDouble(eqx.Module):
    def __call__(self, x: jax.Array) -> jax.Array:
        return x * 2


@onnx_function
class _InheritsItsEquinoxCall(_EquinoxDouble):
    pass


def _replaced_attributes() -> dict[tuple[str, str], Any]:
    """Every attribute that an export replaces, as its owner stores it."""
    stored = {}
    for plugin in PLUGIN_REGISTRY.values():
        if not isinstance(plugin, PrimitiveLeafPlugin):
            continue
        for spec in plugin.binding_specs():
            target = _patching._resolve(spec.target)
            value = _patching.stored_attribute(target, spec.attr)
            stored[str(target), spec.attr] = value
    return stored


def test_an_export_restores_every_attribute() -> None:
    import_all_plugins()
    before = _replaced_attributes()
    assert len(before) > 200
    to_onnx(lambda x: jnp.tanh(x), [(3,)])
    after = _replaced_attributes()
    assert [key for key, value in before.items() if after[key] is not value] == []


def test_a_class_still_inherits_its_call_after_an_export() -> None:
    x = np.ones(3, np.float32)
    for base, derived in (
        (_Double, _InheritsItsCall),
        (_EquinoxDouble, _InheritsItsEquinoxCall),
    ):
        stored = vars(derived)["__call__"]
        to_onnx(derived(), [(3,)])
        assert vars(derived)["__call__"] is stored
        original = base.__call__
        try:
            base.__call__ = lambda self, x: x * 3  # type: ignore[method-assign]
            np.testing.assert_array_equal(derived()(x), x * 3)
        finally:
            base.__call__ = original  # type: ignore[method-assign]
