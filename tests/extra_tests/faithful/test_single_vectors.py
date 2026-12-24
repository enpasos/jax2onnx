# tests/extra_tests/faithful/test_single_vectors.py

"""Layers accept one vector without a batch axis, and more than one batch axis."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
from flax import linen, nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx


def _linen(module: linen.Module) -> Callable[[jax.Array], Any]:
    variables = module.init(jax.random.key(0), jnp.ones((2, 4)))
    return lambda x: module.apply(variables, x)


_LAYERS: dict[str, Callable[[], Callable[[jax.Array], Any]]] = {
    "nnx.Linear": lambda: nnx.Linear(4, 3, rngs=nnx.Rngs(0)),
    "nnx.Linear without bias": lambda: nnx.Linear(
        4, 3, use_bias=False, rngs=nnx.Rngs(0)
    ),
    "nnx.LinearGeneral": lambda: nnx.LinearGeneral(4, (3, 2), rngs=nnx.Rngs(0)),
    "nnx.LoRALinear": lambda: nnx.LoRALinear(4, 3, lora_rank=2, rngs=nnx.Rngs(0)),
    "nnx.BatchNorm": lambda: nnx.BatchNorm(
        4, use_running_average=True, rngs=nnx.Rngs(0)
    ),
    "nnx.LayerNorm": lambda: nnx.LayerNorm(4, rngs=nnx.Rngs(0)),
    "nnx.RMSNorm": lambda: nnx.RMSNorm(4, rngs=nnx.Rngs(0)),
    "linen.Dense": lambda: _linen(linen.Dense(3)),
    "linen.DenseGeneral": lambda: _linen(linen.DenseGeneral((3, 2))),
    "linen.BatchNorm": lambda: _linen(linen.BatchNorm(use_running_average=True)),
    "linen.LayerNorm": lambda: _linen(linen.LayerNorm()),
    "eqx.nn.Linear": lambda: eqx.nn.Linear(4, 3, key=jax.random.key(0)),
    "eqx.nn.LayerNorm": lambda: eqx.nn.LayerNorm(4),
    "eqx.nn.RMSNorm": lambda: eqx.nn.RMSNorm(4),
}


@pytest.mark.parametrize("shape", [(4,), (2, 4), (3, 1, 2, 4)])
@pytest.mark.parametrize("name", _LAYERS)
def test_layer(name: str, shape: tuple[int, ...]) -> None:
    layer = _LAYERS[name]()
    if name.startswith("eqx") and len(shape) > 1:
        pytest.skip("Equinox layers take one vector")
    x = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    expected = np.asarray(layer(jnp.asarray(x)))
    model = to_onnx(layer, [shape])
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, {"in_0": x})
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
