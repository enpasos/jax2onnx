# tests/extra_tests/framework/test_reproducible_files.py

"""The same program gives the same file in every process.

Python orders a set of strings differently in each process. An export that
iterates over such a set would name or order its nodes differently each time.
"""

from __future__ import annotations

import os
import subprocess
import sys

_EXPORTS: str = """
import hashlib

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from jax2onnx import onnx_function, to_onnx


@onnx_function
class Block(nnx.Module):
    def __init__(self, rngs):
        self.attention = nnx.MultiHeadAttention(
            num_heads=2, in_features=8, decode=False, rngs=rngs
        )
        self.norm = nnx.LayerNorm(8, rngs=rngs)

    def __call__(self, x):
        return x + nnx.gelu(self.norm(x + self.attention(x)))


class Network(nnx.Module):
    def __init__(self, rngs):
        self.conv = nnx.Conv(3, 8, (3, 3), rngs=rngs)
        self.first = Block(rngs)
        self.second = Block(rngs)
        self.head = nnx.Linear(8, 5, rngs=rngs)

    def __call__(self, x):
        x = nnx.relu(self.conv(x))
        x = self.second(self.first(x.reshape(x.shape[0], -1, x.shape[-1])))
        return {"logits": self.head(x.mean(1)), "features": x, "rest": (x.max(), -x)}


def control_flow(flag, x):
    x = jax.lax.cond(flag, lambda v: v * 2, lambda v: jnp.flip(v), x)
    return jax.lax.scan(lambda c, v: (c * 0.9 + v, jnp.stack([c, v])), x[0], x)


def random(key, x):
    first, second = jax.random.split(key)
    return x + jax.random.normal(first, x.shape), jax.random.permutation(second, x)


network = Network(nnx.Rngs(0))
for function, inputs in [
    (network, [("B", 8, 8, 3)]),
    (jax.grad(lambda x: network(x)["logits"].sum()), [(1, 8, 8, 3)]),
    (control_flow, [jax.ShapeDtypeStruct((), np.bool_), ("T", 3)]),
    (random, [jax.ShapeDtypeStruct((2,), np.uint32), (5,)]),
]:
    model = to_onnx(function, inputs, prng_mode="threefry")
    print(hashlib.sha256(model.SerializeToString()).hexdigest())
"""


def _hashes(seed: int) -> list[str]:
    environment = {**os.environ, "PYTHONHASHSEED": str(seed)}
    exports = subprocess.run(
        [sys.executable, "-c", _EXPORTS],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    return exports.stdout.split()


def test_the_file_does_not_depend_on_the_process() -> None:
    first = _hashes(1)
    assert len(first) == 4
    assert _hashes(2) == first
