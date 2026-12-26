# tests/extra_tests/framework/test_function_instance_keys.py

"""A new ``@onnx_function`` instance never receives the function of an old one.

An instance can have the address of an earlier one that no longer exists.
"""

import gc

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import to_onnx
from jax2onnx.plugins.plugin_system import onnx_function


def test_output_type_follows_the_instance_at_a_reused_address():
    @onnx_function
    class Projection(eqx.Module):
        weight: jax.Array

        def __init__(self, width: int):
            self.weight = jnp.ones((width, 4), dtype=jnp.float32)

        def __call__(self, x):
            return x @ self.weight.T

    spec = jax.ShapeDtypeStruct((2, 4), np.float32)

    def convert(width: int) -> tuple[int, tuple[int, ...]]:
        module = Projection(width)
        model = to_onnx(lambda x: module(x), [spec])
        dims = model.graph.output[0].type.tensor_type.shape.dim
        return id(module), tuple(dim.dim_value for dim in dims)

    addresses = set()
    address_reused = False
    for step in range(24):
        width = 3 + step % 7
        address, declared = convert(width)
        assert declared == (2, width)
        address_reused = address_reused or address in addresses
        addresses.add(address)
        # Collecting frees the instance, so that the next one can take its address.
        gc.collect()
    if not address_reused:
        pytest.skip("the interpreter reused no address, so the case did not occur")
