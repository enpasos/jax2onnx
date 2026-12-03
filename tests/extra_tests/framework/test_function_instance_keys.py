# tests/extra_tests/framework/test_function_instance_keys.py

"""An ``@onnx_function`` instance keeps a key of its own for its whole life.

JAX caches abstract evaluation by primitive, input types and parameters. The
key of the instance is such a parameter, so a key that a later instance could
receive would hand that instance the output type of the earlier one.
"""

import gc

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import to_onnx
from jax2onnx.plugins.plugin_system import INSTANCE_MAP2, _instance_key, onnx_function


class _Probe:
    pass


def test_instance_key_is_stable_and_never_given_to_another_object():
    keys = set()
    addresses = set()
    address_reused = False
    for _ in range(1000):
        probe = _Probe()
        key = _instance_key(probe)
        assert _instance_key(probe) == key
        assert INSTANCE_MAP2[key] is probe
        assert key not in keys
        keys.add(key)
        address_reused = address_reused or id(probe) in addresses
        addresses.add(id(probe))
        del probe
    if not address_reused:
        pytest.skip("the interpreter reused no address, so the case did not occur")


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
