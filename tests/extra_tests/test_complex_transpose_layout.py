# tests/extra_tests/test_complex_transpose_layout.py

"""Axis permutations keep the real/imaginary channel of complex values last."""

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx


def _session(model):
    onnx.checker.check_model(model, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )


def _complex(rng, *shape):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)


def _check(operation, operands):
    """Export ``operation`` on complex operands built from real model inputs."""

    def source(*parts):
        values = [
            jax.lax.complex(parts[2 * i], parts[2 * i + 1])
            for i in range(len(parts) // 2)
        ]
        result = operation(*values)
        return jnp.real(result), jnp.imag(result)

    inputs = [part for x in operands for part in (x.real.copy(), x.imag.copy())]
    expected = [np.asarray(x) for x in source(*[jnp.asarray(x) for x in inputs])]
    session = _session(
        to_onnx(source, [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in inputs])
    )
    actual = session.run(
        None, dict(zip([value.name for value in session.get_inputs()], inputs))
    )
    assert len(actual) == 2
    for got, want in zip(actual, expected):
        assert got.shape == want.shape
        assert got.dtype == want.dtype
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


_PERMUTATIONS = {
    "jnp.transpose": lambda x: jnp.transpose(x, (1, 0, 2)),
    "jnp.transpose default": lambda x: jnp.transpose(x),
    "lax.transpose": lambda x: jax.lax.transpose(x, (2, 0, 1)),
    "attribute T": lambda x: x.T,
    "jnp.swapaxes": lambda x: jnp.swapaxes(x, 0, 2),
    "jnp.moveaxis": lambda x: jnp.moveaxis(x, 0, -1),
}


@pytest.mark.parametrize("name", sorted(_PERMUTATIONS))
def test_axis_permutation_of_complex_value(name):
    _check(_PERMUTATIONS[name], [_complex(np.random.default_rng(0), 2, 3, 5)])


@pytest.mark.parametrize("name", sorted(_PERMUTATIONS))
def test_axis_permutation_of_complex_model_input(name):
    # A complex model input arrives as real/imaginary pairs in a trailing axis.
    value = _complex(np.random.default_rng(1), 2, 3, 5)
    operation = _PERMUTATIONS[name]
    expected = np.asarray(operation(jnp.asarray(value)))
    session = _session(
        to_onnx(operation, [jax.ShapeDtypeStruct(value.shape, value.dtype)])
    )
    (actual,) = session.run(
        None,
        {session.get_inputs()[0].name: np.stack([value.real, value.imag], axis=-1)},
    )
    np.testing.assert_allclose(
        actual, np.stack([expected.real, expected.imag], axis=-1), rtol=1e-6
    )


@pytest.mark.parametrize("api", ["dot", "matmul"])
@pytest.mark.parametrize(
    "sample_shapes", [((4,), (4,)), ((2, 4), (4,)), ((4,), (4, 5)), ((2, 4), (4, 5))]
)
@pytest.mark.parametrize("in_axes", [(0, None), (None, 0), (0, 0), (1, 0)])
def test_complex_product_under_vmap(api, sample_shapes, in_axes):
    # The batching rules of jnp.dot and jnp.matmul transpose complex results.
    rng = np.random.default_rng(2)
    operands = []
    for shape, axis in zip(sample_shapes, in_axes):
        shape = list(shape)
        if axis is not None:
            shape.insert(axis, 3)
        operands.append(_complex(rng, *shape))

    def operation(a, b):
        return jax.vmap(lambda x, y: getattr(jnp, api)(x, y), in_axes=in_axes)(a, b)

    _check(operation, operands)
