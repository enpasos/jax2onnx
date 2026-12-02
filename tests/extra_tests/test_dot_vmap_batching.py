# tests/extra_tests/test_dot_vmap_batching.py

"""Contractions must keep mapped axes separate from each sample's features."""

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx


def _check(source, inputs, shapes=None):
    expected = np.asarray(source(*[jnp.asarray(x) for x in inputs]))
    specs = [
        jax.ShapeDtypeStruct(shape, x.dtype)
        for shape, x in zip(shapes or [x.shape for x in inputs], inputs)
    ]
    model = to_onnx(source, specs)
    onnx.checker.check_model(model, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(
        None, dict(zip([x.name for x in session.get_inputs()], inputs))
    )
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    return actual


@pytest.mark.parametrize("api", ["dot", "matmul"])
@pytest.mark.parametrize("batch_size", [2, 3])
@pytest.mark.parametrize("symbolic", [False, True])
def test_shared_weights(api, batch_size, symbolic):
    weights = np.array([1, 10], dtype=np.float32)
    rows = np.arange(1, batch_size * 2 + 1, dtype=np.float32).reshape(batch_size, 2)

    def source(a, b):
        return jax.vmap(lambda row: getattr(jnp, api)(a, row))(b)

    result = _check(
        source, [weights, rows], [(2,), ("B" if symbolic else batch_size, 2)]
    )
    np.testing.assert_array_equal(result, np.array([21, 43, 65])[:batch_size])


@pytest.mark.parametrize("api", ["dot", "matmul"])
@pytest.mark.parametrize(
    "sample_shapes", [((4,), (4,)), ((2, 4), (4,)), ((4,), (4, 5)), ((2, 4), (4, 5))]
)
@pytest.mark.parametrize("mapped", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("axis", [0, 1])
def test_operand_ranks_and_mapped_axes(api, sample_shapes, mapped, axis):
    rng = np.random.default_rng(0)
    inputs = []
    axes = tuple(axis if flag else None for flag in mapped)
    for shape, batch_axis in zip(sample_shapes, axes):
        shape = list(shape)
        if batch_axis is not None:
            shape.insert(batch_axis, 3)
        inputs.append(rng.normal(size=shape).astype(np.float32))

    def source(a, b):
        return jax.vmap(lambda x, y: getattr(jnp, api)(x, y), in_axes=axes)(a, b)

    _check(source, inputs)


@pytest.mark.parametrize("api", ["dot", "matmul"])
@pytest.mark.parametrize("symbolic", [False, True])
def test_nested_vmap(api, symbolic):
    rng = np.random.default_rng(1)
    inputs = [rng.normal(size=s).astype(np.float32) for s in [(4,), (2, 3, 4)]]

    def source(a, b):
        return jax.vmap(
            lambda block: jax.vmap(lambda row: getattr(jnp, api)(a, row))(block)
        )(b)

    shapes = [(4,), ("B", "C", 4)] if symbolic else None
    _check(source, inputs, shapes)


def test_matmul_with_sample_batch_dimensions():
    rng = np.random.default_rng(2)
    inputs = [
        rng.normal(size=s).astype(np.float32) for s in [(3, 2, 1, 4), (3, 1, 4, 5)]
    ]

    def source(a, b):
        return jax.vmap(lambda x, y: jnp.matmul(x, y))(a, b)

    _check(source, inputs)


@pytest.mark.parametrize("api", ["dot", "matmul"])
def test_preferred_element_type(api):
    inputs = [np.array([4097, -4096], np.float32), np.ones((3, 2), np.float32)]

    def source(a, b):
        return jax.vmap(
            lambda row: getattr(jnp, api)(
                a,
                row,
                precision=jax.lax.Precision.HIGHEST,
                preferred_element_type=jnp.float64,
            )
        )(b)

    with jax.enable_x64():
        _check(source, inputs)


@pytest.mark.parametrize("rows", [2, 3])
@pytest.mark.parametrize("rhs_axis", [0, 1])
@pytest.mark.parametrize("api", ["dot_general", "tensordot", "matmul_operator"])
def test_dot_general_contracts_first_lhs_axis(rows, rhs_axis, api):
    # The Gemm path must transpose A when contracting its first axis. Square
    # operands otherwise hide the mistake behind a valid but incorrect product.
    lhs = np.arange(1, 2 * rows + 1, dtype=np.float32).reshape(2, rows)
    rhs = np.array([[1, 10], [100, 1000]], dtype=np.float32)

    def source(a, b):
        if api == "tensordot":
            return jnp.tensordot(a, b, axes=((0,), (rhs_axis,)))
        if api == "matmul_operator":
            return jax.vmap(lambda row: row @ (b if rhs_axis == 0 else b.T), in_axes=1)(
                a
            )
        return jax.lax.dot_general(a, b, (((0,), (rhs_axis,)), ((), ())))

    _check(source, [lhs, rhs])
