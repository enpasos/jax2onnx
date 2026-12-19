# tests/extra_tests/test_dot_general_dimension_numbers.py

"""``lax.dot_general`` agrees with JAX for every pairing of contraction and batch axes."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx

_SIZES = (2, 3, 5, 7, 11, 13)


def _dimension_numbers(lhs_rank, rhs_rank):
    """Every ``dimension_numbers`` of two operands with the given ranks."""
    for batch in range(min(lhs_rank, rhs_rank) + 1):
        for contract in range(min(lhs_rank, rhs_rank) - batch + 1):
            paired = batch + contract
            for lhs_axes in itertools.permutations(range(lhs_rank), paired):
                lhs_batch, lhs_contract = lhs_axes[:batch], lhs_axes[batch:]
                # Axes pair by position, so one order per group on the left suffices.
                if lhs_batch != tuple(sorted(lhs_batch)):
                    continue
                if lhs_contract != tuple(sorted(lhs_contract)):
                    continue
                for rhs_axes in itertools.permutations(range(rhs_rank), paired):
                    rhs_batch, rhs_contract = rhs_axes[:batch], rhs_axes[batch:]
                    yield (lhs_contract, rhs_contract), (lhs_batch, rhs_batch)


def _shapes(lhs_rank, rhs_rank, dimension_numbers, distinct):
    """Equal sizes turn an axis mix-up into wrong values, distinct ones into an error."""
    if not distinct:
        return (2,) * lhs_rank, (2,) * rhs_rank
    sizes = iter(_SIZES)
    lhs, rhs = [0] * lhs_rank, [0] * rhs_rank
    for lhs_group, rhs_group in dimension_numbers:
        for lhs_axis, rhs_axis in zip(lhs_group, rhs_group):
            lhs[lhs_axis] = rhs[rhs_axis] = next(sizes)
    lhs = [size or next(sizes) for size in lhs]
    rhs = [size or next(sizes) for size in rhs]
    return tuple(lhs), tuple(rhs)


def _disagreement(dimension_numbers, lhs, rhs):
    def source(a, b):
        return jax.lax.dot_general(a, b, dimension_numbers)

    expected = np.asarray(source(jnp.asarray(lhs), jnp.asarray(rhs)))
    model = to_onnx(
        source, [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (lhs, rhs)]
    )
    try:
        onnx.checker.check_model(model, full_check=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        (actual,) = session.run(
            None, dict(zip([x.name for x in session.get_inputs()], (lhs, rhs)))
        )
    except Exception as error:
        return " ".join(str(error).split())[:160]
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return (
            f"{actual.dtype}{actual.shape} instead of {expected.dtype}{expected.shape}"
        )
    if not np.allclose(actual, expected, rtol=1e-5, atol=1e-5):
        return "values differ"
    return None


@pytest.mark.parametrize("dtype", [np.float32, np.int32])
@pytest.mark.parametrize("distinct", [False, True], ids=["equal", "distinct"])
@pytest.mark.parametrize("rhs_rank", [1, 2, 3])
@pytest.mark.parametrize("lhs_rank", [1, 2, 3])
def test_every_dimension_numbers_combination(lhs_rank, rhs_rank, distinct, dtype):
    rng = np.random.default_rng(0)
    failures = []
    for dimension_numbers in _dimension_numbers(lhs_rank, rhs_rank):
        shapes = _shapes(lhs_rank, rhs_rank, dimension_numbers, distinct)
        lhs, rhs = (rng.integers(-4, 5, size=shape).astype(dtype) for shape in shapes)
        reason = _disagreement(dimension_numbers, lhs, rhs)
        if reason is not None:
            failures.append(f"{dimension_numbers} with shapes {shapes}: {reason}")
    assert failures == []


def test_bfloat16_batched_product_with_two_free_left_axes_matches_jax():
    def source(a, b):
        product = jax.lax.dot_general(
            a.astype(jnp.bfloat16),
            b.astype(jnp.bfloat16),
            (((3,), (1,)), ((0,), (0,))),
        )
        return product.astype(jnp.float32)

    # Small integers: every product and sum is exact in bfloat16.
    rng = np.random.default_rng(0)
    lhs = rng.integers(-3, 4, (3, 4, 5, 6)).astype(np.float32)
    rhs = rng.integers(-3, 4, (3, 6, 7)).astype(np.float32)
    model = to_onnx(
        source, [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (lhs, rhs)]
    )

    onnx.checker.check_model(model, full_check=True)
    # ONNX Runtime has no bfloat16 MatMul.
    assert "MatMul" not in [node.op_type for node in model.graph.node]
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(
        None, dict(zip((i.name for i in session.get_inputs()), (lhs, rhs)))
    )
    np.testing.assert_array_equal(
        actual, np.asarray(source(jnp.asarray(lhs), jnp.asarray(rhs)))
    )
