# tests/extra_tests/converter/test_one_element_constant_shapes.py

"""One-element constants must keep their rank in elementwise output shapes."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx
from jax2onnx.converter.ir_optimizations import propagate_elementwise_shapes_ir


def _check_export(fn: Callable[[jax.Array], jax.Array], x: np.ndarray) -> None:
    model = to_onnx(fn, [jax.ShapeDtypeStruct(x.shape, x.dtype)])
    onnx.checker.check_model(model, full_check=True)

    expected = np.asarray(fn(jnp.asarray(x)))
    declared = tuple(
        dim.dim_value for dim in model.graph.output[0].type.tensor_type.shape.dim
    )
    assert declared == expected.shape

    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, {session.get_inputs()[0].name: x})
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


@pytest.mark.parametrize("constant_shape", [(), (1,), (1, 1)])
@pytest.mark.parametrize(
    "op",
    [
        lambda a, b: a + b,
        lambda a, b: a - b,
        lambda a, b: a * b,
        lambda a, b: a / b,
        lambda a, b: jnp.maximum(a, b),
        lambda a, b: jnp.minimum(a, b),
    ],
    ids=["add", "sub", "mul", "div", "max", "min"],
)
@pytest.mark.parametrize("constant_first", [False, True])
def test_scalar_with_one_element_constant(
    op: Callable[..., jax.Array],
    constant_shape: tuple[int, ...],
    constant_first: bool,
) -> None:
    constant = np.full(constant_shape, 3.0, dtype=np.float32)

    def fn(x: jax.Array) -> jax.Array:
        return op(constant, x) if constant_first else op(x, constant)

    _check_export(fn, np.asarray(2.0, dtype=np.float32))


def test_intermediate_value_keeps_the_rank_of_the_constant() -> None:
    one = np.ones((1,), dtype=np.float32)
    _check_export(
        lambda v: jnp.concatenate([jnp.sum(v) + one, v]),
        np.arange(3, dtype=np.float32),
    )


def _refreshed_shape(
    op_type: str, input_shape: ir.Shape | None, constant_shape: tuple[int, ...]
) -> ir.Shape | None:
    float32 = ir.TensorType(ir.DataType.FLOAT)
    x = ir.Value(name="x", type=float32, shape=input_shape)
    constant = ir.Value(
        name="c",
        type=float32,
        shape=ir.Shape(constant_shape),
        const_value=ir.tensor(np.ones(constant_shape, dtype=np.float32)),
    )
    node = ir.Node("", op_type, [x, constant])
    graph = ir.Graph([x], node.outputs, nodes=[node], initializers=[constant])
    propagate_elementwise_shapes_ir(graph)
    return node.outputs[0].shape


def test_unknown_input_shape_is_not_replaced_by_the_constant_shape() -> None:
    assert _refreshed_shape("Add", None, (1,)) is None


def test_clip_bounds_do_not_change_the_output_rank() -> None:
    assert _refreshed_shape("Clip", ir.Shape(()), (1,)) == ir.Shape(())


def test_symbolic_dimension_is_kept() -> None:
    assert _refreshed_shape("Add", ir.Shape(("B",)), (1, 1)) == ir.Shape((1, "B"))
