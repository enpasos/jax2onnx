# tests/extra_tests/converter/test_value_metadata.py

"""Declared types and shapes of the values inside a model."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import onnx
import onnx_ir as ir
import pytest

from jax2onnx import to_onnx
from jax2onnx.converter.value_metadata import complete_value_metadata

FLOAT, BOOL, INT64 = ir.DataType.FLOAT, ir.DataType.BOOL, ir.DataType.INT64


def _value(shape: Any, dtype: ir.DataType | None = FLOAT) -> ir.Value:
    return ir.Value(
        name="value",
        shape=None if shape is None else ir.Shape(shape),
        type=None if dtype is None else ir.TensorType(dtype),
    )


def _completed(
    op_type: str,
    *inputs: ir.Value,
    result: ir.Value | None = None,
    domain: str = "",
    **attributes: Any,
) -> tuple[ir.DataType | None, list[Any] | None]:
    result = _value(None, None) if result is None else result
    node = ir.node(op_type, inputs, attributes, domain=domain, outputs=[result])
    complete_value_metadata(ir.Graph(inputs, [result], nodes=[node]))
    return result.dtype, None if result.shape is None else list(result.shape)


@pytest.mark.parametrize(
    ("op_type", "others", "attributes", "expected"),
    [
        ("Less", [([4, 1], FLOAT)], {}, (BOOL, ["batch", 4, 3])),
        ("Mul", [([], FLOAT)], {}, (FLOAT, ["batch", 1, 3])),
        ("Sqrt", [], {}, (FLOAT, ["batch", 1, 3])),
        ("Cast", [], {"to": INT64}, (INT64, ["batch", 1, 3])),
        ("CastLike", [([], INT64)], {}, (INT64, ["batch", 1, 3])),
        ("Gather", [([5, 6], INT64)], {"axis": -2}, (FLOAT, ["batch", 5, 6, 3])),
        ("Transpose", [], {}, (FLOAT, [3, 1, "batch"])),
        ("Transpose", [], {"perm": [1, 0, 2]}, (FLOAT, [1, "batch", 3])),
        # Either of two symbolic sizes can be 1.
        ("Add", [(["other", 1, 3], FLOAT)], {}, (FLOAT, [None, 1, 3])),
    ],
)
def test_missing_metadata_is_added(
    op_type: str, others: list[Any], attributes: dict[str, Any], expected: Any
) -> None:
    operands = [_value(["batch", 1, 3]), *(_value(*other) for other in others)]
    assert _completed(op_type, *operands, **attributes) == expected


def test_selection_has_the_type_of_the_choices() -> None:
    condition, scalar, choice = (
        _value([2, 1], BOOL),
        _value([]),
        _value(["batch", 1, 3]),
    )
    assert _completed("Where", condition, scalar, choice) == (FLOAT, ["batch", 2, 3])


def test_unknown_operands_and_operators_stay_open() -> None:
    assert _completed("Add", _value([2]), _value(None)) == (FLOAT, None)
    assert _completed("Relu", _value([2], None)) == (None, [2])
    assert _completed("Relu", _value([2]), domain="custom") == (None, None)
    assert _completed("Unique", _value([2])) == (None, None)


def test_known_metadata_is_not_replaced() -> None:
    known = _value([1])
    assert _completed("Add", _value([]), _value([]), result=known) == (FLOAT, [1])
    named = _value(["batch", None], INT64)
    assert _completed("Neg", _value([7, 3]), result=named) == (INT64, ["batch", 3])


def test_nested_graphs_are_completed() -> None:
    x, result = _value(["batch"]), _value(None, None)
    negated = ir.node("Neg", [x], outputs=[result])
    body = ir.Graph([], [result], nodes=[negated], name="body")
    outer = ir.node("If", [_value([], BOOL)], {"then_branch": body})
    complete_value_metadata(ir.Graph([x], [], nodes=[outer]))

    assert (result.dtype, list(result.shape or ())) == (FLOAT, ["batch"])


def _values(graph: ir.Graph) -> Iterator[ir.Value]:
    for node in graph:
        yield from (value for value in node.outputs if value.name)
        for attribute in node.attributes.values():
            if attribute.type == ir.AttributeType.GRAPH:
                yield from _values(attribute.as_graph())


class _ConvNet(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.conv = nnx.Conv(3, 8, (3, 3), rngs=rngs)
        self.norm = nnx.BatchNorm(8, use_running_average=True, rngs=rngs)
        self.next = nnx.Conv(8, 4, (3, 3), rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = nnx.relu(self.norm(self.conv(x)))
        return self.next(nnx.max_pool(x, (2, 2), strides=(2, 2)))


def _residual(x: jax.Array) -> jax.Array:
    convolution = nnx.Conv(3, 3, (3, 3), rngs=nnx.Rngs(0))
    return convolution(jnp.tanh(convolution(x) * 2) + convolution(x))


@pytest.mark.parametrize(
    ("function", "shape"),
    [
        pytest.param(_ConvNet(nnx.Rngs(0)), ("batch", 16, 16, 3), id="convolutions"),
        pytest.param(_residual, ("batch", 8, 6, 3), id="residual"),
        pytest.param(jnp.spacing, ("batch", 3), id="comparisons"),
        pytest.param(
            lambda x: jax.lax.scan(lambda c, y: (c + y, jnp.cumsum(y)), x[0], x),
            ("batch", 3),
            id="loop",
        ),
    ],
)
def test_all_values_have_valid_types_and_shapes(
    function: Any, shape: tuple[int | str, ...]
) -> None:
    model = to_onnx(function, [jax.ShapeDtypeStruct(shape, jnp.float32)])

    onnx.checker.check_model(model, full_check=True)
    for value in _values(ir.from_proto(model).graph):
        assert value.dtype is not None, value.name
        assert value.shape is not None, value.name


def test_layout_of_values_between_removed_transposes() -> None:
    """The data between two convolutions stays in the layout of ONNX."""
    x = jax.ShapeDtypeStruct(("batch", 16, 16, 3), jnp.float32)
    model = ir.from_proto(to_onnx(_ConvNet(nnx.Rngs(0)), [x]))

    shapes = {node.op_type: list(node.outputs[0].shape or ()) for node in model.graph}
    assert shapes["BatchNormalization"] == ["batch", 8, 16, 16]
    assert shapes["Relu"] == ["batch", 8, 16, 16]
    assert shapes["MaxPool"] == ["batch", 8, 8, 8]
    assert [node.op_type for node in model.graph].count("Transpose") == 2
    assert shapes["Transpose"] == ["batch", 8, 8, 4]
