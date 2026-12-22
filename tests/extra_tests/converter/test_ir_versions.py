# tests/extra_tests/converter/test_ir_versions.py

"""The declared IR version covers the data types that a model uses."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnx_ir as ir
import pytest

from jax2onnx import to_onnx
from jax2onnx.converter.ir_versions import raise_ir_version_for_dtypes
from jax2onnx.user_interface import StateInput

_X = jax.ShapeDtypeStruct((3, 2), jnp.float32)


def _codes(dtype: Any) -> jax.Array:
    return jnp.asarray(np.array([[1, 0], [0, 1]]), dtype)


@pytest.mark.parametrize(
    ("dtype", "opset", "expected"),
    [
        (jnp.int8, 25, 10),
        (jnp.int4, 25, 10),
        (jnp.int2, 25, 13),
        (jnp.uint2, 25, 13),
    ],
)
@pytest.mark.parametrize("in_loop", [False, True])
def test_export_raises_the_version_only_for_newer_types(
    dtype: Any, opset: int, expected: int, in_loop: bool
) -> None:
    codes = _codes(dtype)

    def product(x: Any) -> Any:
        return x @ codes.astype(jnp.float32)

    fn = (lambda xs: jax.lax.map(product, xs)) if in_loop else product
    model = to_onnx(fn, [_X], opset=opset)

    assert model.ir_version == expected
    onnx.checker.check_model(model, full_check=True)


def test_state_input_raises_the_version() -> None:
    codes = _codes(jnp.int2)
    model = to_onnx(
        jax.tree_util.Partial(lambda codes, x: x @ codes.astype(jnp.float32), codes),
        [_X],
        state=[StateInput(codes, "codes", overridable=False)],
        opset=25,
    )

    assert model.ir_version == 13
    onnx.checker.check_model(model, full_check=True)


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (ir.DataType.FLOAT, 10),
        (ir.DataType.FLOAT4E2M1, 11),
        (ir.DataType.FLOAT8E8M0, 12),
        (ir.DataType.INT2, 13),
    ],
)
@pytest.mark.parametrize("place", ["input", "function", "body", "attribute"])
def test_types_are_found_in_every_part_of_a_model(
    dtype: ir.DataType, expected: int, place: str
) -> None:
    value = ir.val("v", dtype=dtype, shape=[1])
    inner = ir.Graph([value], [value], nodes=[], name="inner")
    if place == "input":
        model = ir.Model(inner, ir_version=10)
    elif place == "function":
        function = ir.Function("custom", "f", "", graph=inner, attributes=[])
        model = ir.Model(
            ir.Graph([], [], nodes=[], name="g"), ir_version=10, functions=[function]
        )
    else:
        if place == "body":
            node = ir.Node("", "Loop", [], [ir.AttrGraph("body", inner)])
        else:
            tensor = ir.LazyTensor(
                lambda: ir.tensor([0]), dtype=dtype, shape=ir.Shape([1])
            )
            node = ir.Node("", "Constant", [], [ir.AttrTensor("value", tensor)])
        model = ir.Model(ir.Graph([], [], nodes=[node], name="g"), ir_version=10)

    raise_ir_version_for_dtypes(model)

    assert model.ir_version == expected


def test_a_higher_version_is_kept() -> None:
    model = ir.Model(ir.Graph([], [], nodes=[], name="g"), ir_version=14)
    raise_ir_version_for_dtypes(model)
    assert model.ir_version == 14
