# tests/extra_tests/converter/test_layouts_of_observed_values.py

"""A value that an output or a nested graph reads keeps its shape and axis order."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import onnx
import onnx.parser
import onnx.shape_inference
import onnx_ir as ir
import onnxruntime as ort
import pytest

from jax2onnx.converter.ir_optimizations import (
    optimize_graph,
    remove_redundant_reshape_pairs_ir,
    remove_redundant_transpose_add_forests_ir,
    remove_redundant_transpose_pairs_ir,
    remove_redundant_transpose_reduce_ir,
    rewrite_mul_sigmoid_as_swish_ir,
)

# Each program computes ``y`` from ``x`` and leaves ``z`` for another reader.
_PROGRAMS: dict[str, tuple[str, str]] = {
    "transposed": (
        "3,2",
        """
        z = Transpose <perm = [1, 0]> (x)
        y = Transpose <perm = [1, 0]> (z)
        """,
    ),
    "transposed-first": (
        "3,2",
        """
        z = Transpose <perm = [1, 0]> (x)
        a = Relu (z)
        y = Transpose <perm = [1, 0]> (a)
        """,
    ),
    "elementwise": (
        "3,2",
        """
        a = Transpose <perm = [1, 0]> (x)
        z = Relu (a)
        y = Transpose <perm = [1, 0]> (z)
        """,
    ),
    "elementwise-between": (
        "3,2",
        """
        a = Transpose <perm = [1, 0]> (x)
        z = Relu (a)
        b = Abs (z)
        y = Transpose <perm = [1, 0]> (b)
        """,
    ),
    "sum": (
        "3,2",
        """
        a = Transpose <perm = [1, 0]> (x)
        b = Neg (x)
        c = Transpose <perm = [1, 0]> (b)
        z = Add (a, c)
        y = Transpose <perm = [1, 0]> (z)
        """,
    ),
    "operand-of-sum": (
        "3,2",
        """
        z = Transpose <perm = [1, 0]> (x)
        b = Neg (x)
        c = Transpose <perm = [1, 0]> (b)
        a = Add (z, c)
        y = Transpose <perm = [1, 0]> (a)
        """,
    ),
    "sum-of-sums": (
        "3,2",
        """
        a = Transpose <perm = [1, 0]> (x)
        b = Neg (x)
        c = Transpose <perm = [1, 0]> (b)
        z = Add (a, c)
        d = Add (z, a)
        y = Transpose <perm = [1, 0]> (d)
        """,
    ),
    "mean": (
        "1,2",
        """
        a = Transpose <perm = [1, 0]> (x)
        axes = Constant <value_ints = [0]> ()
        z = ReduceMean <keepdims = 1> (a, axes)
        y = Transpose <perm = [1, 0]> (z)
        """,
    ),
    "reshaped": (
        "6",
        """
        flat = Constant <value_ints = [6]> ()
        back = Constant <value_ints = [2, 3]> ()
        z = Reshape (x, flat)
        y = Reshape (z, back)
        """,
    ),
    "reshaped-elementwise": (
        "6",
        """
        flat = Constant <value_ints = [6]> ()
        back = Constant <value_ints = [2, 3]> ()
        a = Reshape (x, flat)
        z = Relu (a)
        y = Reshape (z, back)
        """,
    ),
    "swish": (
        "2,3",
        """
        z = Sigmoid (x)
        a = Mul (x, z)
        b = Mul (z, x)
        y = Sub (a, b)
        """,
    ),
}

_BRANCHES = """
        total = ReduceSum <keepdims = 0> (x)
        positive = Greater (total, total)
        w = If (positive) <
            then_branch = same () => (float[{shape}] w_same) {{ w_same = Identity (z) }},
            else_branch = negative () => (float[{shape}] w_negative) {{ w_negative = Neg (z) }}
        >
"""


def _model(program: str, reader: str) -> onnx.ModelProto:
    shape, body = _PROGRAMS[program]
    rows = "2,1" if program == "mean" else "2,3"
    if reader == "branch":
        body += _BRANCHES.format(shape=shape)
    other = "z" if reader == "output" else "w"
    model = onnx.parser.parse_model(
        f"""
        <ir_version: 10, opset_import: ["" : 24]>
        layouts (float[2,3] x) => (float[{rows}] y, float[{shape}] {other}) {{
        {body}
        }}
        """
    )
    for number, node in enumerate(model.graph.node):
        node.name = f"{node.op_type}_{number}"
    return onnx.shape_inference.infer_shapes(model, strict_mode=True)


def _run(model: onnx.ModelProto, x: np.ndarray) -> list[np.ndarray]:
    onnx.checker.check_model(model, full_check=True)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    return session.run(None, {"x": x})


def _whole_optimizer(graph: ir.Graph) -> None:
    del graph


@pytest.mark.parametrize("reader", ["output", "branch"])
@pytest.mark.parametrize("program", list(_PROGRAMS))
@pytest.mark.parametrize(
    "optimization",
    [
        remove_redundant_transpose_pairs_ir,
        remove_redundant_transpose_add_forests_ir,
        remove_redundant_transpose_reduce_ir,
        remove_redundant_reshape_pairs_ir,
        rewrite_mul_sigmoid_as_swish_ir,
        _whole_optimizer,
    ],
    ids=lambda optimization: optimization.__name__.strip("_"),
)
def test_observed_values_keep_their_layout(
    optimization: Callable[[ir.Graph], None], program: str, reader: str
) -> None:
    x = np.random.default_rng(0).normal(size=(2, 3)).astype(np.float32)
    model = _model(program, reader)
    optimized = ir.from_proto(model)

    if optimization is _whole_optimizer:
        optimize_graph(optimized)
    else:
        optimization(optimized.graph)

    for actual, expected in zip(
        _run(ir.to_proto(optimized), x), _run(model, x), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
