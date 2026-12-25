# jax2onnx/converter/unsupported_fusions.py

"""Write patterns that ONNX Runtime fuses wrongly in a form that it keeps.

The graph optimizer of ONNX Runtime replaces some patterns by operators of its own
that cannot compute them:

- A float64 matrix product with a transposed operand becomes ``FusedMatMul`` before
  1.26, and a float64 ``x * sigmoid(x)`` becomes ``QuickGelu`` before 1.31. Neither
  has a float64 kernel, so the session cannot be created.
- The product of a vector and a transposed matrix becomes a ``FusedMatMul`` that
  ignores the transposition. With a dequantized matrix, it becomes an integer product
  that rejects the vector or returns wrong values.
- ``(1 / y) * z`` becomes ``z / y``. For integers, that is another number.
- The float16 product of a constant matrix and an array whose first axis was moved
  becomes a ``FusedMatMul`` that ends the process while the session is created.
- A ``Pad`` in front of an ``AveragePool`` becomes its padding. Older versions reject
  one that is as large as the window. Below opset 21, version 1.24 divides by too few
  elements if the end has more padding than the start.

The replacements compute the same values and match none of these patterns.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Final

import numpy as np
import onnx_ir as ir

from .work_types import STANDARD_DOMAINS, FreshNames, model_graphs, tensor_dtype

# ONNX Runtime moves a Transpose down through other operators, but not through these.
_KEEPS_TRANSPOSE: Final[frozenset[str]] = frozenset(
    {"MatMul", "Einsum", "Gemm", "Conv", "Reshape", "Gather", "GatherND", "Loop", "If"}
)


_FUSED: Final[frozenset[str]] = frozenset({"AveragePool", "Div", "MatMul", "Sigmoid"})

# ONNX Runtime rewrites the division only for these integers.
_DIVIDED_INTEGERS: Final[frozenset[ir.DataType]] = frozenset(
    {ir.DataType.INT32, ir.DataType.INT64}
)


class _Origins:
    """Follows values from the inputs of a Function to the arguments of its calls."""

    def __init__(self, model: ir.Model) -> None:
        self._model: ir.Model = model
        self._arguments: dict[ir.Value, list[ir.Value | None]] | None = None

    def arguments(self, value: ir.Value) -> list[ir.Value | None]:
        """What the calls pass for ``value``, if it is an input of a Function."""
        if self._arguments is None:
            self._arguments = {}
            for graph, _ in model_graphs(self._model):
                for node in graph.all_nodes():
                    function = self._model.functions.get(node.op_identifier())
                    if function is None:
                        continue
                    for parameter, argument in zip(function.inputs, node.inputs):
                        self._arguments.setdefault(parameter, []).append(argument)
        return self._arguments.get(value, [])

    def writers(self, value: ir.Value | None) -> Iterator[ir.Node]:
        """The operators that write ``value``, also inside or outside a Function."""
        pending: list[ir.Value | None] = [value]
        seen: set[ir.Value] = set()
        while pending:
            current: ir.Value | None = pending.pop()
            if current is None or current in seen:
                continue
            seen.add(current)
            node: ir.Node | None = current.producer()
            if node is None:
                pending.extend(self.arguments(current))
                continue
            function = self._model.functions.get(node.op_identifier())
            if function is None:
                yield node
            else:
                pending.append(function.outputs[current.index() or 0])

    def is_transposed(
        self, value: ir.Value | None, moves: Callable[[ir.Node], bool]
    ) -> bool:
        """Whether a ``Transpose`` for which ``moves`` holds can end up at ``value``."""
        pending: list[ir.Value | None] = [value]
        seen: set[ir.Node] = set()
        while pending:
            for node in self.writers(pending.pop()):
                if node in seen:
                    continue
                seen.add(node)
                if node.op_type == "Transpose" and moves(node):
                    return True
                if node.op_type not in _KEEPS_TRANSPOSE:
                    pending.extend(node.inputs)
        return False

    def is_constant(self, value: ir.Value | None) -> bool:
        """Whether ONNX Runtime can calculate ``value`` before the model runs."""
        if value is None or ir.convenience.get_const_tensor(value) is not None:
            return True
        node: ir.Node | None = value.producer()
        if node is None:
            return any(map(self.is_constant, self.arguments(value)))
        return bool(node.inputs) and all(map(self.is_constant, node.inputs))

    def can_be_one(self, value: ir.Value | None) -> bool:
        """Whether ONNX Runtime can find out that ``value`` is the number one."""
        if value is None:
            return False
        tensor: ir.TensorProtocol | None = ir.convenience.get_const_tensor(value)
        if tensor is not None:
            return tensor.size == 1 and int(tensor.numpy().item()) == 1
        if value.producer() is None:
            return any(map(self.can_be_one, self.arguments(value)))
        if value.shape is not None and any(
            isinstance(size, int) and size != 1 for size in value.shape
        ):
            return False
        return self.is_constant(value)


def _moves_an_axis(transpose: ir.Node) -> bool:
    return True


def _moves_the_first_axis(transpose: ir.Node) -> bool:
    order: Sequence[int] = transpose.attributes.get_ints("perm", ())
    return not order or (len(order) > 2 and order[0] != 0)


# The transpositions that ONNX Runtime must not fuse into a matrix product.
_FUSED_TRANSPOSITIONS: Final[dict[ir.DataType | None, Callable[[ir.Node], bool]]] = {
    ir.DataType.DOUBLE: _moves_an_axis,
    ir.DataType.FLOAT16: _moves_the_first_axis,
}


def _matmul_equation(left: int, right: int) -> str:
    """The Einsum equation of ``MatMul`` for operands of these ranks."""
    batch: str = "abcdefgh"[: max(left, right, 2) - 2]
    rows, columns = ("i" if left > 1 else ""), ("k" if right > 1 else "")
    left_batch: str = batch[len(batch) - max(left - 2, 0) :]
    right_batch: str = batch[len(batch) - max(right - 2, 0) :]
    return f"{left_batch}{rows}j,{right_batch}j{columns}->{batch}{rows}{columns}"


# All equations that replace a ``MatMul``.
MATMUL_EQUATIONS: Final[frozenset[str]] = frozenset(
    _matmul_equation(left, right) for left in range(1, 9) for right in range(1, 9)
)


def _multiplies_a_vector(node: ir.Node) -> bool:
    return any(
        v is not None and v.shape is not None and len(v.shape) == 1 for v in node.inputs
    )


def _use_einsum(node: ir.Node, names: FreshNames) -> None:
    left, right = node.inputs
    if left is None or right is None or left.shape is None or right.shape is None:
        return
    node.op_type = "Einsum"
    equation: str = _matmul_equation(len(left.shape), len(right.shape))
    node.attributes["equation"] = ir.AttrString("equation", equation)
    if node.name and "MatMul" in node.name:
        node.name = names.fresh(node.name.replace("MatMul", "Einsum"))


def _multiplies_its_input(sigmoid: ir.Node) -> bool:
    argument: ir.Value | None = sigmoid.inputs[0]
    if argument is None:
        return False
    factors: set[ir.Value | None] = {argument}
    scaling: ir.Node | None = argument.producer()
    if scaling is not None and scaling.op_type == "Mul":
        factors.update(scaling.inputs)
    return any(
        use.node.op_type == "Mul" and not factors.isdisjoint(use.node.inputs)
        for use in sigmoid.outputs[0].uses()
    )


def _use_logistic_formula(sigmoid: ir.Node, names: FreshNames) -> None:
    """Replace ``Sigmoid(x)`` by ``1 / (1 + exp(-x))``."""
    graph: ir.Graph | None = sigmoid.graph
    if graph is None:
        return
    result: ir.Value = sigmoid.outputs[0]
    base: str = result.name or "sigmoid"
    one: ir.Value = ir.Value(name=names.fresh(f"{base}_one"))
    one.type = ir.TensorType(ir.DataType.DOUBLE)
    one.shape = ir.Shape(())
    tensor: ir.TensorProtocol = ir.tensor(np.float64(1.0), name=one.name)
    nodes: list[ir.Node] = [
        ir.Node("", "Constant", [], [ir.AttrTensor("value", tensor)], outputs=[one])
    ]
    current: ir.Value | None = sigmoid.inputs[0]
    for op_type, suffix in (
        ("Neg", "negated"),
        ("Exp", "exp"),
        ("Add", "denominator"),
        ("Reciprocal", "value"),
    ):
        output: ir.Value = ir.Value(name=names.fresh(f"{base}_{suffix}"))
        output.type, output.shape = result.type, result.shape
        operands: list[ir.Value | None] = [current]
        if op_type == "Add":
            operands.append(one)
        nodes.append(ir.Node("", op_type, operands, outputs=[output]))
        current = output
    for node in nodes:
        node.name = names.fresh(f"{sigmoid.name or base}_{node.op_type}")
        node.metadata_props.update(sigmoid.metadata_props)
    final: ir.Value = nodes[-1].outputs[0]
    ir.convenience.replace_nodes_and_values(
        graph, sigmoid, [sigmoid], nodes, [result], [final]
    )


def _negate_twice(division: ir.Node, names: FreshNames) -> None:
    """Separate a quotient from the products that use it."""
    graph: ir.Graph | None = division.graph
    if graph is None:
        return
    result: ir.Value = division.outputs[0]
    base: str = result.name or "quotient"
    current: ir.Value = ir.Value(
        name=names.fresh(f"{base}_raw"), type=result.type, shape=result.shape
    )
    nodes: list[ir.Node] = [
        ir.Node("", "Div", division.inputs, outputs=[current], name=division.name)
    ]
    for suffix in ("negative", "value"):
        output: ir.Value = ir.Value(
            name=names.fresh(f"{base}_{suffix}"), type=result.type, shape=result.shape
        )
        name: str = names.fresh(f"{division.name or base}_Neg")
        nodes.append(ir.Node("", "Neg", [current], outputs=[output], name=name))
        current = output
    for node in nodes:
        node.metadata_props.update(division.metadata_props)
    ir.convenience.replace_nodes_and_values(
        graph, division, [division], nodes, [result], [current]
    )


def _is_padded(pool: ir.Node, origins: _Origins, opset: int) -> bool:
    """Whether a ``Pad`` in front of ``pool`` must not become its padding."""
    window: Sequence[int] = pool.attributes.get_ints("kernel_shape", ())
    for pad in origins.writers(pool.inputs[0]):
        if pad.op_type != "Pad":
            continue
        pads: ir.Value | None = pad.inputs[1]
        amounts = None if pads is None else ir.convenience.get_const_tensor(pads)
        if opset < 21 or amounts is None:
            return True
        if (amounts.numpy().reshape(2, -1)[:, -len(window) :] >= window).any():
            return True
    return False


def _keep_padding_apart(pool: ir.Node) -> None:
    """State that ``pool`` has no padding, which ONNX Runtime does not change."""
    if not any(pool.attributes.get_ints("pads", ())):
        pool.attributes.pop("pads", None)
        pool.attributes["auto_pad"] = ir.AttrString("auto_pad", "VALID")


def avoid_unsupported_fusions(model: ir.Model) -> None:
    """Rewrite the patterns that ONNX Runtime fuses but computes wrongly or not."""
    names: FreshNames = FreshNames(model)
    origins: _Origins = _Origins(model)
    for graph, opset in model_graphs(model):
        for node in list(graph.all_nodes()):
            if node.domain not in STANDARD_DOMAINS or node.op_type not in _FUSED:
                continue
            if node.op_type == "AveragePool":
                if _is_padded(node, origins, opset):
                    _keep_padding_apart(node)
                continue
            dtype: ir.DataType | None = tensor_dtype(node.inputs[0])
            is_float64: bool = dtype is ir.DataType.DOUBLE
            if node.op_type == "MatMul":
                if (
                    _multiplies_a_vector(node)
                    and dtype is not None
                    and dtype.is_floating_point()
                ) or (
                    dtype in _FUSED_TRANSPOSITIONS
                    and any(
                        origins.is_transposed(value, _FUSED_TRANSPOSITIONS[dtype])
                        for value in node.inputs
                    )
                ):
                    _use_einsum(node, names)
            elif node.op_type == "Div":
                if dtype in _DIVIDED_INTEGERS and origins.can_be_one(node.inputs[0]):
                    _negate_twice(node, names)
            elif is_float64 and _multiplies_its_input(node):
                _use_logistic_formula(node, names)
