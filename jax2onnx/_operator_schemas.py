# jax2onnx/_operator_schemas.py

"""Reject a finished model that its target opset does not define.

Lowerings choose operators for the target opset and the traced types. If one of
them misses a case, no runtime can load the result. This check turns the case
into an error of the export that names the operator, instead of a load error on
the target machine.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache
from typing import NamedTuple

import onnx
import onnx_ir as ir
from onnx.defs import OpSchema, SchemaError

from jax2onnx.ir_utils import iter_ir_functions

_STANDARD_DOMAINS: frozenset[str] = frozenset({"", "ai.onnx"})
_Option = OpSchema.FormalParameterOption


class _Parameter(NamedTuple):
    name: str
    type_name: str
    types: frozenset[str]
    shares_type: bool


class _Side(NamedTuple):
    """The inputs or the outputs that an operator takes."""

    parameters: tuple[_Parameter, ...]
    fewest: int
    most: int

    def parameter(self, index: int) -> _Parameter:
        return self.parameters[min(index, len(self.parameters) - 1)]


class _Operator(NamedTuple):
    inputs: _Side
    outputs: _Side
    attributes: frozenset[str]
    required: frozenset[str]


def _side(
    parameters: Sequence[OpSchema.FormalParameter],
    constraints: Mapping[str, frozenset[str]],
    fewest: int,
    most: int,
) -> _Side:
    return _Side(
        tuple(
            _Parameter(
                name=parameter.name,
                type_name=parameter.type_str,
                # Reading the property ``types`` fails in ONNX 1.20.
                types=constraints.get(
                    parameter.type_str, frozenset({parameter.type_str})
                ),
                shares_type=parameter.type_str in constraints
                and (
                    parameter.option is not _Option.Variadic or parameter.is_homogeneous
                ),
            )
            for parameter in parameters
        ),
        fewest,
        most,
    )


@lru_cache(maxsize=None)
def _operator(op_type: str, opset: int) -> _Operator | None:
    try:
        schema: OpSchema = onnx.defs.get_schema(
            op_type, max_inclusive_version=opset, domain=""
        )
    except SchemaError:
        return None
    constraints = {
        item.type_param_str: frozenset(item.allowed_type_strs)
        for item in schema.type_constraints
    }
    return _Operator(
        inputs=_side(schema.inputs, constraints, schema.min_input, schema.max_input),
        outputs=_side(
            schema.outputs, constraints, schema.min_output, schema.max_output
        ),
        attributes=frozenset(schema.attributes),
        required=frozenset(
            name for name, item in schema.attributes.items() if item.required
        ),
    )


def _first_opset(op_type: str) -> int | None:
    versions = [
        schema.since_version
        for schema in onnx.defs.get_all_schemas_with_history()
        if schema.domain == "" and schema.name == op_type
    ]
    return min(versions, default=None)


def _type_name(value: ir.Value | None) -> str | None:
    if value is None or not isinstance(value.type, ir.TensorType):
        return None
    return f"tensor({value.type.dtype.name.lower()})"


def _type_problem(node: ir.Node, operator: _Operator, opset: int) -> str | None:
    shared: dict[str, tuple[str, str]] = {}
    for side, values, verb in (
        (operator.inputs, node.inputs, "take"),
        (operator.outputs, node.outputs, "return"),
    ):
        for index, value in enumerate(values):
            found = _type_name(value)
            if found is None or not side.parameters:
                continue
            parameter = side.parameter(index)
            if found not in parameter.types:
                return (
                    f"ONNX {node.op_type} does not {verb} {found} for "
                    f"'{parameter.name}' at opset {opset}"
                )
            if not parameter.shares_type:
                continue
            other, expected = shared.setdefault(
                parameter.type_name, (parameter.name, found)
            )
            if found != expected:
                return (
                    f"ONNX {node.op_type} needs one type for '{other}' and "
                    f"'{parameter.name}', but got {expected} and {found}"
                )
    return None


def _problem(node: ir.Node, opset: int) -> str | None:
    operator = _operator(node.op_type, opset)
    if operator is None:
        first = _first_opset(node.op_type)
        if first is None:
            return f"ONNX has no operator {node.op_type}"
        return f"ONNX {node.op_type} needs opset {first} or later, not {opset}"
    unknown = sorted(set(node.attributes) - operator.attributes)
    if unknown:
        return f"ONNX {node.op_type} has no attribute '{unknown[0]}' at opset {opset}"
    missing = sorted(operator.required - set(node.attributes))
    if missing:
        return f"ONNX {node.op_type} needs the attribute '{missing[0]}'"
    for side, values, label in (
        (operator.inputs, node.inputs, "inputs"),
        (operator.outputs, node.outputs, "outputs"),
    ):
        if not side.fewest <= len(values) <= side.most:
            return (
                f"ONNX {node.op_type} does not have {len(values)} {label} at "
                f"opset {opset}"
            )
    return _type_problem(node, operator, opset)


def _nodes(model: ir.Model) -> Iterator[tuple[ir.Node, int]]:
    default = model.graph.opset_imports.get("", 0)
    for node in model.graph.all_nodes():
        yield node, default
    for function in iter_ir_functions(model.functions):
        opset = function.opset_imports.get("", default)
        for node in function.graph.all_nodes():
            yield node, opset


def check_operators(model: ir.Model) -> None:
    """Raise ``NotImplementedError`` if a node does not fit its ONNX operator.

    Checked are the operator, its attributes, the number of inputs and outputs
    and their types at the opset of the model. Operators of other domains are
    left to the runtime that provides them, and so are opsets that the installed
    ONNX package does not know.
    """
    newest = onnx.defs.onnx_opset_version()
    for node, opset in _nodes(model):
        if node.domain not in _STANDARD_DOMAINS or opset > newest:
            continue
        problem = _problem(node, opset)
        if problem is not None:
            raise NotImplementedError(
                f"The export would not be a valid ONNX model: {problem} "
                f"(node '{node.name or '<unnamed>'}'). Another opset or another "
                "dtype may avoid this. Otherwise, please report it at "
                "https://github.com/enpasos/jax2onnx/issues."
            )
