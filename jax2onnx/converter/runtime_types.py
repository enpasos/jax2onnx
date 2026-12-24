# jax2onnx/converter/runtime_types.py

"""Compute in types that ONNX Runtime has CPU kernels for.

JAX defines operations such as ``maximum`` or ``where`` for every integer type
and for booleans. ONNX leaves some of them out, and ONNX Runtime has no kernel
for others, so the model would not load. ``use_supported_types`` runs such a
node in a wider type and casts the result back, which gives the same values:
integers wrap to their own width again, and a boolean result is true for every
number but zero.

The table lists only what the supported ONNX Runtime versions lack.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, NamedTuple, TypeAlias

import onnx_ir as ir

from .work_types import (
    STANDARD_DOMAINS,
    WorkTypes,
    model_graphs,
    positions,
    tensor_dtype,
)

_D: TypeAlias = ir.DataType
_TypeMap: TypeAlias = Mapping[ir.DataType, ir.DataType]

_BOOL: Final[_TypeMap] = {_D.BOOL: _D.INT32}
_BYTES: Final[_TypeMap] = {_D.INT8: _D.INT32, _D.UINT8: _D.INT32}
_SHORTS: Final[_TypeMap] = {_D.INT16: _D.INT32, _D.UINT16: _D.INT32}
_UINT32: Final[_TypeMap] = {_D.UINT32: _D.INT64}
_UINT64: Final[_TypeMap] = {_D.UINT64: _D.INT64}


class _Gap(NamedTuple):
    """Types that a node cannot compute in, with the type to use instead.

    ``inputs`` and ``outputs`` are the positions that share the type; a
    variadic parameter covers every position from ``variadic_from`` on.
    ``exact`` states that every result fits the original type.
    """

    work_types: _TypeMap
    inputs: tuple[int, ...] = (0,)
    variadic_from: int | None = None
    outputs: tuple[int, ...] = (0,)
    exact: bool = True


_COMPARISON: Final[_Gap] = _Gap(_BOOL, inputs=(0, 1), outputs=())
_EXTREMUM: Final[_Gap] = _Gap({**_BOOL, **_SHORTS}, inputs=(), variadic_from=0)
# DOUBLE holds every uint32. INT64 extrema are wrong before ONNX Runtime 1.32 if
# two values differ only in their lower 32 bits.
_REDUCED_EXTREMUM: Final[_Gap] = _Gap({**_SHORTS, _D.UINT32: _D.DOUBLE})
_POSITION: Final[_Gap] = _Gap({**_BOOL, **_SHORTS, **_UINT32}, outputs=())

_GAPS: Final[Mapping[str, _Gap]] = {
    "Abs": _Gap(_BOOL),
    "Add": _Gap(_BOOL, inputs=(0, 1), exact=False),
    "ArgMax": _POSITION,
    "ArgMin": _POSITION,
    "Clip": _Gap({**_BOOL, **_SHORTS}, inputs=(0, 1, 2)),
    "CumSum": _Gap({**_BOOL, **_BYTES, **_SHORTS, **_UINT32, **_UINT64}, exact=False),
    "Greater": _COMPARISON,
    "GreaterOrEqual": _COMPARISON,
    "Less": _COMPARISON,
    "LessOrEqual": _COMPARISON,
    "Max": _EXTREMUM,
    # FLOAT and DOUBLE hold every value of the integers they replace.
    "MaxPool": _Gap(
        {
            _D.BOOL: _D.FLOAT,
            _D.INT16: _D.FLOAT,
            _D.UINT16: _D.FLOAT,
            _D.INT32: _D.DOUBLE,
            _D.UINT32: _D.DOUBLE,
        }
    ),
    "Min": _EXTREMUM,
    "Mul": _Gap(_BOOL, inputs=(0, 1)),
    "Neg": _Gap(
        {_D.UINT8: _D.INT32, _D.UINT16: _D.INT32, **_UINT32, **_UINT64}, exact=False
    ),
    "Pad": _Gap(_SHORTS, inputs=(0, 2)),
    "ReduceMax": _REDUCED_EXTREMUM,
    "ReduceMin": _REDUCED_EXTREMUM,
    "ReduceProd": _Gap({**_UINT32, **_UINT64}, exact=False),
    "TopK": _Gap({**_BOOL, **_BYTES, **_SHORTS, **_UINT32}),
    "Trilu": _Gap(
        dict.fromkeys(
            (_D.INT8, _D.UINT8, _D.INT16, _D.UINT16, _D.INT32, _D.UINT32, _D.UINT64),
            _D.INT64,
        )
    ),
    "Where": _Gap(
        {**_BOOL, _D.INT8: _D.INT32, **_SHORTS, **_UINT32, **_UINT64}, inputs=(1, 2)
    ),
}

_SCATTER_REDUCTION: Final[_Gap] = _Gap(
    {**_BOOL, _D.FLOAT16: _D.FLOAT}, inputs=(0, 2), exact=False
)


def _gap(node: ir.Node) -> _Gap | None:
    if node.op_type in {"ScatterElements", "ScatterND"}:
        reduction: ir.Attr | None = node.attributes.get("reduction")
        if reduction is not None and reduction.as_string() != "none":
            return _SCATTER_REDUCTION
        return None
    return _GAPS.get(node.op_type)


def use_supported_types(model: ir.Model) -> None:
    """Run nodes without a kernel for their type in a type that has one.

    The main graph, nested control-flow bodies and ONNX Function bodies are
    covered. Graph inputs, graph outputs, Function signatures, initializers and
    value metadata keep their type and identity.
    """
    work_types: WorkTypes = WorkTypes(model)
    for graph, _ in model_graphs(model):
        for node in list(graph.all_nodes()):
            if node.domain not in STANDARD_DOMAINS:
                continue
            gap: _Gap | None = _gap(node)
            if gap is None:
                continue
            inputs: list[int] = positions(
                gap.inputs, gap.variadic_from, len(node.inputs)
            )
            dtype: ir.DataType | None = next(
                (
                    found
                    for index in inputs
                    if (found := tensor_dtype(node.inputs[index])) is not None
                ),
                None,
            )
            if dtype is None or dtype not in gap.work_types:
                continue
            work_types.compute_in(
                node,
                gap.work_types[dtype],
                inputs=inputs,
                outputs=gap.outputs,
                exact=gap.exact,
            )
    work_types.remove_unused_casts()
