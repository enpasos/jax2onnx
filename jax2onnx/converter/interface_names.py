# jax2onnx/converter/interface_names.py

"""Name the inputs and outputs of an exported model.

Programs feed and read a model through these names. The default names therefore follow
from the signature of the exported function: ``in_0`` for the first argument, ``out_0``
for the first element of a returned tuple, and the own key for an entry of a returned
dictionary. A change inside the function does not change them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
import sys
from typing import Any

from jax.tree_util import (
    DictKey,
    FlattenedIndexKey,
    SequenceKey,
    keystr,
    tree_flatten_with_path,
)
import onnx_ir as ir

from .branch_outputs import copy_output
from .work_types import FreshNames, attribute_graphs


def _is_variable(value: object) -> bool:
    """Whether ``value`` is a variable of Flax NNX, which holds its array as ``value``."""
    nnx = sys.modules.get("flax.nnx")
    return nnx is not None and isinstance(value, nnx.Variable)


def _paths(result: Any) -> list[tuple[Any, ...]]:
    """The place of every array; the array of a variable has the place of the variable."""
    paths: list[tuple[Any, ...]] = []
    for path, leaf in tree_flatten_with_path(result, is_leaf=_is_variable)[0]:
        if _is_variable(leaf):
            for inner, _ in tree_flatten_with_path(leaf)[0]:
                paths.append((*path, *inner[1:]))
        else:
            paths.append(path)
    return paths


def _unique_names(names: Iterable[str]) -> list[str]:
    """Append a counter to every repeated name."""
    unique: dict[str, None] = {}
    for name in names:
        candidate, count = name, 0
        while candidate in unique:
            count += 1
            candidate = f"{name}_{count}"
        unique[candidate] = None
    return list(unique)


def default_output_names(result: Any) -> list[str]:
    """Name every array of ``result`` after its place in the returned structure."""
    names: list[str] = []
    for path in _paths(result):
        first, *rest = path or (SequenceKey(0),)
        if isinstance(first, SequenceKey):
            first = DictKey(f"out_{first.idx}")
        elif isinstance(first, FlattenedIndexKey):
            first = DictKey(f"out_{first.key}")
        names.append(keystr((first, *rest), simple=True, separator=".") or "out_0")
    return _unique_names(names)


def _values(graph: ir.Graph) -> Iterator[ir.Value]:
    """The values that ``graph`` and the bodies in it define."""
    yield from graph.inputs
    yield from graph.initializers.values()
    for node in graph:
        yield from node.outputs
        for body in attribute_graphs(node):
            yield from _values(body)


def name_interface(
    model: ir.Model,
    *,
    input_names: Sequence[str | None] | None,
    output_names: Sequence[str],
    outputs_given: bool,
) -> None:
    """Rename the inputs and outputs; an internal value with such a name gives way.

    ``input_names`` covers the positional inputs, which come first; ``None`` keeps the
    default name. Default output names get a counter where an input has the name.
    """
    graph = model.graph
    names: dict[ir.Value, str] = {value: str(value.name) for value in graph.inputs}
    for value, given in zip(graph.inputs, input_names or ()):
        names[value] = given or names[value]
    if not outputs_given:
        output_names = _unique_names([*names.values(), *output_names])[len(names) :]

    fresh = FreshNames(model)
    for index, name in enumerate(output_names):
        value = graph.outputs[index]
        if names.get(value, name) != name:
            # An input can be an output, and a value can be an output twice.
            value = copy_output(graph, index, fresh)
        names[value] = name

    interface = Counter(names.values())
    repeated = [name for name, count in interface.items() if count > 1]
    if repeated:
        raise ValueError(
            f"More than one input or output has the name {', '.join(repeated)}."
        )
    for value in list(_values(graph)):
        if value not in names and value.name in interface:
            name = str(value.name)
            while name in interface:
                name = fresh.fresh(name)
            names[value] = name
    ir.convenience.rename_values(list(names), list(names.values()))
