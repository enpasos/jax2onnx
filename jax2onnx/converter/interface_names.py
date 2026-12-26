# jax2onnx/converter/interface_names.py

"""Name the inputs and outputs of an exported model.

The names are the interface through which callers feed and read a model, so the
default names follow from the signature of the exported function: ``in_0`` for
the first argument, ``out_0`` for the first element of a returned tuple, and the
own key for an entry of a returned dictionary. A change inside the function does
not change them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from jax.tree_util import SequenceKey, tree_flatten_with_path
import onnx_ir as ir

from .pytree_io import path_name, unique_names


def _is_plain_sequence(result: object) -> bool:
    """Whether the function returns several results rather than one named tuple."""
    return type(result) in (tuple, list)


def _paths(result: Any) -> list[tuple[Any, ...]]:
    return [tuple(path) for path, _ in tree_flatten_with_path(result)[0]]


def _joined(name: str, path: Sequence[Any]) -> str:
    rest = path_name(path)
    return f"{name}.{rest}" if rest else name


def default_output_names(result: Any) -> list[str]:
    """Name every array of ``result`` after its place in the returned structure."""
    names: list[str] = []
    for path in _paths(result):
        if path and isinstance(path[0], SequenceKey):
            names.append(_joined(f"out_{path[0].idx}", path[1:]))
        else:
            names.append(path_name(path) or "out_0")
    return unique_names(names)


def given_output_names(result: Any, given: Sequence[str]) -> list[str]:
    """Apply one name per array, or one name per returned element."""
    paths = _paths(result)
    if len(given) == len(paths):
        return list(given)
    several = _is_plain_sequence(result)
    if len(given) != (len(result) if several else 1):
        raise ValueError(
            f"output_names length ({len(given)}) must match traced outputs "
            f"({len(paths)})."
        )
    if not several:
        return unique_names(_joined(given[0], path) for path in paths)
    return unique_names(_joined(given[path[0].idx], path[1:]) for path in paths)


def _separate_outputs(graph: ir.Graph, returned: Sequence[bool]) -> None:
    """Give every output a value of its own, so that it can have its own name.

    ``returned`` marks each input that is an output under its own name.
    """
    seen: set[ir.Value] = set(graph.inputs)
    names = {node.name for node in graph}
    count = 0
    for index, value in enumerate(list(graph.outputs)):
        if value not in seen or returned[index]:
            seen.add(value)
            continue
        while (name := f"Identity_{count}") in names:
            count += 1
        names.add(name)
        output = ir.Value(type=value.type, shape=value.shape)
        graph.append(ir.node("Identity", [value], outputs=[output], name=name))
        graph.outputs[index] = output


def _defined_values(graph: ir.Graph) -> list[ir.Value]:
    values = dict.fromkeys((*graph.inputs, *graph.initializers.values()))
    for node in graph:
        values.update(dict.fromkeys(node.outputs))
    return list(values)


def name_interface(
    graph: ir.Graph,
    *,
    input_names: Sequence[str] | None,
    output_names: Sequence[str],
    outputs_given: bool,
) -> None:
    """Rename the inputs and outputs; an internal value with such a name gives way.

    ``input_names`` covers the positional inputs, which come first. Default
    output names get a counter where an input already has the name.
    """
    names: dict[ir.Value, str] = {
        value: str(value.name) for value in graph.inputs if value.name
    }
    if input_names is not None:
        names.update(zip(graph.inputs, input_names))
        if len(set(names.values())) != len(names):
            raise ValueError("Custom input/output names must be globally unique.")
    if not outputs_given:
        output_names = unique_names([*names.values(), *output_names])[len(names) :]
    returned = [
        names.get(value) == name
        for value, name in zip(graph.outputs, output_names, strict=True)
    ]
    shared = {name for name, own in zip(output_names, returned) if not own}
    shared &= set(names.values())
    if shared:
        raise ValueError(
            f"output_names collide with the names of inputs: {', '.join(sorted(shared))}."
        )

    _separate_outputs(graph, returned)
    names.update(zip(graph.outputs, output_names, strict=True))

    interface = set(names.values())
    values = _defined_values(graph)
    taken = interface | {str(value.name) for value in values if value.name}
    for value in values:
        if value in names or value.name not in interface:
            continue
        count = 1
        while (unused := f"{value.name}_{count}") in taken:
            count += 1
        taken.add(unused)
        names[value] = unused
    ir.convenience.rename_values(list(names), list(names.values()))
