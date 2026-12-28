# jax2onnx/converter/interface_names.py

"""Name the inputs and outputs of an exported model, and number its nodes.

Programs feed and read a model through these names. The default names therefore follow
from the signature of the exported function: ``in_0`` for the first argument, ``out_0``
for the first element of a returned tuple, and the own key for an entry of a returned
dictionary. A change inside the function does not change them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from typing import Any, Final

from jax.tree_util import DictKey, FlattenedIndexKey, SequenceKey
import onnx_ir as ir

from jax2onnx.plugins._module_state import CarriedState

from .branch_outputs import copy_output
from .pytree_io import leaves_with_paths, path_name, unique_names
from .work_types import FreshNames, attribute_graphs, model_graphs


# The output ``new_state.cache`` returns the new value of the input ``state.cache``.
STATE_PREFIX: Final[str] = "state."
NEW_PREFIX: Final[str] = "new_"


def _paths(result: Any) -> list[tuple[Any, ...]]:
    return [path for path, _ in leaves_with_paths(result)]


def default_output_names(result: Any) -> list[str]:
    """Name every array of ``result`` after its place in the returned structure."""
    names: list[str] = []
    for path in _paths(result):
        first, *rest = path or (SequenceKey(0),)
        if isinstance(first, SequenceKey):
            first = DictKey(f"out_{first.idx}")
        elif isinstance(first, FlattenedIndexKey):
            first = DictKey(f"out_{first.key}")
        names.append(path_name((first, *rest)) or "out_0")
    return unique_names(names)


def given_output_names(result: Any, given: Sequence[str]) -> list[str]:
    """Apply one name per array, or one name per returned element."""
    paths = _paths(result)
    if len(given) == len(paths):
        return list(given)
    several = type(result) in (tuple, list)
    if len(given) != (len(result) if several else 1):
        raise ValueError(
            f"output_names length ({len(given)}) must match traced outputs "
            f"({len(paths)})."
        )
    if several:
        paths = [(DictKey(given[path[0].idx]), *path[1:]) for path in paths]
    else:
        paths = [(DictKey(given[0]), *path) for path in paths]
    return unique_names(map(path_name, paths))


def state_names(
    inputs: Sequence[str], others: Sequence[str], state: Sequence[CarriedState]
) -> tuple[list[str], list[str]]:
    """Name the inputs with the old, and the outputs with the new values of ``state``.

    ``inputs`` are the names of the inputs before them, and ``others`` are further names
    that are taken.
    """
    taken = {*inputs, *others}
    old: list[str] = []
    new: list[str] = []
    for entry in state:
        name = base = (
            f"{STATE_PREFIX}{entry.name}"
            if entry.is_new_input
            else inputs[entry.position]
        )
        count = 0
        while f"{NEW_PREFIX}{name}" in taken or (entry.is_new_input and name in taken):
            count += 1
            name = f"{base}_{count}"
        taken |= {name, f"{NEW_PREFIX}{name}"}
        new.append(f"{NEW_PREFIX}{name}")
        if entry.is_new_input:
            old.append(name)
    return old, new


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
        output_names = unique_names([*names.values(), *output_names])[len(names) :]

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


def name_results(function: ir.Graph, names: Sequence[str]) -> None:
    """Name the outputs in the body of a function, and give each a value of its own.

    ONNX does not allow a function to return a value twice, and ONNX Runtime cannot load
    one that returns an input. Optimizations can bring about both, so this is also a step
    after them.
    """
    # A function has its own names, so its body is like a model here.
    model = ir.Model(function, ir_version=10)
    name_interface(model, input_names=None, output_names=names, outputs_given=False)


def number_nodes(model: ir.Model) -> None:
    """Name every node after its scope and operator, for example ``encoder/Gemm_0``.

    This is the last step of an export, because the optimizer removes nodes and changes
    operators. A node that it adds has the name of a node or value in the same scope.
    The call of an ONNX function keeps its name.
    """
    for graph, _ in model_graphs(model):
        nodes: list[ir.Node] = []
        calls: set[str | None] = set()
        for node in graph.all_nodes():
            if node.op_identifier() in model.functions:
                calls.add(node.name)
            else:
                nodes.append(node)
        counts: Counter[str] = Counter()
        for node in nodes:
            scope, separator, _ = (node.name or "").rpartition("/")
            base = f"{scope}{separator}{node.op_type}"
            while (name := f"{base}_{counts[base]}") in calls:
                counts[base] += 1
            counts[base] += 1
            node.name = name
