# jax2onnx/converter/work_types.py

"""Run single nodes in another type than the values around them.

A node can meet a type that its schema or the runtime does not support. Its
inputs are then cast to a wider type and its results are cast back, while the
surrounding graph keeps its values, their types, names and metadata.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import onnx_ir as ir

from jax2onnx.ir_utils import iter_ir_functions

STANDARD_DOMAINS: frozenset[str] = frozenset({"", "ai.onnx"})


def tensor_dtype(value: ir.Value | None) -> ir.DataType | None:
    """Element type of ``value`` if it is known to be a tensor."""
    if value is None or not isinstance(value.type, ir.TensorType):
        return None
    return value.dtype


def positions(
    fixed: tuple[int, ...], variadic_from: int | None, count: int
) -> list[int]:
    """The parameter positions of a rule that a node with ``count`` values has."""
    found: list[int] = [index for index in fixed if index < count]
    if variadic_from is not None:
        found.extend(range(variadic_from, count))
    return found


def attribute_graphs(node: ir.Node) -> list[ir.Graph]:
    graphs: list[ir.Graph] = []
    for attribute in node.attributes.values():
        if attribute.type is ir.AttributeType.GRAPH:
            graphs.append(attribute.as_graph())
        elif attribute.type is ir.AttributeType.GRAPHS:
            graphs.extend(attribute.as_graphs())
    return graphs


def model_graphs(model: ir.Model) -> Iterator[tuple[ir.Graph, int]]:
    """The main graph and the function bodies, each with its ONNX opset."""
    opset: int = model.graph.opset_imports.get("", 0)
    yield model.graph, opset
    for function in iter_ir_functions(model.functions):
        yield function.graph, function.opset_imports.get("", opset)


def name_beside(node: ir.Node, name: str) -> str:
    """``name`` in the scope of ``node``, such as ``encoder/shape``."""
    scope, separator, _ = (node.name or "").rpartition("/")
    return f"{scope}{separator}{name}"


def name_with_operator(node: ir.Node, op_type: str) -> str:
    """The name of ``node`` if it had the operator ``op_type``; its scope stays."""
    own = (node.name or node.op_type).rpartition("/")[2]
    return name_beside(node, own.replace(node.op_type, op_type))


class FreshNames:
    """Fresh value and node names that stay unique across the whole model."""

    def __init__(self, model: ir.Model) -> None:
        self._model: ir.Model = model
        # Collected on first use: most models need no new name at all.
        self._used: set[str] | None = None

    def _collect(self) -> set[str]:
        used: set[str] = set()
        for graph, _ in model_graphs(self._model):
            scopes: list[ir.Graph] = [graph]
            for node in graph.all_nodes():
                scopes.extend(attribute_graphs(node))
                used.update(value.name for value in node.outputs if value.name)
                if node.name:
                    used.add(node.name)
            for scope in scopes:
                used.update(
                    value.name
                    for value in (*scope.inputs, *scope.initializers.values())
                    if value.name
                )
        return used

    def fresh(self, base: str) -> str:
        if self._used is None:
            self._used = self._collect()
        candidate: str = base
        suffix: int = 0
        while candidate in self._used:
            suffix += 1
            candidate = f"{base}_{suffix}"
        self._used.add(candidate)
        return candidate

    def change_operator(self, node: ir.Node, op_type: str) -> None:
        """Let ``node`` be an ``op_type``, also in its name."""
        name = name_with_operator(node, op_type)
        if name != node.name:
            node.name = self.fresh(name)
        node.op_type = op_type


def _copy_shape(shape: ir.Shape | None) -> ir.Shape | None:
    return None if shape is None else ir.Shape(shape.dims)


def _cast_node(
    source: ir.Value,
    target: ir.Value,
    dtype: ir.DataType,
    *,
    name: str,
    like: ir.Node,
) -> ir.Node:
    return ir.Node(
        "",
        "Cast",
        inputs=[source],
        attributes=[ir.AttrInt64("to", int(dtype))],
        outputs=[target],
        name=name,
        metadata_props=dict(like.metadata_props),
    )


def _label(dtype: ir.DataType) -> str:
    return "float32" if dtype is ir.DataType.FLOAT else dtype.name.lower()


class WorkTypes:
    """Rewrites nodes of one model and shares the casts between them."""

    def __init__(self, model: ir.Model) -> None:
        self._names: FreshNames = FreshNames(model)
        self._work: dict[tuple[int, ir.Value, ir.DataType], ir.Value] = {}
        self._restored: list[ir.Node] = []

    def compute_in(
        self,
        node: ir.Node,
        dtype: ir.DataType,
        *,
        inputs: Iterable[int],
        outputs: Iterable[int],
        exact: bool = False,
    ) -> None:
        """Let ``node`` compute in ``dtype``.

        ``inputs`` and ``outputs`` are the positions that share the type to
        replace. ``exact`` states that every result fits the original type, so
        a later node may read the result before it is cast back.
        """
        graph: ir.Graph | None = node.graph
        if graph is None:
            return
        source_dtype: ir.DataType | None = None
        for index in inputs:
            source: ir.Value | None = node.inputs[index]
            if source is None:
                continue
            source_dtype = source_dtype or source.dtype
            key = (id(graph), source, dtype)
            work: ir.Value | None = self._work.get(key)
            if work is None:
                # One consumer-local Cast per source value and graph scope. It
                # precedes the first consumer, hence every later one as well.
                work = ir.Value(
                    name=self._names.fresh(
                        f"{source.name or 'value'}_as_{_label(dtype)}"
                    ),
                    shape=_copy_shape(source.shape),
                    type=ir.TensorType(dtype),
                )
                name = self._names.fresh(f"{work.name}_cast")
                graph.insert_before(
                    node, _cast_node(source, work, dtype, name=name, like=node)
                )
                self._work[key] = work
            node.replace_input_with(index, work)

        for index in outputs:
            raw: ir.Value = node.outputs[index]
            result_dtype = source_dtype if raw.type is None else tensor_dtype(raw)
            # The outputs share the type parameter of the inputs, so the node
            # now writes ``dtype`` here whatever the value declared.
            if result_dtype is None or result_dtype != source_dtype:
                continue
            if not raw.uses() and not raw.is_graph_output():
                raw.type = ir.TensorType(dtype)
                continue
            # The source value keeps its name, type, shape, metadata, consumers
            # and graph-output slot; the node itself writes a work value.
            restored: ir.Value = ir.Value(
                name=raw.name,
                shape=_copy_shape(raw.shape),
                type=ir.TensorType(result_dtype),
                doc_string=raw.doc_string,
                metadata_props=dict(raw.metadata_props),
            )
            ir.convenience.replace_all_uses_with(
                raw, restored, replace_graph_outputs=True
            )
            raw.name = self._names.fresh(
                f"{restored.name or 'value'}_in_{_label(dtype)}"
            )
            raw.type = ir.TensorType(dtype)
            raw.metadata_props.clear()
            name = self._names.fresh(f"{raw.name}_cast")
            cast = _cast_node(raw, restored, result_dtype, name=name, like=node)
            graph.insert_after(node, cast)
            if exact:
                self._work[(id(graph), restored, dtype)] = raw
                self._restored.append(cast)

    def remove_unused_casts(self) -> None:
        """Remove casts back to a type that no node reads any more."""
        for cast in self._restored:
            (value,) = cast.outputs
            if cast.graph is None or value.uses() or value.is_graph_output():
                continue
            cast.graph.remove(cast, safe=True)
        self._restored.clear()
