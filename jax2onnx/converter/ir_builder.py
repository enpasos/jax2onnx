# jax2onnx/converter/ir_builder.py


from __future__ import annotations

import os
import traceback
from collections.abc import Callable, Mapping, MutableSequence, Sequence
from typing import (
    Any,
    Final,
    Iterable,
    Iterator,
    Optional,
    Tuple,
    Union,
    overload,
)

import numpy as np
import numpy.typing as npt
import onnx_ir as ir
from onnx_ir.tape import Tape

from jax2onnx._version import package_version
from jax2onnx.ir_utils import (
    const_value_to_numpy,
    ir_shape_from_dims,
    numpy_dtype_to_ir,
    same_payload,
    tensor_attr,
)

from .typing_support import SymbolicDimOrigin

STACKTRACE_METADATA_KEY: Final[str] = "pkg.jax2onnx.stacktrace"
JAX_TRACE_METADATA_KEY: Final[str] = "pkg.jax2onnx.jax_traceback"
JAX_CALLSITE_METADATA_KEY: Final[str] = "pkg.jax2onnx.callsite"
PLUGIN_METADATA_KEY: Final[str] = "pkg.jax2onnx.plugin"
_PRODUCER_VERSION: Final[str | None] = package_version()
_STACKTRACE_IGNORE_PATTERNS: Final[tuple[str, ...]] = (
    "jax2onnx/converter/ir_builder.py",
    "onnx_ir/_tape.py",
    "onnx_ir/tape.py",
    "traceback.py",
)


def _python_value(value: Any) -> Any:
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_python_value(item) for item in value]
    return value


def _python_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Convert NumPy numbers, which JAX uses for some axes and ONNX IR rejects."""
    return {name: _python_value(value) for name, value in (attributes or {}).items()}


def _output_name(op_type: str) -> str:
    return f"{op_type.lower()}_out"


class _Names:
    """The names of the values or of the nodes in a graph."""

    def __init__(self) -> None:
        self._taken: set[str] = set()
        self._counters: dict[str, int] = {}

    def fresh(self, base: str) -> str:
        """Return an unused name: ``base`` and a counter."""
        separator = "" if base.endswith(("_", "/")) else "_"
        count = self._counters.get(base, 0)
        while (name := f"{base}{separator}{count}") in self._taken:
            count += 1
        self._counters[base] = count + 1
        self._taken.add(name)
        return name

    def reserve(self, name: str) -> str:
        """Return ``name`` itself, or with a counter if it is taken."""
        unused, count = name, 0
        while unused in self._taken:
            count += 1
            unused = f"{name}_{count}"
        self._taken.add(unused)
        return unused


class _DynamicTapeBuilder(Tape):
    """Preserve ``builder.Op(...)`` syntax on top of the public Tape API."""

    def __init__(
        self,
        graph: ir.Graph,
        value_name: Callable[[str], str],
        node_name: Callable[[str], str],
    ) -> None:
        super().__init__(graph)
        self._value_name = value_name
        self._node_name = node_name

    def __getattr__(self, op_type: str) -> Any:
        return lambda *args, **kwargs: self._make_node(op_type, args, kwargs)

    def _make_node(
        self,
        op_type: str,
        inputs: Sequence[ir.Value | None],
        kwargs: dict[str, Any],
    ) -> ir.Value | Sequence[ir.Value]:
        domain = kwargs.pop("_domain", "")
        version = kwargs.pop("_version", None)
        outputs = kwargs.pop("_outputs", 1)
        names: Sequence[str]
        if isinstance(outputs, int):
            names = [self._value_name(_output_name(op_type)) for _ in range(outputs)]
        elif (
            isinstance(outputs, Sequence)
            and not isinstance(outputs, (str, bytes, bytearray))
            and all(isinstance(name, str) for name in outputs)
        ):
            names = outputs
        else:
            raise TypeError("_outputs must be an int or a non-text sequence of strings")

        values = super().op_multi_out(
            op_type,
            inputs=inputs,
            attributes=_python_attributes(kwargs),
            domain=domain,
            version=version,
            outputs=[ir.Value(name=name) for name in names],
            name=self._node_name(op_type),
        )
        return values[0] if len(values) == 1 else values


class _InitializerList(MutableSequence[ir.Value]):
    """List-like view over graph initializers that preserves builder semantics."""

    def __init__(self, graph: ir.Graph):
        self._graph = graph

    def __len__(self) -> int:
        return len(self._graph.initializers)

    def __bool__(self) -> bool:
        return len(self) > 0

    def __iter__(self) -> Iterator[ir.Value]:
        return iter(self._values())

    def __contains__(self, value: object) -> bool:
        return any(existing is value for existing in self._graph.initializers.values())

    @overload
    def __getitem__(self, index: int) -> ir.Value: ...

    @overload
    def __getitem__(self, index: slice) -> list[ir.Value]: ...

    def __getitem__(self, index: Union[int, slice]) -> Union[ir.Value, list[ir.Value]]:
        values = self._values()
        return values[index]

    @overload
    def __setitem__(self, index: int, value: ir.Value) -> None: ...

    @overload
    def __setitem__(self, index: slice, value: Iterable[ir.Value]) -> None: ...

    def __setitem__(
        self, index: Union[int, slice], value: Union[ir.Value, Iterable[ir.Value]]
    ) -> None:
        values = self._values()
        if isinstance(index, slice):
            if not isinstance(value, Iterable):
                raise TypeError("Slice assignment expects an iterable of ir.Value")
            values[index] = list(value)
        else:
            if not isinstance(value, ir.Value):
                raise TypeError("Expected ir.Value for item assignment")
            values[index] = value
        self.replace(values)

    @overload
    def __delitem__(self, index: int) -> None: ...

    @overload
    def __delitem__(self, index: slice) -> None: ...

    def __delitem__(self, index: Union[int, slice]) -> None:
        values = self._values()
        del values[index]
        self.replace(values)

    def insert(self, index: int, value: ir.Value) -> None:
        values = self._values()
        values.insert(index, value)
        self.replace(values)

    def extend(self, values: Iterable[ir.Value]) -> None:
        for value in values:
            self.append(value)

    def append(self, value: ir.Value) -> None:
        self._add(value)

    def remove(self, value: ir.Value) -> None:
        for name, existing in list(self._graph.initializers.items()):
            if existing is value:
                del self._graph.initializers[name]
                return
        raise ValueError("Initializer not found in builder")

    def clear(self) -> None:
        self._graph.initializers.clear()

    def replace(self, values: Iterable[ir.Value]) -> None:
        self.clear()
        self.extend(values)

    def copy(self) -> list[ir.Value]:
        return self._values()

    def pop(self, index: int = -1) -> ir.Value:
        values = self._values()
        value = values.pop(index)
        self.replace(values)
        return value

    def _add(self, value: ir.Value) -> None:
        name = value.name
        if name is None:
            raise ValueError("Initializer values must have a name")

        # Prefer the graph container API to register initializers. It
        # maintains graph invariants better than raw item assignment.
        # Additionally enforce a no-readd policy for duplicate names:
        # - If an initializer with the same name already exists and the
        #   constant payloads are identical, reuse the existing one and do
        #   not overwrite connections.
        # - If a different payload is attempted under the same name, raise.

        if name in self._graph.initializers:
            existing = self._graph.initializers[name]
            if existing is value:
                return

            arr_new = const_value_to_numpy(value)
            arr_old = const_value_to_numpy(existing)
            if arr_new is not None and arr_old is not None:
                if same_payload(arr_new, arr_old):
                    # Keep using the existing initializer to preserve
                    # value connections; do not re-add.
                    return
                raise ValueError(
                    f"Initializer '{name}' already exists with different data"
                )
            # If payloads are not comparable, be conservative and reject.
            raise ValueError(
                f"Initializer '{name}' already exists and payloads are not comparable"
            )

        # No conflict: register through the container's add method.
        self._graph.initializers.add(value)

    def _values(self) -> list[ir.Value]:
        return list(self._graph.initializers.values())

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{list(self)!r}"


class IRBuilder:
    """
    Minimal IR graph assembler for converter.
    Holds a mapping from jaxpr vars to ir.Values, and accumulates nodes/inputs/outputs.
    """

    def __init__(
        self,
        *,
        opset: int,
        enable_stacktrace_metadata: bool = False,
    ):
        self.opset = opset
        graph = ir.Graph(
            inputs=[],
            outputs=[],
            nodes=[],
            initializers=[],
            name="main_graph",
            opset_imports={"": self.opset},
        )
        self.graph = graph
        self._inputs: MutableSequence[ir.Value] = graph.inputs
        self._outputs: MutableSequence[ir.Value] = graph.outputs
        self._nodes: ir.Graph = graph
        self._initializers = _InitializerList(graph)
        self._tape_builder = _DynamicTapeBuilder(
            graph, self.fresh_name, self.fresh_node_name
        )
        self.used_opsets: set[tuple[str, int | None]] = self._tape_builder.used_opsets

        # Intermediate ValueInfo entries (propagated to ir.Graph)
        self._function_mode: bool = False
        self._var2val: dict[Any, ir.Value] = {}
        self._reshaped_initializers: dict[
            tuple[ir.Value, tuple[int, ...]], ir.Value
        ] = {}
        self._value_names = _Names()
        self._node_names = _Names()
        self._name_scope: str = ""
        # optional: symbolic dim origins used by some plugins
        self._sym_origin: dict[str, SymbolicDimOrigin] = {}
        self._stacktrace_metadata_enabled: bool = enable_stacktrace_metadata
        self._stacktrace_rel_base: str = os.getcwd()
        self._current_jax_traceback: Optional[str] = None
        self._current_plugin_identifier: Optional[str] = None
        self._current_plugin_line: Optional[str] = None
        self._stacktrace_detail: str = "minimal"

    @property
    def inputs(self) -> MutableSequence[ir.Value]:
        return self._inputs

    @inputs.setter
    def inputs(self, values: Iterable[ir.Value]) -> None:
        self._inputs.clear()
        self._inputs.extend(values)

    @property
    def outputs(self) -> MutableSequence[ir.Value]:
        return self._outputs

    @outputs.setter
    def outputs(self, values: Iterable[ir.Value]) -> None:
        self._outputs.clear()
        self._outputs.extend(values)

    @property
    def nodes(self) -> ir.Graph:
        return self._nodes

    @nodes.setter
    def nodes(self, values: Iterable[ir.Node]) -> None:
        existing = list(self._nodes)
        for node in existing:
            self._nodes.remove(node)
        self._nodes.extend(values)

    @property
    def initializers(self) -> _InitializerList:
        return self._initializers

    @initializers.setter
    def initializers(self, values: Iterable[ir.Value]) -> None:
        self._initializers.replace(values)

    @property
    def reshaped_initializers(self) -> dict[tuple[ir.Value, tuple[int, ...]], ir.Value]:
        """Constant views local to this builder, excluded from exported graphs."""
        return self._reshaped_initializers

    @property
    def stacktrace_metadata_enabled(self) -> bool:
        return self._stacktrace_metadata_enabled

    @property
    def current_jax_traceback(self) -> Optional[str]:
        return self._current_jax_traceback

    @property
    def current_plugin_identifier(self) -> Optional[str]:
        return self._current_plugin_identifier

    @property
    def current_plugin_line(self) -> Optional[str]:
        return self._current_plugin_line

    def set_current_jax_traceback(self, trace: Optional[str]) -> None:
        if not self._stacktrace_metadata_enabled:
            self._current_jax_traceback = None
            return
        if trace is None:
            self._current_jax_traceback = None
            return
        cleaned = trace.strip()
        self._current_jax_traceback = cleaned if cleaned else None

    def set_current_plugin_identifier(
        self, plugin_id: Optional[str], line: Optional[str] = None
    ) -> None:
        if not self._stacktrace_metadata_enabled:
            self._current_plugin_identifier = None
            self._current_plugin_line = None
            return
        if plugin_id is None:
            self._current_plugin_identifier = None
            self._current_plugin_line = None
            return
        cleaned = plugin_id.strip()
        self._current_plugin_identifier = cleaned if cleaned else None
        line_clean = line.strip() if line and line.strip() else None
        self._current_plugin_line = line_clean

    def set_stacktrace_mode(self, mode: str) -> None:
        if mode not in {"minimal", "full"}:
            mode = "minimal"
        self._stacktrace_detail = mode

    # ---------- naming ----------
    def set_name_scope(self, scope: str) -> None:
        """Put ``scope``, such as ``layers.0``, in front of every new name."""
        self._name_scope = scope

    def fresh_name(self, base: str) -> str:
        """Return an unused name for a value: the scope, ``base`` and a counter."""
        if self._name_scope:
            # A base that contains the name of a value brings the scope of that value.
            base = f"{self._name_scope}/{base.rstrip('/').rsplit('/', 1)[-1]}"
        return self._value_names.fresh(base)

    def fresh_node_name(self, base: str, scope: str | None = None) -> str:
        """Return an unused name for a node in the current or the given scope."""
        scope = self._name_scope if scope is None else scope
        return self._node_names.fresh(f"{scope}/{base}" if scope else base)

    def scoped_name(self, name: str) -> str:
        """Return ``name`` in the current scope, with a counter only if needed."""
        return self.reserve_name(
            f"{self._name_scope}/{name}" if self._name_scope else name
        )

    def reserve_name(self, name: str) -> str:
        """Return ``name`` for a value, with a counter if the graph already uses it."""
        return self._value_names.reserve(name)

    def reserve_node_name(self, name: str) -> str:
        """Return ``name`` for a node, with a counter if the graph already uses it."""
        return self._node_names.reserve(name)

    # ---------- values ----------
    def _make_value(
        self, name: str, shape: Tuple[Any, ...], np_dtype: Optional[np.dtype]
    ) -> ir.Value:
        dtype_enum = numpy_dtype_to_ir(np_dtype)
        return ir.Value(
            name=name,
            shape=ir_shape_from_dims(shape),
            type=ir.TensorType(dtype_enum),
        )

    # public helpers for initializers (used by FunctionPlugin)
    def add_initializer_from_scalar(self, name: str, value: Any) -> ir.Value:
        if name in self.graph.initializers:
            # Enforce duplicate policy: identical → reuse; different → error.
            existing = self.graph.initializers[name]

            arr_existing = const_value_to_numpy(existing)
            arr_new = np.asarray(value)
            if arr_existing is not None:
                if same_payload(arr_existing, arr_new):
                    return existing
                raise ValueError(
                    f"Initializer '{name}' already exists with different data"
                )
            # If we cannot compare payloads, be conservative and reject
            raise ValueError(
                f"Initializer '{name}' already exists and payloads are not comparable"
            )

        arr = np.asarray(value)
        tensor = ir.tensor(arr)
        if self._function_mode:
            v = ir.Value(
                name=name,
                shape=ir.Shape(arr.shape if arr.shape else ()),
                type=ir.TensorType(numpy_dtype_to_ir(arr.dtype)),
                const_value=tensor,
            )
            attributes = [tensor_attr("value", tensor)]
            node = ir.Node(
                op_type="Constant",
                domain="",
                inputs=[],
                outputs=[v],
                attributes=attributes,
            )
            self.add_node_obj(node)
            return v
        v = self._tape_builder.initializer(tensor, name=name)
        return v

    def add_initializer_from_array(self, name: str, array: np.ndarray) -> ir.Value:
        return self.add_initializer_from_scalar(name, np.asarray(array))

    # convenient I64 consts for shape ops
    def const_i64(self, name: str, values: Sequence[int]) -> ir.Value:
        arr: npt.NDArray[np.int64] = np.asarray(values, dtype=np.int64)
        return self.add_initializer_from_array(name, arr)

    # bind graph inputs from specs
    def add_inputs_from_specs(
        self, invars: Sequence[Any], specs: Sequence[Any]
    ) -> None:
        """
        Bind jaxpr invars to graph inputs using the provided input specs.
        """
        for i, (var, spec) in enumerate(zip(invars, specs)):
            if hasattr(spec, "shape"):
                shp = tuple(spec.shape)
                dt = spec.dtype if hasattr(spec, "dtype") else None
            elif isinstance(spec, (tuple, list)):
                shp = tuple(spec)
                dt = None
            else:
                raise TypeError(f"Unsupported spec for graph input: {type(spec)}")
            v = self._make_value(
                name=f"x{i}",
                shape=shp,
                np_dtype=(np.dtype(dt) if dt is not None else None),
            )
            self._var2val[var] = v
            self.inputs.append(v)

    def get_value_for_var(
        self, var: Any, *, name_hint: Optional[str] = None
    ) -> ir.Value:
        """
        Return an ir.Value for a jaxpr var; create it from aval if needed.
        """
        if var in self._var2val:
            return self._var2val[var]
        aval = var.aval if hasattr(var, "aval") else None
        if aval is None:
            raise ValueError(f"Missing aval for var: {var}")
        shp = tuple(aval.shape)
        try:
            np_dt = np.dtype(aval.dtype)
        except Exception:
            np_dt = None
        v = self._make_value(
            name=name_hint or self.fresh_name("v"), shape=shp, np_dtype=np_dt
        )
        self._var2val[var] = v
        return v

    def add_outputs_from_vars(self, outvars: Sequence[Any]) -> None:
        for i, var in enumerate(outvars):
            v = self.get_value_for_var(var, name_hint=f"y{i}")
            self.outputs.append(v)

    # ---------- stacktrace helpers ----------
    def _collect_nodes_from_result(
        self, result: ir.Value | Sequence[ir.Value]
    ) -> list[ir.Node]:
        nodes: list[ir.Node] = []
        seen: set[int] = set()
        values = (result,) if isinstance(result, ir.Value) else result
        for value in values:
            node = value.producer()
            if node is None:
                continue
            node_id = id(node)
            if node_id in seen:
                continue
            seen.add(node_id)
            nodes.append(node)
        return nodes

    def _capture_stack_frames(self) -> list[traceback.FrameSummary]:
        frames: list[traceback.FrameSummary] = list(traceback.extract_stack())
        idx = len(frames)
        while idx > 0:
            frame = frames[idx - 1]
            filename = frame.filename.replace("\\", "/")
            if any(pattern in filename for pattern in _STACKTRACE_IGNORE_PATTERNS):
                idx -= 1
                continue
            break
        return frames[:idx]

    def _format_stacktrace(
        self, frames: Sequence[traceback.FrameSummary]
    ) -> Optional[str]:
        if not frames:
            return None
        formatted: list[str] = []
        for frame in frames:
            filename = frame.filename
            if os.path.isabs(filename):
                try:
                    rel = os.path.relpath(filename, self._stacktrace_rel_base)
                except Exception:
                    rel = filename
            else:
                rel = filename
            rel = rel.replace("\\", "/")
            formatted.append(f"{rel}:{frame.lineno} in {frame.name}")
        return "\n".join(formatted)

    def _parse_callsite_entry(self, entry: str) -> tuple[Optional[str], Optional[str]]:
        candidate = entry.strip()
        if not candidate:
            return None, None
        file_part, sep, remainder = candidate.partition(":")
        if not sep:
            return None, None
        line_token = ""
        func_token = ""
        remainder = remainder.strip()
        if "(" in remainder and remainder.endswith(")"):
            before_paren, _, after_paren = remainder.partition("(")
            line_token = before_paren.strip()
            func_token = after_paren[:-1].strip()
        else:
            line_token = remainder.strip()
        digits = "".join(ch for ch in line_token if ch.isdigit())
        line_clean = digits or line_token or None
        func_clean = func_token or os.path.splitext(os.path.basename(file_part))[0]
        if not func_clean:
            func_clean = os.path.basename(file_part)
        if line_clean:
            display = f"{func_clean}:{line_clean}"
        else:
            display = func_clean
        return display, line_clean

    def _extract_callsite(
        self,
        jax_trace: Optional[str],
        frames: Sequence[traceback.FrameSummary],
    ) -> tuple[Optional[str], Optional[str]]:
        if jax_trace:
            for line in jax_trace.splitlines():
                lowered = line.lower()
                if "site-packages/jax" in lowered or "jax/_src/" in lowered:
                    continue
                display, line_no = self._parse_callsite_entry(line)
                if display:
                    return display, line_no
        for frame in reversed(frames):
            path = frame.filename.replace("\\", "/")
            lowered = path.lower()
            if "/site-packages/jax/" in lowered or "jax/_src/" in lowered:
                continue
            if "/jax2onnx/" in lowered:
                continue
            entry = f"{path}:{frame.lineno} ({frame.name})"
            display, line_no = self._parse_callsite_entry(entry)
            if display:
                return display, line_no
        return None, None

    def _extract_plugin_site(
        self, frames: Sequence[traceback.FrameSummary]
    ) -> tuple[Optional[str], Optional[str]]:
        for frame in reversed(frames):
            path = frame.filename.replace("\\", "/")
            if "/jax2onnx/plugins/" not in path:
                continue
            rel = path.split("/jax2onnx/plugins/")[-1]
            rel = rel.replace(".py", "")
            module = rel.replace("/", ".")
            func = frame.name or "lower"
            return f"{module}.{func}", str(frame.lineno)
        return None, None

    def _maybe_attach_stacktrace_to_nodes(self, nodes: Iterable[ir.Node]) -> None:
        if not self._stacktrace_metadata_enabled:
            return
        nodes_list = list(nodes)
        if not nodes_list:
            return
        frames = self._capture_stack_frames()
        detail = self._stacktrace_detail
        stack_str = self._format_stacktrace(frames) if detail == "full" else None
        jax_trace = self._current_jax_traceback
        callsite, line_no = self._extract_callsite(jax_trace, frames)
        plugin_site_name, plugin_site_line = self._extract_plugin_site(frames)
        plugin_id = self._current_plugin_identifier
        plugin_line = plugin_site_line or self._current_plugin_line or line_no
        plugin_display: Optional[str] = None
        if plugin_id:
            parts = plugin_id.split(".")
            short_plugin = ".".join(parts[-2:]) if len(parts) >= 2 else plugin_id
            if plugin_line:
                plugin_display = f"{short_plugin}:{plugin_line}"
            else:
                plugin_display = short_plugin
        elif plugin_site_name:
            plugin_display = (
                f"{plugin_site_name}:{plugin_site_line}"
                if plugin_site_line
                else plugin_site_name
            )
        if not any([stack_str, jax_trace, callsite, plugin_display]):
            return
        for node in nodes_list:
            metadata = node.metadata_props
            if callsite and metadata.get(JAX_CALLSITE_METADATA_KEY) is None:
                metadata[JAX_CALLSITE_METADATA_KEY] = callsite
            if plugin_display and metadata.get(PLUGIN_METADATA_KEY) is None:
                metadata[PLUGIN_METADATA_KEY] = plugin_display
            if detail == "full":
                if stack_str and STACKTRACE_METADATA_KEY not in metadata:
                    metadata[STACKTRACE_METADATA_KEY] = stack_str
                if jax_trace and JAX_TRACE_METADATA_KEY not in metadata:
                    metadata[JAX_TRACE_METADATA_KEY] = jax_trace

    # ---------- nodes ----------
    def _name_outputs(self, op_type: str, outputs: Sequence[ir.Value]) -> None:
        """Name the outputs without a name. A graph would call them ``val_0``."""
        for value in outputs:
            if value.name is None:
                value.name = self.fresh_name(_output_name(op_type))

    def _record_origin(self, result: ir.Value | Sequence[ir.Value]) -> None:
        self._maybe_attach_stacktrace_to_nodes(self._collect_nodes_from_result(result))

    def op(
        self,
        op_type: str,
        inputs: Sequence[ir.Value | None],
        attributes: Mapping[str, ir.Attr | str | int | float] | None = None,
        *,
        domain: str = "",
        overload: str = "",
        version: int | None = None,
        graph: ir.Graph | None = None,
        name: str | None = None,
        doc_string: str | None = None,
        metadata_props: dict[str, str] | None = None,
        output: ir.Value | None = None,
    ) -> ir.Value:
        """Emit one typed output using the public Tape contract."""
        output = ir.Value() if output is None else output
        self._name_outputs(op_type, [output])
        result = self._tape_builder.op(
            op_type,
            inputs,
            _python_attributes(attributes),
            domain=domain,
            overload=overload,
            version=version,
            graph=graph,
            name=name or self.fresh_node_name(op_type),
            doc_string=doc_string,
            metadata_props=metadata_props,
            output=output,
        )
        self._record_origin(result)
        return result

    def op_multi_out(
        self,
        op_type: str,
        inputs: Sequence[ir.Value | None],
        attributes: Mapping[str, ir.Attr | str | int | float] | None = None,
        *,
        num_outputs: int | None = None,
        outputs: Sequence[ir.Value] | None = None,
        domain: str = "",
        overload: str = "",
        version: int | None = None,
        graph: ir.Graph | None = None,
        name: str | None = None,
        doc_string: str | None = None,
        metadata_props: dict[str, str] | None = None,
    ) -> Sequence[ir.Value]:
        """Emit typed outputs, specifying either their values or their count."""
        if outputs is None and num_outputs is not None:
            outputs, num_outputs = [ir.Value() for _ in range(num_outputs)], None
        if num_outputs is None:
            self._name_outputs(op_type, outputs or ())
        result = self._tape_builder.op_multi_out(
            op_type,
            inputs,
            _python_attributes(attributes),
            num_outputs=num_outputs,
            outputs=outputs,
            domain=domain,
            overload=overload,
            version=version,
            graph=graph,
            name=name or self.fresh_node_name(op_type),
            doc_string=doc_string,
            metadata_props=metadata_props,
        )
        self._record_origin(result)
        return result

    def add_node_obj(self, node: ir.Node) -> None:
        node.name = node.name or self.fresh_node_name(node.op_type)
        self._name_outputs(node.op_type, node.outputs)
        self.nodes.append(node)
        self._maybe_attach_stacktrace_to_nodes([node])

    def add_node(
        self,
        op_type: str,
        inputs: Sequence[ir.Value],
        outputs: Sequence[ir.Value],
        attributes: Mapping[str, Any] | Sequence[ir.Attr] | None = None,
        name: Optional[str] = None,
    ) -> ir.Node:
        if attributes is None:
            attrs: Sequence[ir.Attr] = ()
        elif isinstance(attributes, Mapping):
            attrs = ir.convenience.convert_attributes(_python_attributes(attributes))
        else:
            attrs = list(attributes)
        n = ir.Node(
            op_type=op_type,
            domain="",
            inputs=list(inputs),
            outputs=list(outputs),
            name=name,
            attributes=attrs,
        )
        self.add_node_obj(n)
        return n

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        tape_builder = object.__getattribute__(self, "_tape_builder")
        try:
            attr = object.__getattribute__(tape_builder, name)
        except AttributeError as err:
            try:
                getattr_hook = object.__getattribute__(
                    type(tape_builder), "__getattr__"
                )
            except AttributeError:
                getattr_hook = None
            if getattr_hook is None:
                raise AttributeError(
                    f"{type(self).__name__!r} object has no attribute {name!r}"
                ) from err
            attr = getattr_hook(tape_builder, name)
        if callable(attr):

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                result = attr(*args, **kwargs)
                self._record_origin(result)
                return result

            return _wrapped
        return attr

    # ---------- symbolic dim origin ----------
    def record_symbol_origin(self, sym: str, src_val: ir.Value, axis: int) -> None:
        self._sym_origin[sym] = SymbolicDimOrigin(value=src_val, axis=axis)

    def get_symbolic_dim_origin(self, sym: str) -> Optional[SymbolicDimOrigin]:
        return self._sym_origin.get(sym)

    def to_ir_model(
        self,
        *,
        name: str,
        ir_version: int = 11,
        protective_clone: bool = True,
    ) -> ir.Model:
        graph = (
            self.graph.clone(allow_outer_scope_values=True)
            if protective_clone
            else self.graph
        )
        if name:
            graph.name = name
        return ir.Model(
            graph,
            ir_version=ir_version,
            producer_name="jax2onnx",
            producer_version=_PRODUCER_VERSION,
        )
