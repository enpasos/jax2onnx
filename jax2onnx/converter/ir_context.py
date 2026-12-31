# jax2onnx/converter/ir_context.py

from __future__ import annotations
from typing import (
    Any,
    Sequence,
    Tuple,
    Optional,
    TYPE_CHECKING,
    Iterable,
    Iterator,
    Union,
    Callable,
    cast,
    Final,
    Literal,
)
from typing import overload
from collections.abc import Mapping, MutableSequence
from contextlib import contextmanager
import os
from types import MappingProxyType
import jax
import numpy as np
import onnx_ir as ir
from jax2onnx.ir_utils import (
    ir_shape_from_dims,
    maybe_numpy_dtype,
    numpy_dtype_to_ir,
    same_payload,
    tensor_attr,
)
from .ir_builder import IRBuilder
from .index_calculations import (
    MAX_INDEX_ENTRIES,
    Steps,
    calculate,
    calculate_sizes,
    calculate_steps,
    is_index_calculation,
    steps_of_constant,
)
from .lower_dimexpr import LowerDimExpr
from .name_scopes import NameScope, captured_arrays
from .source_names import SourceNames
from .state_inputs import StateInputs
from .typing_support import ConverterContext, SymbolicDimOrigin
from jax2onnx._compat.jax import Jaxpr, JaxprEqn, Var
from jax2onnx.utils.debug import RecordedPrimitiveCallLog
from jax.extend import core as jcore_ext
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .function_scope import FunctionRegistry


class _InitializerProxy(MutableSequence[ir.Value]):
    """Typed view over builder.initializers that preserves IR builder invariants."""

    def __init__(self, ctx: "IRContext") -> None:
        self._ctx = ctx
        self._storage = ctx.builder.initializers

    def append(self, value: ir.Value) -> None:
        self._ctx._handle_initializer_append(value)

    def extend(self, values: Iterable[ir.Value]) -> None:
        for value in values:
            self.append(value)

    @overload
    def __getitem__(self, index: int) -> ir.Value: ...

    @overload
    def __getitem__(self, index: slice) -> MutableSequence[ir.Value]: ...

    def __getitem__(
        self, index: Union[int, slice]
    ) -> Union[ir.Value, MutableSequence[ir.Value]]:
        return self._storage[index]

    @overload
    def __setitem__(self, index: int, value: ir.Value) -> None: ...

    @overload
    def __setitem__(self, index: slice, value: Iterable[ir.Value]) -> None: ...

    def __setitem__(
        self, index: Union[int, slice], value: Union[ir.Value, Iterable[ir.Value]]
    ) -> None:
        if isinstance(index, slice):
            if not isinstance(value, Iterable):
                raise TypeError("Slice assignment expects an iterable of ir.Value")
            self._storage[index] = list(value)
        else:
            if not isinstance(value, ir.Value):
                raise TypeError("Expected ir.Value for item assignment")
            self._storage[index] = value

    @overload
    def __delitem__(self, index: int) -> None: ...

    @overload
    def __delitem__(self, index: slice) -> None: ...

    def __delitem__(self, index: Union[int, slice]) -> None:
        del self._storage[index]

    def __len__(self) -> int:
        return len(self._storage)

    def insert(self, index: int, value: ir.Value) -> None:
        if index >= len(self._storage):
            self.append(value)
            return
        self._storage.insert(index, value)

    def __iter__(self) -> Iterator[ir.Value]:
        return iter(self._storage)

    def __contains__(self, value: object) -> bool:
        return value in self._storage

    def clear(self) -> None:
        self._storage.clear()

    def pop(self, index: int = -1) -> ir.Value:
        return self._storage.pop(index)

    def __bool__(self) -> bool:
        return bool(self._storage)

    def __repr__(self) -> str:
        return f"_InitializerProxy({self._storage!r})"


# ---- literal + dtype bookkeeping -------------------------------------------------
_LITERAL_TYPES: tuple[type[jcore_ext.Literal], ...] = (jcore_ext.Literal,)


# ---- shape coercion: int stays int; otherwise stringify (safe for onnx_ir) --------
def _to_ir_shape(dims: Sequence[Any]) -> ir.Shape:
    return ir_shape_from_dims(dims)


def _maybe_attr(obj: Any, attr: str) -> Any | None:
    if obj is None:
        return None
    if not hasattr(obj, attr):
        return None
    try:
        return object.__getattribute__(obj, attr)
    except AttributeError:
        return None
    except Exception:
        try:
            return getattr(obj, attr)
        except Exception:
            return None


def _maybe_literal_value(literal: Any) -> Any | None:
    return _maybe_attr(literal, "val")


def _maybe_aval(obj: Any) -> Any | None:
    return _maybe_attr(obj, "aval")


def _maybe_dtype(aval: Any) -> Optional[np.dtype[Any]]:
    return maybe_numpy_dtype(_maybe_attr(aval, "dtype"))


def _maybe_shape(aval: Any) -> Optional[Tuple[Any, ...]]:
    shape_obj = _maybe_attr(aval, "shape")
    if shape_obj is None:
        return None
    try:
        return tuple(shape_obj)
    except TypeError:
        return None


_STACKTRACE_METADATA_ENV: Final[str] = "JAX2ONNX_ENABLE_STACKTRACE_METADATA"


def _tensor_form(dtype: Any, shape: tuple[Any, ...]) -> dict[str, Any]:
    """The type and shape of an array in the model.

    A complex array is a real one whose last axis holds the two parts.
    """
    if np.issubdtype(dtype, np.complexfloating):
        dtype = np.float64 if dtype == np.complex128 else np.float32
        shape = (*shape, 2)
    return {
        "type": ir.TensorType(numpy_dtype_to_ir(dtype)),
        "shape": _to_ir_shape(shape),
    }


class IRContext:
    def __init__(
        self,
        *,
        opset: int,
        normalization_mode: str = "auto",
        input_specs: Sequence[Any] | None = None,
        stacktrace_metadata: Optional[bool] = None,
    ):
        if stacktrace_metadata is None:
            env_flag = os.getenv(_STACKTRACE_METADATA_ENV)
            if env_flag is None:
                stacktrace_metadata = False
            else:
                stacktrace_metadata = env_flag.strip().lower() not in {
                    "0",
                    "false",
                    "no",
                    "",
                }
        self.builder: IRBuilder = IRBuilder(
            opset=opset,
            enable_stacktrace_metadata=bool(stacktrace_metadata),
        )
        self._stacktrace_metadata_enabled: bool = bool(stacktrace_metadata)
        self._normalization_mode = normalization_mode
        if self._stacktrace_metadata_enabled:
            detail_mode = (
                os.getenv("JAX2ONNX_STACKTRACE_DETAIL", "minimal").strip().lower()
            )
            self.builder.set_stacktrace_mode(detail_mode)
        self.builder._function_mode = False
        self.dim_expr_lowerer = LowerDimExpr(self)
        # Back-compat views some plugins touch directly
        self._var2val = self.builder._var2val
        self._initializers = _InitializerProxy(self)
        self._nodes = self.builder.nodes
        self._inputs = self.builder.inputs
        self.record_primitive_calls_file: str | None = None
        # Track where each symbolic dim came from (object if hashable, and always string)
        self._sym_origin: dict[object, SymbolicDimOrigin] = {}
        self._sym_origin_str: dict[str, SymbolicDimOrigin] = {}
        self._name_scope: NameScope = NameScope()
        self._source_names: SourceNames | None = None
        # Path of the module that a function body belongs to; names are relative.
        self._module_path: str = ""
        # Flax does not know the objects around a Linen model, only its parts.
        self._is_linen_module: bool = False
        self._captured_values: dict[str, list[ir.Value]] = {}
        # Paths of the arrays that the exported callable holds.
        self._captured_paths: dict[ir.Value, str] = {}
        self._named_values: set[ir.Value] = set()
        self._function_mode: bool = False
        self._function_registry: Optional["FunctionRegistry"] = None
        self._ir_functions: list[ir.Function] = []
        # Set by FunctionScope while emitting FunctionProto
        self._inside_function_scope: bool = False
        # Function plugin bookkeeping mirrors (always initialised for typed access)
        self._func_name_counters: dict[tuple[str, str, str], int] = {}
        self._dim_counters: dict[str, int] = {}
        self._call_input_param_names: set[str] = set()
        self._call_input_param_literals: dict[str, object] = {}
        self._call_param_value_by_name: dict[str, ir.Value] = {}
        # Root tracing receives declared input_params as Python values. Function
        # retracing uses explicit formals, so its Python kwargs remain static.
        self._promote_call_input_params: bool = True
        self._implicit_capture_parent: IRContext | None = None
        self._external_flag_resolver: Callable[[str], ir.Value] | None = None
        self._state_inputs: StateInputs | None = None
        self._constants: dict[ir.Value, np.ndarray] = {}
        # Integers that are calculated from the sizes of symbolic axes.
        self._sizes: dict[ir.Value, tuple[Any, ...]] = {}
        self._steps: dict[ir.Value, tuple[Steps, ...]] = {}
        # A part of the program can calculate in 64 bits without this mode.
        self._program_x64: bool = bool(jax.config.jax_enable_x64)
        self._current_eqn: JaxprEqn | None = None
        self._primitive_call_records: list[RecordedPrimitiveCallLog] = []
        self._lowering_record_depth: int = 0
        self._lowering_record_owner: ConverterContext = self

    def try_evaluate_const(self, var: Any) -> Optional[NDArray[np.generic]]:
        """The array that ``var`` holds, if it depends on no input of the model."""
        if isinstance(var, _LITERAL_TYPES):
            return cast(NDArray[np.generic], np.asarray(var.val, dtype=var.aval.dtype))
        shape = var.aval.shape
        if all(isinstance(size, int) for size in shape) and 0 in shape:
            # An array without entries is the same for all inputs.
            return cast(NDArray[np.generic], np.zeros(shape, var.aval.dtype))
        value = self.lookup_value_for_var(var)
        return None if value is None else self._constants.get(value)

    def note_index_calculation(self, eqn: JaxprEqn) -> None:
        """Remember the results of ``eqn`` if they depend on no input of the model.

        The nodes of ``eqn`` stay. They disappear from the finished model if only
        operators that know their indices use the results.
        """
        if not is_index_calculation(eqn):
            self._note_size_calculation(eqn)
            return
        operands = []
        for atom in eqn.invars:
            operand = self.try_evaluate_const(atom)
            if operand is None:
                self._note_size_calculation(eqn)
                return
            operands.append(operand)
        for var, result in zip(eqn.outvars, calculate(eqn, operands) or ()):
            value = self.lookup_value_for_var(var)
            if value is not None:
                self._constants[value] = result

    def known_integers(self, var: Any) -> tuple[Any, ...] | None:
        """The entries of ``var``: numbers, or expressions of symbolic sizes.

        ``var`` can also be a value of the graph. The result is None if the entries
        depend on more than the sizes of the inputs.
        """
        if isinstance(var, ir.Value):
            return self._sizes.get(var)
        constant = self.try_evaluate_const(var)
        if constant is None:
            value = self.lookup_value_for_var(var)
            return None if value is None else self._sizes.get(value)
        if constant.dtype.kind not in "biu" or constant.size > MAX_INDEX_ENTRIES:
            return None
        return tuple(constant.reshape(-1).tolist())

    def known_steps(self, var: Any) -> tuple[Steps, ...] | None:
        """How the entries of ``var`` grow, if they do so evenly along an axis.

        The result has one entry for the whole array, or one for each entry of its last
        axis. ``var`` can also be a value of the graph.
        """
        if isinstance(var, _LITERAL_TYPES):
            return None
        value = var if isinstance(var, ir.Value) else self.lookup_value_for_var(var)
        if value is None:
            return None
        constant = self._constants.get(value)
        return (
            self._steps.get(value) if constant is None else steps_of_constant(constant)
        )

    def _note_size_calculation(self, eqn: JaxprEqn) -> None:
        """Remember a result that depends only on the sizes of symbolic axes."""
        sizes = calculate_sizes(eqn, self.known_integers)
        steps = (
            calculate_steps(eqn, self.known_steps, self.known_integers)
            if sizes is None
            else None
        )
        if sizes is None and steps is None:
            return
        value, result = self.lookup_value_for_var(eqn.outvars[0]), eqn.outvars[0].aval
        if value is None:
            return
        if sizes is not None and all(isinstance(size, int) for size in sizes):
            array = np.asarray(sizes, np.int64).astype(result.dtype)
            self._constants[value] = array.reshape(result.shape)
        elif sizes is not None:
            self._sizes[value] = sizes
        elif steps is not None:
            self._steps[value] = steps

    @property
    def opset(self) -> int:
        return self.builder.opset

    @property
    def normalization_mode(self) -> str:
        return self._normalization_mode

    # ------------------------------- Function registry helpers ------------------

    def get_function_registry(self) -> Optional["FunctionRegistry"]:
        return self._function_registry

    def set_function_registry(self, registry: "FunctionRegistry") -> None:
        self._function_registry = registry

    def create_child_context(
        self,
        *,
        scope: Literal["function", "control_flow"],
        prefix: str | None = None,
        implicit_captures: bool = False,
    ) -> IRContext:
        """Create an independent body graph with the parent's conversion settings.

        Function definitions share their registry and name counters across scopes.
        Parameter declarations are copied, while their IR values remain local to
        each graph. Control-flow bodies may capture parent values and therefore
        inherit symbolic origins; functions remap origins onto formal inputs.
        Only If branches enable ``implicit_captures``; Loop state stays explicit.
        Named Python-parameter promotion is inherited by control flow and stops
        at a function boundary, where dynamic kwargs are already real operands.
        """
        child = IRContext(
            opset=self.opset,
            normalization_mode=self.normalization_mode,
            input_specs=[],
            stacktrace_metadata=self.builder.stacktrace_metadata_enabled,
        )
        child.record_primitive_calls_file = self.record_primitive_calls_file
        child._program_x64 = self._program_x64
        child._lowering_record_owner = self._lowering_record_owner
        child._primitive_call_records = (
            self._lowering_record_owner._primitive_call_records
        )
        child._function_mode = True
        child._inside_function_scope = True
        child.builder._function_mode = True
        child._function_registry = self._function_registry
        child._func_name_counters = self._func_name_counters
        child._dim_counters = self._dim_counters
        child._state_inputs = self._state_inputs
        child._source_names = self._source_names
        child._call_input_param_names = set(self._call_input_param_names)
        child._call_input_param_literals = dict(self._call_input_param_literals)
        child._promote_call_input_params = (
            scope == "control_flow" and self._promote_call_input_params
        )

        if scope == "control_flow":
            child._module_path = self._module_path
            child._is_linen_module = self._is_linen_module
            # Local function definitions still belong to the enclosing model.
            child._ir_functions = self._ir_functions
            child._sym_origin = dict(self._sym_origin)
            child._sym_origin_str = dict(self._sym_origin_str)
            if implicit_captures:
                child._implicit_capture_parent = self

        child._name_scope = self._name_scope.function()
        if prefix is not None:
            child._set_name_scope(self._name_scope.body(self.fresh_name(prefix)))
        return child

    # ------------------------------- IR functions bucket ------------------------

    @property
    def ir_functions(self) -> list[ir.Function]:
        return self._ir_functions

    @contextmanager
    def equation_name_scope(self, eqn: JaxprEqn) -> Iterator[None]:
        """Name what a lowering creates after the place of ``eqn`` in the program."""
        previous = self._name_scope
        self._set_name_scope(previous.enter(eqn, self._array_paths(eqn)))
        try:
            yield
        finally:
            self._set_name_scope(previous)

    def _array_paths(self, eqn: JaxprEqn) -> list[str]:
        """Paths of the arrays of the exported callable that ``eqn`` reads."""
        values = [self.lookup_value_for_var(var) for var in eqn.invars]
        paths = [
            *(self._captured_paths.get(value) for value in values if value is not None),
            *(self._source_path(array) for array in captured_arrays(eqn)),
        ]
        return [path for path in paths if path is not None]

    @contextmanager
    def program_name_scope(self, jaxpr: Jaxpr) -> Iterator[None]:
        """Find out which modules the scopes in ``jaxpr`` stand for."""
        previous = self._name_scope
        self._name_scope = previous.with_places(jaxpr.eqns, self._array_paths)
        try:
            yield
        finally:
            self._name_scope = previous

    def _set_name_scope(self, scope: NameScope) -> None:
        self._name_scope = scope
        self.builder.set_name_scope(scope.prefix)

    def fresh_name(self, base: str) -> str:
        """Return an unused name such as ``layers.0/Relu_0`` for the current scope."""
        return self.builder.fresh_name(base)

    def fresh_dim_name(self, base: str) -> str:
        """Return a dimension name that no graph of the model uses.

        Runtimes may assume that dimensions with one name have one size.
        """
        count = self._dim_counters.get(base, 0)
        self._dim_counters[base] = count + 1
        return f"{base}_{count}"

    # ---------- Scope-agnostic external flag as graph input (top) or local value (function)
    def set_external_flag_resolver(
        self, resolver: Callable[[str], ir.Value] | None
    ) -> None:
        """Let a Loop body request an explicit carried input on first use."""
        self._external_flag_resolver = resolver

    def ensure_external_flag(self, name: str, var: object | None) -> ir.Value:
        """Resolve a BOOL[] input, a function formal, or an If-branch capture.

        Function and Loop bodies require explicit local bindings. If branches
        may capture an enclosing flag through a local Identity on first use.
        """
        if self._inside_function_scope:
            if var is None:
                value = self._call_param_value_by_name.get(name)
                if value is not None:
                    return value
                if self._implicit_capture_parent is not None:
                    parent_value = self._implicit_capture_parent.ensure_external_flag(
                        name, None
                    )
                    captured = self._capture_parent_value(parent_value, name_hint=name)
                    self._call_param_value_by_name[name] = captured
                    return captured
                if self._external_flag_resolver is not None:
                    value = self._external_flag_resolver(name)
                    self._call_param_value_by_name[name] = value
                    return value
                raise RuntimeError(
                    f"Call parameter '{name}' does not have a dynamic value in function scope"
                )
            return self.require_value_for_var(var)
        # top-level graph input (reuse if already present)
        for vi in self.builder.inputs:
            if (vi.name or "") == name:
                return vi
        v = ir.Value(
            name=name, type=ir.TensorType(ir.DataType.BOOL), shape=ir.Shape(())
        )
        self.builder.inputs.append(v)
        return v

    def _capture_parent_value(self, value: ir.Value, *, name_hint: str) -> ir.Value:
        """Mirror a lexically resolved parent value into this If branch."""
        captured = ir.Value(
            name=self.fresh_name(name_hint), type=value.type, shape=value.shape
        )
        return self.builder.op("Identity", [value], output=captured)

    def add_node(
        self,
        node: ir.Node,
        inputs: Optional[Sequence[ir.Value]] = None,
        outputs: Optional[Sequence[ir.Value]] = None,
    ) -> ir.Node:
        self.builder.add_node_obj(node)
        return node

    # ---------- initializer management ----------
    def _handle_initializer_append(self, value: ir.Value) -> None:
        if self._inside_function_scope or self._function_mode:
            tensor = value.const_value
            if tensor is None:
                # Fallback: store as initializer to avoid data loss.
                self.builder.initializers.append(value)
                return
            self._materialize_constant_value(value, tensor)
            return
        self.builder.initializers.append(value)

    def _materialize_constant_value(self, value: ir.Value, tensor: Any) -> None:
        attributes = [tensor_attr("value", tensor)]
        node = ir.Node(
            op_type="Constant",
            domain="",
            inputs=[],
            outputs=[value],
            attributes=attributes,
        )
        self.add_node(node)

    def cast_like(
        self, tensor: ir.Value, exemplar: ir.Value, *, name_hint: Optional[str] = None
    ) -> ir.Value:
        """Cast ``tensor`` to the dtype of ``exemplar`` with a consumer-local Cast.

        The dtype of ``exemplar`` must be known. The export never writes
        CastLike: ONNX Runtime before 1.30 aborts while creating a session for a
        CastLike that widens a float16 constant to float32, and it folds the
        equivalent Cast. See "The float16 initializer optimizer before ONNX
        Runtime 1.30" in the dependency guide.
        """
        dtype = exemplar.dtype
        if dtype is None:
            raise NotImplementedError(
                "Cannot cast to the type of a value whose dtype is unknown at "
                f"export time (value {exemplar.name!r})."
            )
        out = ir.Value(
            name=self.fresh_name(name_hint or f"{tensor.name}_cast"),
            type=exemplar.type,
            shape=tensor.shape,
        )
        self.add_node(
            ir.Node(
                op_type="Cast",
                domain="",
                inputs=[tensor],
                outputs=[out],
                attributes=[ir.AttrInt64("to", int(dtype.value))],
            )
        )
        return out

    def bind_const_for_var(
        self, var: Any, np_array: np.ndarray, *, name: str | None = None
    ) -> ir.Value:
        """Bind ``var`` to a constant; ``name`` is its exact name in the model."""
        array = (
            np.asarray(np_array) if not isinstance(np_array, np.ndarray) else np_array
        )
        aval = _maybe_aval(var)
        # Plugin-created local constants use their explicitly typed payload.
        aval_dtype = array.dtype
        if aval is not None:
            traced_dtype = _maybe_dtype(aval)
            if traced_dtype is None:
                raise TypeError("Constant has no traced dtype")
            aval_dtype = traced_dtype
        if array.dtype != aval_dtype:
            array = array.astype(aval_dtype)
        payload = array
        payload_dtype = numpy_dtype_to_ir(array.dtype)
        if payload_dtype in (ir.DataType.COMPLEX64, ir.DataType.COMPLEX128):
            # Keep source-level evaluation complex, but store the packed IR
            # representation from creation. A copy/view preserves component bits
            # for scalars and noncontiguous arrays without aliasing the folder.
            payload = (
                np.array(array, copy=True, order="C")
                .reshape(-1)
                .view(array.real.dtype)
                .reshape(array.shape + (2,))
            )
            payload_dtype = numpy_dtype_to_ir(payload.dtype)
        tensor = ir.tensor(payload)
        value = ir.Value(
            name=name or self.fresh_name("const"),
            type=ir.TensorType(payload_dtype),
            shape=_to_ir_shape(payload.shape),
            const_value=tensor,
        )

        if self._function_mode:
            self.add_node(
                ir.Node(
                    op_type="Constant",
                    domain="",
                    inputs=[],
                    outputs=[value],
                    attributes=[tensor_attr("value", tensor)],
                )
            )
        else:
            self.builder.initializers.append(value)

        self._constants[value] = array
        try:
            self.builder._var2val[var] = value
        except TypeError:
            pass
        return value

    def bind_captured_arrays(
        self, variables: Iterable[Any], arrays: Iterable[object]
    ) -> None:
        """Bind the constants a traced JAXPR captured in this scope.

        Every scope binds its captures here, so an array declared through
        ``to_onnx(state=...)`` cannot enter the graph as a constant unnoticed.
        An array of the exported callable keeps its path there as its name. It
        is stored once, even if several JAXPRs in this scope captured it.
        """
        for var, array in zip(variables, arrays):
            if self._state_inputs is not None:
                self._state_inputs.reject_captured(array)
            payload = np.asarray(array)
            # JAX 0.8 captures a NumPy array in an object of its own.
            path = self._source_path(array if isinstance(array, jax.Array) else payload)
            if path is None:
                self.bind_const_for_var(var, payload)
                continue
            # Different arrays can have the same path, for example global variables
            # of two files.
            stored = self._captured_values.setdefault(path, [])
            known = [value for value in stored if self._holds(value, payload)]
            if known:
                self.bind_value_for_var(var, known[0])
                continue
            value = self.bind_const_for_var(
                var, payload, name=self.builder.reserve_name(path)
            )
            stored.append(value)
            self._captured_paths[value] = path

    def locate_state(
        self, inputs: Sequence[Var], carried: Mapping[Var, str] = MappingProxyType({})
    ) -> None:
        """Keep the paths of the arrays of the exported callable that are inputs.

        These are the declared state among ``inputs``, and the ``carried`` state.
        """
        paths: dict[Var, str | None] = {**carried}
        if self._state_inputs is not None:
            declared = self._state_inputs.arrays(inputs)
            paths.update((var, self._source_path(array)) for var, array in declared)
        for var, path in paths.items():
            value = self.lookup_value_for_var(var)
            if value is not None and path is not None:
                self._captured_paths[value] = path

    def _holds(self, value: ir.Value, payload: np.ndarray) -> bool:
        array = self._constants.get(value)
        return array is not None and same_payload(array, payload)

    def captured_indices(
        self, indices: np.ndarray, types: tuple[type[np.integer[Any]], ...]
    ) -> ir.Value | None:
        """The named array of the exported callable that holds ``indices``, if any.

        ``types`` are the types that the operator accepts.
        """
        for value in self._captured_paths:
            array = self._constants.get(value)
            if (
                array is not None
                and array.dtype in types
                and array.shape == indices.shape
                and np.array_equal(array, indices)
            ):
                return value
        return None

    def name_value(self, value: ir.Value, name: str) -> ir.Value:
        """Give ``value`` a name that the JAX program chose, in the current scope.

        An input, a constant and a value that was named before keep their names;
        the result is then a new value.
        """
        name = self.builder.scoped_name(name)
        if (
            value.producer() is None
            or value.const_value is not None
            or value in self._named_values
        ):
            value = self.builder.op(
                "Identity",
                [value],
                output=ir.Value(name=name, type=value.type, shape=value.shape),
            )
        else:
            value.name = name
        self._named_values.add(value)
        return value

    def derived_name(self, source: ir.Value, kind: str, change: str) -> str:
        """Name a constant that a lowering computes from the constant ``source``.

        An array of the exported callable passes on its name, for example to
        ``dense.kernel_2d``. For other constants, ``kind`` takes its place.
        """
        if source in self._captured_paths:
            return self.builder.reserve_name(f"{source.name}_{change}")
        return self.fresh_name(f"{kind}_{change}")

    def name_capture(
        self, value: ir.Value, outer: ir.Value, parent: ConverterContext
    ) -> None:
        """Name ``value`` after the value of the enclosing graph that it repeats."""
        value.name = self.builder.scoped_name(
            (outer.name or "capture").rpartition("/")[2]
        )
        path = parent._captured_paths.get(outer)
        if path is not None:
            self._captured_paths[value] = path

    def enter_module(self, path: str | None, scopes: tuple[str, ...]) -> None:
        """Name the parts of this graph relative to the module at ``path``.

        Flax Linen modules enter ``scopes`` in the graph, which add nothing here.
        """
        self._module_path = path or self._module_path
        self._is_linen_module = bool(scopes)
        known = self._name_scope.model
        if not set(scopes) <= set(known):
            self._name_scope = NameScope(model=(*scopes, *known))

    def path_of_copy(self, eqn: JaxprEqn) -> str | None:
        """Path of the module that ``eqn`` calls if a transformation copied it."""
        return self._name_scope.path_of_copy(eqn)

    def call_name(
        self, path: str | None, scopes: tuple[str, ...], function: str
    ) -> str:
        """Unique name for a call of the module or function at ``path``.

        A Flax Linen module enters ``scopes`` itself. Without a name of its own, the
        call has the name of ``function``.
        """
        scope = self._name_scope
        module = scope.inside(scopes)
        if path is not None and not (scopes and module.is_model):
            if not scopes:
                module = scope.call(self._relative_path(path))
            return self.builder.reserve_node_name(module.prefix)
        if scope.parts[-1:] == (function,):  # A method or a function under jax.jit.
            return self.builder.reserve_node_name(scope.prefix)
        around = module if module.is_model else scope
        return self.builder.fresh_node_name(function, around.prefix)

    def _source_path(self, value: object) -> str | None:
        """Path of an array, relative to the module of this function."""
        path = None if self._source_names is None else self._source_names.name(value)
        return None if path is None else self._relative_path(path)

    def _relative_path(self, path: str) -> str:
        if not self._module_path:
            return path
        start = f"{self._module_path}."
        if self._is_linen_module and not path.startswith(start):
            # The path of a Linen variable can start with the name of a dictionary.
            path = path[path.find(f".{start}") + 1 :]
        return path.removeprefix(start)

    # Bind an existing IR Value to a JAX var (no new Value created).
    # Used by FunctionPlugin to tie function-scope inputs to inner jaxpr invars.
    def bind_value_for_var(self, var: object, value: ir.Value) -> None:
        try:
            self.builder._var2val[var] = value
        except TypeError:
            # Some JAX Literal objects are unhashable; skip caching in that case.
            pass

        self.record_var_symbolic_dim_origins(var, value)

    def bind_value_for_var_without_origins(self, var: object, value: ir.Value) -> None:
        try:
            self.builder._var2val[var] = value
        except TypeError:
            pass

    def record_symbolic_dim_origin(
        self, dim: object, value: ir.Value, axis: int
    ) -> None:
        if isinstance(dim, (int, np.integer)):
            return
        origin = SymbolicDimOrigin(value=value, axis=axis)
        try:
            self._sym_origin[dim] = origin
        except TypeError:
            pass
        self._sym_origin_str[str(dim)] = origin

        record_symbol_origin = getattr(self.builder, "record_symbol_origin", None)
        if callable(record_symbol_origin):
            try:
                record_symbol_origin(str(dim), value, axis)
            except Exception:
                pass

    def record_symbolic_dim_origins(
        self,
        dims: Sequence[Any],
        value: ir.Value,
        *,
        axes: Sequence[int] | None = None,
    ) -> None:
        dims_tuple = tuple(dims)
        axes_tuple = (
            tuple(range(len(dims_tuple)))
            if axes is None
            else tuple(int(ax) for ax in axes)
        )
        if len(dims_tuple) != len(axes_tuple):
            raise ValueError("dims and axes must have the same length")
        for dim, axis in zip(dims_tuple, axes_tuple):
            self.record_symbolic_dim_origin(dim, value, axis)

    def record_var_symbolic_dim_origins(self, var: object, value: ir.Value) -> None:
        aval = _maybe_aval(var)
        shp = _maybe_shape(aval)
        if shp is None:
            return
        self.record_symbolic_dim_origins(shp, value)

    def add_graph_input_value(self, value: ir.Value) -> ir.Value:
        self.builder.inputs.append(value)
        return value

    def add_graph_output_value(self, value: ir.Value) -> ir.Value:
        self.builder.outputs.append(value)
        return value

    def add_input_for_invar(self, var: Any, index: int) -> ir.Value:
        aval = _maybe_aval(var)
        if aval is None:
            raise TypeError("Expected var with 'aval' attribute")
        shp = _maybe_shape(aval)
        if shp is None:
            raise TypeError("Aval missing shape")
        aval_dtype = _maybe_dtype(aval)
        if aval_dtype is None:
            raise TypeError("Aval missing dtype")
        val = ir.Value(name=f"in_{index}", **_tensor_form(aval_dtype, shp))
        self.builder._var2val[var] = val
        self.add_graph_input_value(val)
        self.record_symbolic_dim_origins(shp, val)
        return val

    def get_symbolic_dim_origin(self, dim: object) -> Optional[SymbolicDimOrigin]:
        if dim in self._sym_origin:
            return self._sym_origin[dim]
        return self._sym_origin_str.get(str(dim))

    def symbolic_dim_origins(self) -> Mapping[str, SymbolicDimOrigin]:
        """All sizes that an axis of a value has, such as ``B`` or ``4*H``."""
        return self._sym_origin_str

    def _bind_literal_value_for_var(
        self,
        var: Any,
    ) -> ir.Value:
        literal_val = _maybe_literal_value(var)
        if literal_val is None:
            raise TypeError("Literal missing value")
        aval = _maybe_aval(var)
        literal_dtype = _maybe_dtype(aval)
        if literal_dtype is None:
            raise TypeError("Literal has no traced dtype")
        arr = np.asarray(literal_val, dtype=literal_dtype)
        return self.bind_const_for_var(var, arr)

    def lookup_value_for_var(self, var: object) -> ir.Value | None:
        """Look up a variable binding; literal values are materialized separately."""
        if isinstance(var, _LITERAL_TYPES):
            return None
        return self.builder._var2val.get(var)

    def require_value_for_var(
        self,
        var: Any,
    ) -> ir.Value:
        """Require a variable binding, resolving lexical captures in If branches.

        Captures retain JAX variable identity and become local IR values. Function
        and Loop scopes have no implicit parent; their inputs must be explicit.
        JAX literals are materialized as constants in the current scope.
        """
        if isinstance(var, _LITERAL_TYPES):
            return self._bind_literal_value_for_var(var)
        value = self.lookup_value_for_var(var)
        if value is not None:
            return value
        if self._implicit_capture_parent is not None:
            parent_value = self._implicit_capture_parent.require_value_for_var(var)
            captured = self._capture_parent_value(parent_value, name_hint="capture")
            self.name_capture(captured, parent_value, self._implicit_capture_parent)
            self.bind_value_for_var(var, captured)
            return captured
        raise KeyError(f"No IR value is bound for JAX var {var!r}")

    def allocate_value_for_var(
        self,
        var: Any,
        *,
        name_hint: Optional[str] = None,
    ) -> ir.Value:
        """Allocate a writable output, reusing only an unproduced placeholder.

        Replacing an existing result preserves its metadata and leaves the old
        graph value intact. Inputs and constants are never reused as outputs.
        """
        if isinstance(var, _LITERAL_TYPES):
            return self._bind_literal_value_for_var(var)
        value = self.lookup_value_for_var(var)
        if value is not None:
            if (
                value.producer() is None
                and not value.is_graph_input()
                and not value.is_initializer()
                and value.const_value is None
            ):
                return value
            output_name = name_hint or self.fresh_name("out")
            if output_name == value.name:
                output_name = self.fresh_name(output_name)
            output = ir.Value(name=output_name, type=value.type, shape=value.shape)
            self.bind_value_for_var(var, output)
            return output

        aval = _maybe_aval(var)
        if aval is None:
            raise TypeError(f"Unsupported var type: {type(var)}")
        aval_dtype = _maybe_dtype(aval)
        if aval_dtype is None:
            raise TypeError("Aval missing dtype")
        shape_tuple = _maybe_shape(aval)
        if shape_tuple is None:
            raise TypeError("Aval missing shape")
        v = ir.Value(
            name=name_hint or self.fresh_name("out"),
            **_tensor_form(aval_dtype, shape_tuple),
        )
        self.builder._var2val[var] = v
        return v

    def get_value_for_var(
        self,
        var: Any,
        *,
        name_hint: Optional[str] = None,
    ) -> ir.Value:
        """Compatibility convenience that reuses or allocates a value.

        New lowerings should require inputs and allocate outputs explicitly.
        """
        value = self.lookup_value_for_var(var)
        if value is not None:
            return value
        return self.allocate_value_for_var(
            var,
            name_hint=name_hint,
        )

    def add_outputs_from_vars(self, outvars: Sequence[Any]) -> None:
        for var in outvars:
            v = self.require_value_for_var(var)
            aval = _maybe_aval(var)
            np_dtype = _maybe_dtype(aval)
            if np_dtype is None:
                raise TypeError("Output has no traced dtype")
            source_enum = numpy_dtype_to_ir(np_dtype)
            if np.issubdtype(np_dtype, np.complexfloating):
                base_np_dtype = np.float64 if np_dtype == np.complex128 else np.float32
                target_enum = numpy_dtype_to_ir(base_np_dtype)
                dims = list(_maybe_shape(aval) or ())
                dims.append(2)
                v.type = ir.TensorType(target_enum)
                v.shape = _to_ir_shape(tuple(dims))
                self.builder.outputs.append(v)
                continue
            target_enum = source_enum
            current_type = v.type
            current_enum = (
                current_type.dtype if isinstance(current_type, ir.TensorType) else None
            )
            if target_enum != current_enum:
                raise TypeError(
                    f"Lowered output dtype {current_enum} disagrees with source {target_enum}"
                )
            self.builder.outputs.append(v)

    # Convenience: make sure the model declares an opset import for a domain
    def ensure_opset_import(self, domain: str, version: int = 1) -> None:
        if hasattr(self.builder, "ensure_opset_import"):
            self.builder.ensure_opset_import(domain, version)
        elif hasattr(self.builder, "add_opset_import"):
            self.builder.add_opset_import(domain, version)

    def to_model_proto(
        self,
        *,
        name: str,
        ir_version: int = 10,
        protective_clone: bool = True,
    ) -> ir.Model:
        return self.builder.to_ir_model(
            name=name,
            ir_version=ir_version,
            protective_clone=protective_clone,
        )


EMPTY_SHAPE: Tuple[Any, ...] = ()
