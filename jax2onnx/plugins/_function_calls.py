# jax2onnx/plugins/_function_calls.py

"""Record the calls of ``@onnx_function`` targets.

A call is traced at the moment when it happens, and the lowering uses this
recording. So the function sees the weights, settings and Python values of that
moment, as it does in JAX. The recording is a JAXPR. Its operands are

* the arrays among the arguments, also those inside lists and dictionaries,
* traced arrays that the function takes from its surroundings, for example a
  weight that the exported program calculated, and
* the flags of the exported program that the call receives.

All other arguments keep their Python values, and modules stay what they are.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
import inspect
from typing import Any, Final, TypeVar
import weakref

import jax
from jax.tree_util import DictKey, PyTreeDef, keystr, tree_flatten_with_path
import numpy as np

from jax2onnx._compat.jax import (
    ClosedJaxpr,
    DropVar,
    Jaxpr,
    JaxprEqn,
    Literal,
    ShapedArray,
    Tracer,
    bodies,
    explicit_x64_dtypes,
    fresh_var_like,
    is_mapped,
    jaxpr_as_fun,
    live_equations,
    outside_named_scopes,
)
from jax2onnx.converter.faithfulness import UnfaithfulExportError
from jax2onnx.converter.interface_names import default_output_names
from jax2onnx.converter.name_scopes import inside_module, linen_scopes, module_path
from jax2onnx.converter.pytree_io import leaves_with_paths, path_name, unique_names
from jax2onnx.converter.source_names import SourceNames
from jax2onnx.ir_utils import holds_numbers, same_payload
from jax2onnx.plugins._module_state import (
    CallState,
    is_watched,
    name_in_errors,
    trace_call_state,
)
from jax2onnx.plugins._optional_libraries import is_usable
from jax2onnx.plugins._runtime_flags import runtime_flag_scope, runtime_flags


_Structure = TypeVar("_Structure")


@dataclass(frozen=True)
class TraceContext:
    """The precision settings of JAX at the place of a call."""

    x64: bool
    matmul_precision: str | None
    explicit_x64: str
    dtype_promotion: str

    @classmethod
    def current(cls) -> TraceContext:
        return cls(
            bool(jax.config.jax_enable_x64),
            jax.config.jax_default_matmul_precision,
            jax.config.jax_explicit_x64_dtypes.name.lower(),
            str(jax.config.jax_numpy_dtype_promotion),
        )

    @contextmanager
    def restored(self) -> Iterator[None]:
        with (
            jax.enable_x64(self.x64),
            jax.default_matmul_precision(self.matmul_precision),
            explicit_x64_dtypes(self.explicit_x64),
            jax.numpy_dtype_promotion(self.dtype_promotion),
        ):
            yield


_DOUBLE_PRECISION: Final[frozenset[np.dtype[Any]]] = frozenset(
    map(np.dtype, (np.float64, np.int64, np.uint64, np.complex128))
)


def _has_double_precision(jaxpr: Jaxpr) -> bool:
    atoms = [*jaxpr.constvars, *jaxpr.invars, *jaxpr.outvars]
    for equation in jaxpr.eqns:
        atoms += [*equation.invars, *equation.outvars]
    return any(
        getattr(atom.aval, "dtype", None) in _DOUBLE_PRECISION for atom in atoms
    ) or any(
        _has_double_precision(body)
        for equation in jaxpr.eqns
        for body, _ in bodies(equation)
    )


def _recorded_types_kept(jaxpr: Jaxpr) -> AbstractContextManager[None]:
    """Let JAX not narrow the types in ``jaxpr``, which are final.

    Otherwise, the setting stays the one of the program. Its derivative rules run here,
    and with double precision they would create other types.
    """
    return jax.enable_x64(True) if _has_double_precision(jaxpr) else nullcontext()


@dataclass(frozen=True)
class _Operand:
    """Place of an array among the arguments of a call."""

    index: int


@dataclass(frozen=True)
class FunctionSettings:
    """What ``@onnx_function`` makes of a class or function."""

    qualified_name: str  # of the class or function in Python
    name: str
    namespace: str
    unique: bool


@dataclass(frozen=True, eq=False)
class FunctionCall:
    """One call. As a parameter of a primitive, it is only equal to itself."""

    settings: FunctionSettings
    owner: object  # stands for the module that is called, or for the function
    is_module: bool
    path: str | None  # of the owner in the exported callable
    scopes: tuple[str, ...]  # that the owner enters, if it is a Flax Linen module
    names: tuple[str, ...]  # one for each operand
    arguments: int  # number of operands from the arguments, which come first
    flags: tuple[str, ...]  # the last operands, which are inputs of the model
    result_names: tuple[str, ...]
    returned: int  # number of returned arrays; new module state follows them
    body: ClosedJaxpr
    context: TraceContext

    def __call__(self, *operands: Any) -> Sequence[Any]:
        """Compute the recorded operations with other values, as JAX does for jit."""
        with _recorded_types_kept(self.body.jaxpr):
            results: Sequence[Any] = jaxpr_as_fun(self.body)(*operands)
        return results

    @property
    def module_path(self) -> str | None:
        """Path of the module that is called."""
        return self.path if self.is_module else None

    @property
    def weights(self) -> dict[int, str]:
        """Paths, inside the called module, of the operands that are its weights."""
        if not self.is_module:
            return {}
        end = len(self.names) - len(self.flags)
        return dict(enumerate(self.names[self.arguments : end], self.arguments))

    @property
    def results(self) -> list[ShapedArray]:
        return [variable.aval for variable in self.body.jaxpr.outvars]


def _identity(owner: object) -> object:
    """An object that is the same one for each call of ``owner``.

    It does not keep a module alive: Flax Linen uses the copy of a module that was
    passed to another one again as long as the copy exists.
    """
    try:
        return weakref.ref(owner)
    except TypeError:  # An object of a class with slots, for example.
        return owner


def is_module(value: object) -> bool:
    """Whether a function reads the arrays in ``value`` as its own weights."""
    if is_usable("flax"):
        from flax import linen, nnx

        if isinstance(value, (nnx.Pytree, nnx.Variable, linen.Module)):
            return True
    if is_usable("equinox"):
        import equinox

        return isinstance(value, equinox.Module)
    return False


def _is_array(value: object) -> bool:
    """Whether JAX can compute with ``value`` as an array."""
    if isinstance(value, (np.ndarray, np.generic)):
        return holds_numbers(value)
    return isinstance(value, jax.Array)


def _map_leaves(
    function: Callable[[tuple[Any, ...], Any], Any],
    value: Any,
    path: tuple[Any, ...] = (),
) -> Any:
    """Like ``jax.tree.map_with_path``, but a dictionary keeps its order.

    Modules count as leaves, so they stay the objects that they are.
    """
    if type(value) is dict:
        return {
            key: _map_leaves(function, part, (*path, DictKey(key)))
            for key, part in value.items()
        }
    if is_module(value):
        return function(path, value)
    entries, treedef = tree_flatten_with_path(
        value, is_leaf=lambda part: part is not value
    )
    if jax.tree_util.treedef_is_leaf(treedef):
        return function(path, value)
    return jax.tree.unflatten(
        treedef,
        [_map_leaves(function, part, (*path, *rest)) for rest, part in entries],
    )


@dataclass(frozen=True)
class _NewModule:
    """A module or variable that a call created, with places for its arrays."""

    treedef: PyTreeDef
    parts: list[Any]


def _insert(structure: _Structure, values: Sequence[Any]) -> _Structure:
    """Put ``values`` into their places."""

    def fill(_: tuple[Any, ...], leaf: Any) -> Any:
        if isinstance(leaf, _NewModule):
            parts = [fill((), part) for part in leaf.parts]
            return jax.tree.unflatten(leaf.treedef, parts)
        return values[leaf.index] if isinstance(leaf, _Operand) else leaf

    result: _Structure = _map_leaves(fill, structure)
    return result


def _split_arguments(
    function: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[tuple[Any, ...], dict[str, Any]], list[Any], list[str]]:
    """Replace the arrays among the arguments by their places; also name them."""
    operands: list[Any] = []
    names: list[str] = []

    def split(name: str, argument: Any, is_operand: Callable[[Any], bool]) -> Any:
        def place(path: tuple[Any, ...], leaf: Any) -> Any:
            if not is_operand(leaf):
                return leaf
            operands.append(leaf)
            rest = path_name(path)
            names.append(f"{name}.{rest}" if rest else name)
            return _Operand(len(operands) - 1)

        return _map_leaves(place, argument)

    # A NumPy array that is passed by keyword is a setting, like a Python number.
    positional = tuple(
        split(name, argument, _is_array)
        for name, argument in zip(_positional_names(function, len(args)), args)
    )
    keywords = {
        name: split(name, argument, lambda leaf: isinstance(leaf, jax.Array))
        for name, argument in kwargs.items()
    }
    return (positional, keywords), operands, names


def _containers(value: Any) -> list[tuple[Any, dict[Any, Any]]]:
    """The containers in ``value`` that can change, each with its parts."""
    found: dict[int, tuple[Any, dict[Any, Any]]] = {}
    pending = [value]
    while pending:
        value = pending.pop()
        if id(value) in found or is_module(value):
            continue  # For example a node of a tree that also knows its parent.
        if isinstance(value, dict):
            parts = dict(value)
        elif isinstance(value, (list, tuple)):
            parts = dict(enumerate(value))
        elif jax.tree_util.treedef_is_leaf(jax.tree.structure(value)):
            continue
        else:
            parts = dict(getattr(value, "__dict__", {}))
        if not isinstance(value, tuple):
            found[id(value)] = value, parts
        pending.extend(parts.values())
    return list(found.values())


def _is_changed(container: Any, parts: dict[Any, Any]) -> bool:
    if isinstance(container, dict):
        now = container
    elif isinstance(container, list):
        now = dict(enumerate(container))
    else:
        # Other values of an object do not count, for example its stored hash.
        parts = {k: part for k, part in parts.items() if not k.startswith("_")}
        now = {name: getattr(container, name, None) for name in parts}
    return now.keys() != parts.keys() or any(
        now[key] is not part for key, part in parts.items()
    )


@contextmanager
def _unchanged(function: str, arguments: Mapping[str, Any]) -> Iterator[None]:
    """Raise an error if a call changes an argument in place.

    The call receives a copy that contains the arrays of its own trace, so the calling
    program would not see the change. Modules are not copied.
    """
    before = {name: _containers(value) for name, value in arguments.items()}
    yield
    for name, containers in before.items():
        if any(_is_changed(*container) for container in containers):
            raise UnfaithfulExportError(
                f"The ONNX function '{function}'",
                f"it changes its argument '{name}' in place. The program that calls it "
                "would not see the change.",
                [
                    "return the new content, and use it after the call",
                    "change a copy, if the program does not need the new content",
                ],
            )


def _received_flags(
    function: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, bool]:
    """The flags of the model among the arguments, also those with a default value.

    The arguments contain only the value of a flag. One with another value, such as
    that of a dropout which is always active, is not the flag.
    """
    values = kwargs
    if runtime_flags():
        try:
            bound = inspect.signature(function).bind(*args, **kwargs)
        except (TypeError, ValueError):
            pass
        else:
            bound.apply_defaults()
            values = {**bound.arguments, **kwargs}
    return {
        name: flag
        for name, flag in runtime_flags().items()
        if isinstance(value := values.get(name), (bool, np.bool_)) and value == flag
    }


def _with_flag_operands(
    function: Callable[..., Any],
    arguments: tuple[tuple[Any, ...], dict[str, Any]],
    flags: Mapping[str, bool],
    first: int,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Replace ``flags`` by the places of operands, beginning with ``first``."""
    args, kwargs = arguments
    places: dict[str, Any] = {
        name: _Operand(first + index) for index, name in enumerate(flags)
    }
    names = _positional_names(function, len(args))
    args = tuple(places.pop(name, value) for name, value in zip(names, args))
    return args, {**kwargs, **places}


def _positional_names(function: Callable[..., object], count: int) -> list[str]:
    """Names of the first ``count`` positional parameters of ``function``."""
    try:
        parameters = list(inspect.signature(function).parameters.values())
    except (TypeError, ValueError):
        parameters = []
    names: list[str] = []
    for index in range(count):
        position = min(index, len(parameters) - 1)
        parameter = parameters[position] if parameters else None
        if parameter is None or parameter.kind is inspect.Parameter.KEYWORD_ONLY:
            names.append(f"in_{index}")
        elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            names.append(f"{parameter.name}_{index - position}")
        else:
            names.append(parameter.name)
    return names


def _specification(value: Any) -> jax.ShapeDtypeStruct:
    if isinstance(value, bool):  # a flag
        return jax.ShapeDtypeStruct((), np.bool_)
    aval = getattr(value, "aval", None)
    if aval is not None:
        return jax.ShapeDtypeStruct(aval.shape, aval.dtype, weak_type=aval.weak_type)
    return jax.ShapeDtypeStruct(value.shape, jax.dtypes.canonicalize_dtype(value.dtype))


@dataclass(frozen=True)
class CallResult:
    """What a call returned: a structure of arrays and other Python values."""

    structure: Any
    names: tuple[str, ...]  # one for each array

    @classmethod
    def split(
        cls, result: Any, flags: Mapping[int, bool]
    ) -> tuple[CallResult, list[Any]]:
        """Replace the arrays in ``result`` by their places.

        A flag of the model stays a Python value; ``flags`` has the identity of its
        array in the trace.
        """
        paths = [path for path, _ in leaves_with_paths(result)]
        names = dict(zip(map(keystr, paths), default_output_names(result)))
        arrays: list[Any] = []
        used: list[str] = []

        def split_module(path: tuple[Any, ...], module: Any) -> Any:
            parts = leaves_with_paths(module, is_leaf=is_watched)
            if not any(isinstance(part, Tracer) for _, part in parts):
                return module
            return _NewModule(
                jax.tree.structure(module, is_leaf=is_watched),
                [
                    place((*path, *rest), part) if isinstance(part, Tracer) else part
                    for rest, part in parts
                ],
            )

        def place(path: tuple[Any, ...], leaf: Any) -> Any:
            if is_module(leaf):
                return split_module(path, leaf)
            if id(leaf) in flags:
                return flags[id(leaf)]
            if not _is_array(leaf):
                return leaf
            arrays.append(leaf)
            used.append(names.get(keystr(path), f"out_{len(used)}"))
            return _Operand(len(arrays) - 1)

        return cls(_map_leaves(place, result), tuple(used)), arrays

    def restore(self, arrays: Sequence[Any]) -> Any:
        return _insert(self.structure, arrays)


def _trace(
    settings: FunctionSettings,
    function: Callable[..., Any],
    place: str | None,
    arguments: tuple[tuple[Any, ...], dict[str, Any]],
    specs: Sequence[jax.ShapeDtypeStruct],
    flags: Mapping[str, bool],
    context: TraceContext,
) -> tuple[ClosedJaxpr, CallState, CallResult]:
    """Trace a call; also describe what it changed and what it returned.

    The last ones of ``specs`` belong to ``flags``.
    """
    returned: list[CallResult] = []
    first = len(specs) - len(flags)

    def call(*values: Any) -> list[Any]:
        known = dict(zip(map(id, values[first:]), flags.values()))
        with context.restored():
            args, kwargs = _insert(arguments, values)
            named = dict(zip(_positional_names(function, len(args)), args))
            with _unchanged(settings.name, {**named, **kwargs}):
                result = function(*args, **kwargs)
            result, arrays = CallResult.split(result, known)
        returned[:] = [result]
        return arrays

    # The operands are the arrays in the arguments, so they need other names.
    setattr(call, "__signature__", inspect.signature(call))
    name_in_errors(call, function)
    # A function inside this one receives the flags that this one passes on.
    with inside_module(place), outside_named_scopes(), runtime_flag_scope({}):
        body, state = trace_call_state(
            call,
            partial(function, *arguments[0], **arguments[1]),
            *specs,
            flags=len(flags),
        )
    return body, state, returned[0]


def _with_operands(
    closed: ClosedJaxpr, taken: Sequence[Any], before: int
) -> ClosedJaxpr:
    """Turn the constants ``taken`` into operands behind the first ``before``."""
    if not taken:
        return closed
    jaxpr = closed.jaxpr
    variables = {id(value): var for var, value in zip(jaxpr.constvars, closed.consts)}
    known = {id(value) for value in taken}
    remaining = [
        (variable, value)
        for variable, value in zip(jaxpr.constvars, closed.consts)
        if id(value) not in known
    ]
    if any(isinstance(value, Tracer) for _, value in remaining):
        raise RuntimeError("[onnx_function] The function now reads another array")
    operands = [
        variables.get(id(value)) or fresh_var_like(_Typed(value.aval))
        for value in taken
    ]
    jaxpr = jaxpr.replace(
        constvars=[variable for variable, _ in remaining],
        invars=[*jaxpr.invars[:before], *operands, *jaxpr.invars[before:]],
    )
    return ClosedJaxpr(jaxpr, [value for _, value in remaining])


@dataclass(frozen=True)
class _Typed:
    aval: Any


def record_call(
    settings: FunctionSettings,
    function: Callable[..., Any],
    owner: object,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[FunctionCall, list[Any], Callable[[Sequence[Any]], Any]]:
    """Trace a call.

    Return it with its operands, and a function that takes the results of the
    recorded operations and does the rest of the call.
    """
    record = partial(_record_call, settings, function, owner, args, kwargs)
    recorded = None
    usable: dict[str, bool] = {}
    for name, flag in _received_flags(function, args, kwargs).items():
        try:
            recorded = record({**usable, name: flag})
        except Exception:
            # Python code needs the value of this flag, for example in an ``if``. So
            # the flag keeps the value that it has in this call. Any other error
            # comes again below.
            continue
        usable[name] = flag
    return recorded or record({})


def _record_call(
    settings: FunctionSettings,
    function: Callable[..., Any],
    owner: object,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    flags: Mapping[str, bool],
) -> tuple[FunctionCall, list[Any], Callable[[Sequence[Any]], Any]]:
    """Trace a call with ``flags`` as additional operands."""
    context = TraceContext.current()
    arguments, operands, names = _split_arguments(function, args, kwargs)
    count = len(operands)
    arguments = _with_flag_operands(function, arguments, flags, first=count)
    specs = [_specification(value) for value in (*operands, *flags.values())]
    path = module_path(owner)
    place = path if path or is_module(owner) else ""
    body, state, result = _trace(
        settings, function, place, arguments, specs, flags, context
    )
    taken = [value for value in body.consts if isinstance(value, Tracer)]
    if taken:
        with state.after_call():
            paths = SourceNames(partial(function, *args, **kwargs))
        names += [
            paths.path(value) or f"captured_{index}"
            for index, value in enumerate(taken)
        ]
    body = _with_operands(body, taken, count)
    operands += [*taken, *flags.values()]
    body, state_names = state.select(body, operands)
    call = FunctionCall(
        settings,
        _identity(owner),
        is_module(owner),
        path,
        linen_scopes(owner),
        tuple(unique_names((*names, *flags))),
        count,
        tuple(flags),
        (*result.names, *state_names),
        len(result.names),
        body,
        context,
    )

    def finish(arrays: Sequence[Any]) -> Any:
        state.assign(arrays)
        return result.restore(arrays)

    return call, operands, finish


def record_batched_call(
    call: FunctionCall, operands: Sequence[Any], axes: Sequence[int | None], **axis: Any
) -> tuple[FunctionCall, list[int | None]]:
    """The same call for a batch, as ``jax.vmap`` computes it, and the axes of its results.

    A result that is the same for the whole batch has no axis, for example its mean.
    """
    result_axes: list[int | None] = []

    def batched(*values: Any) -> list[Any]:
        common: dict[int, Any] = {}  # the results without an axis

        def mapped(*values: Any) -> dict[int, Any]:
            results = dict(enumerate(call(*values)))
            common.update((i, x) for i, x in results.items() if not is_mapped(x))
            return {i: x for i, x in results.items() if i not in common}

        results = jax.vmap(mapped, in_axes=tuple(axes), **axis)(*values) | common
        result_axes[:] = [None if i in common else 0 for i in sorted(results)]
        return [results[i] for i in sorted(results)]

    with outside_named_scopes(), _recorded_types_kept(call.body.jaxpr):
        body = jax.make_jaxpr(batched)(*(_specification(x) for x in operands))
    return replace(call, body=body), result_axes


def computed_from_inputs(jaxpr: Jaxpr) -> set[int]:
    """The ids of the variables in ``jaxpr`` whose values depend on its inputs."""
    computed = {id(var) for var in jaxpr.invars}
    for eqn in jaxpr.eqns:
        if computed.isdisjoint(map(id, eqn.invars)):
            continue
        results = list(eqn.outvars)
        call = eqn.params.get("call")
        if isinstance(call, FunctionCall):
            body = call.body.jaxpr
            inside = computed_from_inputs(body)
            results = [
                var for var, atom in zip(results, body.outvars) if id(atom) in inside
            ]
        computed.update(map(id, results))
    return computed


def drop_unused_state(closed: ClosedJaxpr) -> ClosedJaxpr:
    """Drop the new module state of function calls that nothing in ``closed`` reads."""
    jaxpr = closed.jaxpr
    if not any(isinstance(e.params.get("call"), FunctionCall) for e in jaxpr.eqns):
        return closed
    equations = live_equations(jaxpr, len(jaxpr.outvars))
    read = {id(var) for eqn in equations for var in eqn.invars}
    read.update(id(var) for var in jaxpr.outvars)

    def dropped(equation: JaxprEqn) -> JaxprEqn:
        call = equation.params.get("call")
        if not isinstance(call, FunctionCall):
            return equation
        outvars = [
            var if index < call.returned or id(var) in read else DropVar(var.aval)
            for index, var in enumerate(equation.outvars)
        ]
        return equation.replace(outvars=outvars)

    jaxpr = jaxpr.replace(eqns=[dropped(equation) for equation in equations])
    return ClosedJaxpr(jaxpr, closed.consts)


def without_unused_state(
    call: FunctionCall, body: ClosedJaxpr, equation: JaxprEqn
) -> tuple[ClosedJaxpr, JaxprEqn, list[str]]:
    """Leave out new module state that the surrounding program does not read."""
    kept = [
        index
        for index, variable in enumerate(equation.outvars)
        if index < call.returned or not isinstance(variable, DropVar)
    ]
    names = [call.result_names[index] for index in kept]
    if len(kept) == len(equation.outvars):
        return body, equation, names
    jaxpr = body.jaxpr.replace(outvars=[body.jaxpr.outvars[index] for index in kept])
    jaxpr = jaxpr.replace(eqns=live_equations(jaxpr, len(kept)))
    equation = equation.replace(outvars=[equation.outvars[index] for index in kept])
    return ClosedJaxpr(jaxpr, body.consts), equation, names


# Rules for derivatives and batches, which the export of a recorded body does not need.
_RULES: Final[frozenset[str]] = frozenset(
    {"jvp_jaxpr_fun", "fwd_jaxpr_thunk", "bwd", "out_trees", "rule"}
)


class RecordedBody:
    """A body as a part of a key: equal bodies compute the same.

    The comparison of large weights is only necessary for two calls that agree in
    everything else, so it does not contribute to the hash.
    """

    def __init__(self, closed: ClosedJaxpr) -> None:
        self.closed = closed

    def __hash__(self) -> int:
        jaxpr = self.closed.jaxpr
        return hash(tuple(equation.primitive.name for equation in jaxpr.eqns))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RecordedBody) and _same_closed(
            self.closed, other.closed
        )


def _same_closed(first: ClosedJaxpr, second: ClosedJaxpr) -> bool:
    if first is second:
        return True
    return (
        len(first.consts) == len(second.consts)
        and _same_jaxpr(first.jaxpr, second.jaxpr)
        and all(map(_same_array, first.consts, second.consts))
    )


def _same_array(first: Any, second: Any) -> bool:
    if first is second:
        return True
    # JAX before 0.9.2 stores fixed NumPy arrays in a type that is no NumPy array.
    if not (hasattr(first, "dtype") and hasattr(second, "dtype")):
        return type(first) is type(second) and bool(first == second)
    if first.dtype != second.dtype:
        return False
    if jax.dtypes.issubdtype(first.dtype, jax.dtypes.prng_key):
        first, second = jax.random.key_data(first), jax.random.key_data(second)
    return same_payload(np.asarray(first), np.asarray(second))


def _same_type(first: Any, second: Any) -> bool:
    if type(first) is not type(second):
        return False
    if not isinstance(first, ShapedArray):
        return bool(first == second)
    return bool(
        first.shape == second.shape
        and first.dtype == second.dtype
        and first.weak_type == second.weak_type
    )


def _same_jaxpr(first: Jaxpr, second: Jaxpr) -> bool:
    if len(first.eqns) != len(second.eqns):
        return False
    counterparts: dict[Any, Any] = {}

    def same_new(ours: Sequence[Any], theirs: Sequence[Any]) -> bool:
        if len(ours) != len(theirs):
            return False
        counterparts.update(zip(ours, theirs))
        return all(_same_type(a.aval, b.aval) for a, b in zip(ours, theirs))

    def same_used(ours: Sequence[Any], theirs: Sequence[Any]) -> bool:
        if len(ours) != len(theirs):
            return False
        for a, b in zip(ours, theirs):
            if isinstance(a, Literal) or isinstance(b, Literal):
                if not (
                    isinstance(a, Literal)
                    and isinstance(b, Literal)
                    and _same_type(a.aval, b.aval)
                    and _same_array(np.asarray(a.val), np.asarray(b.val))
                ):
                    return False
            elif counterparts.get(a) is not b:
                return False
        return True

    def same_equation(a: JaxprEqn, b: JaxprEqn) -> bool:
        return (
            a.primitive is b.primitive
            and same_used(a.invars, b.invars)
            and a.params.keys() == b.params.keys()
            and all(
                name in _RULES or _same_parameter(value, b.params[name])
                for name, value in a.params.items()
            )
            and same_new(a.outvars, b.outvars)
        )

    return (
        same_new(first.constvars, second.constvars)
        and same_new(first.invars, second.invars)
        and all(map(same_equation, first.eqns, second.eqns))
        and same_used(first.outvars, second.outvars)
    )


def _same_parameter(first: Any, second: Any) -> bool:
    if first is second:
        return True
    if isinstance(first, FunctionCall) and isinstance(second, FunctionCall):
        return first.settings == second.settings and _same_closed(
            first.body, second.body
        )
    if isinstance(first, ClosedJaxpr) and isinstance(second, ClosedJaxpr):
        return _same_closed(first, second)
    if isinstance(first, Jaxpr) and isinstance(second, Jaxpr):
        return _same_jaxpr(first, second)
    if type(first) is not type(second):
        return False
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(map(_same_parameter, first, second))
    if _is_array(first):
        return _same_array(first, second)
    try:
        return bool(first == second)
    except (TypeError, ValueError):
        return False
