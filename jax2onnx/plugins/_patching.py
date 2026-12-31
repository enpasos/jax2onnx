# jax2onnx/plugins/_patching.py

from __future__ import annotations

import functools
import inspect
import logging
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Callable, Final, Iterator, Tuple, Union

import jax
import numpy as np

from jax2onnx._compat.jax import InconclusiveDimensionOperation, as_weakly_typed
from jax2onnx.converter.faithfulness import UnfaithfulExportError
from jax2onnx.converter.name_scopes import linen_call_scope
from jax2onnx.plugins._compile_time import is_outside_export, original_results
from jax2onnx.plugins._optional_libraries import is_usable

logger: logging.Logger = logging.getLogger(__name__)

# Whether a patched function runs, which may still decline the call.
inside_a_patch: ContextVar[bool] = ContextVar("jax2onnx_inside_a_patch", default=False)

# A patch raises these for a call that it cannot lower. The errors of JAX say that it
# needs the number of an array that the model calculates, or the size of an unknown axis.
_DECLINES: Final[tuple[type[Exception], ...]] = (
    NotImplementedError,
    InconclusiveDimensionOperation,
    jax.errors.ConcretizationTypeError,
    jax.errors.TracerArrayConversionError,
    jax.errors.TracerIntegerConversionError,
)

_MISSING: Final[object] = object()
_POSITIONAL: Final = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


def _resolve(target: Union[str, Any]) -> Any:
    if not isinstance(target, str):
        return target
    # "flax.nnx.Linear" -> (module "flax.nnx", attr "Linear")
    mod_path, _, attr = target.rpartition(".")
    obj = import_module(mod_path) if mod_path else globals()
    return getattr(obj, attr) if attr else obj


@dataclass
class AssignSpec:
    target: Union[str, Any]
    attr: str
    value: Any
    delete_if_missing: bool = True  # if original missing, restore by deleting


@dataclass
class MonkeyPatchSpec:
    target: Union[str, Any]
    attr: str
    make_value: Callable[[Any], Any]  # receives original value, returns new value
    delete_if_missing: bool = False


PatchSpec = Union[AssignSpec, MonkeyPatchSpec]


def _signature(function: Callable[..., Any]) -> inspect.Signature | None:
    try:
        # A patch made with functools.wraps would report the signature it replaces.
        return inspect.signature(function, follow_wrapped=False)
    except (TypeError, ValueError):
        return None


def _is_default(value: Any, parameter: inspect.Parameter) -> bool:
    """Whether ``value`` is the default, without evaluating arrays or tracers."""
    default = parameter.default
    if value is default:
        return True
    plain = (bool, int, float, str, tuple, type(None))
    return (
        type(value) is type(default)
        and isinstance(value, plain)
        and bool(value == default)
    )


class _CallTranslator:
    """Translate calls of an original function into calls of its patch.

    A patch declares the parameters it lowers, sometimes under other names or
    in another order. An argument it does not declare must neither be dropped
    nor raise: the call is then traced from the original implementation.
    """

    def __init__(self, original: Callable[..., Any], patched: Callable[..., Any]):
        self._original = _signature(original)
        self._patched = _signature(patched)
        self._names: dict[str, str] = {}
        self._same_positions = False
        if self._original is None or self._patched is None:
            return
        source = list(self._original.parameters.values())
        target = list(self._patched.parameters.values())
        source_names = {parameter.name for parameter in source}
        accepted = {
            parameter.name
            for parameter in target
            if parameter.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }
        source_positional = [p.name for p in source if p.kind in _POSITIONAL]
        target_positional = [p.name for p in target if p.kind in _POSITIONAL]
        self._names = {name: name for name in source_names & accepted}
        for old, new in zip(source_positional, target_positional):
            # The patch may call the parameter at this position differently.
            if old not in accepted and new not in source_names:
                self._names[old] = new
        self._same_positions = all(
            self._names.get(old, old) == new
            for old, new in zip(source_positional, target_positional)
        )
        self._collects_positional = any(
            p.kind is inspect.Parameter.VAR_POSITIONAL for p in target
        )
        self._collects_keywords = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in target
        )

    def translate(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        """Return the arguments for the patch, or ``None`` to use the original."""
        if self._original is None or self._patched is None:
            return args, kwargs
        if self._same_positions or not args:
            try:
                self._patched.bind(*args, **kwargs)
            except TypeError:
                pass
            else:
                return args, kwargs
        if self._collects_positional:
            return args, kwargs
        try:
            bound = self._original.bind(*args, **kwargs)
        except TypeError:
            # Not a valid call of the original; let the patch report it.
            return args, kwargs

        values: dict[str, Any] = {}
        for name, value in bound.arguments.items():
            parameter = self._original.parameters[name]
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                if value and not self._collects_keywords:
                    return None
                values.update(value)
            elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
                if value:
                    return None
            elif name in self._names:
                values[self._names[name]] = value
            elif self._collects_keywords:
                values[name] = value
            elif not _is_default(value, parameter):
                return None

        positional: list[Any] = []
        for parameter in self._patched.parameters.values():
            if parameter.kind not in _POSITIONAL or parameter.name not in values:
                break
            positional.append(values.pop(parameter.name))
        try:
            self._patched.bind(*positional, **values)
        except TypeError:
            return None
        return tuple(positional), values


def _is_linen_module(target: Any) -> bool:
    if not inspect.isclass(target) or not is_usable("flax"):
        return False
    from flax import linen

    return issubclass(target, linen.Module)


def _is_complex(value: Any) -> bool:
    """Whether an argument is a complex number, array or data type."""
    if isinstance(value, complex) or value is complex:
        return True
    if isinstance(value, str):
        return value in {"complex", "complex64", "complex128"}
    # jnp.complex64 has a dtype as well.
    dtype = value if isinstance(value, np.dtype) else getattr(value, "dtype", None)
    return isinstance(dtype, np.dtype) and dtype.kind == "c"


def _can_keep_64_bits(arguments: Any) -> bool:
    """Whether the operation of JAX decides if 64 bits outlive the end of x64 mode.

    Outside of this mode, ``jnp.einsum`` keeps them and ``jnp.max`` does not. All
    operations narrow a value next to a floating-point or integer array of 32 bits.
    """
    if jax.config.jax_enable_x64:
        return False
    dtypes = [
        leaf.dtype for leaf in jax.tree.leaves(arguments) if isinstance(leaf, jax.Array)
    ]
    for kind in (np.integer, np.inexact):
        same_kind = [dtype for dtype in dtypes if jax.dtypes.issubdtype(dtype, kind)]
        if same_kind and all(
            dtype != jax.dtypes.canonicalize_dtype(dtype) for dtype in same_kind
        ):
            return True
    return False


def _needs_a_dtype_check(arguments: Any) -> bool:
    """Whether numbers or weakly typed arrays can decide the dtype of a result."""
    leaves = jax.tree.leaves(arguments)
    if any(inspect.isroutine(leaf) for leaf in leaves):
        # Functions of the user run once, because they can have side effects.
        return False
    return any(
        getattr(leaf, "weak_type", False)
        or (isinstance(leaf, (int, float)) and not isinstance(leaf, bool))
        for leaf in leaves
    )


def _with_original_dtypes(
    original: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    result: Any,
) -> Any:
    """Give ``result`` the weak types that the original function returns.

    ``x * jnp.full((2,), 2.0)`` has the dtype of ``x`` because the dtype of the
    second factor is weak. The primitives of the plugins return strong dtypes.
    A patch that returns another dtype declines the call.
    """
    leaves, structure = jax.tree.flatten(result)
    if not leaves or not all(isinstance(leaf, jax.Array) for leaf in leaves):
        return result
    try:
        expected = original_results(lambda: original(*args, **kwargs))
    except Exception as error:
        # The patch accepts more calls, for example a mask that selects entries.
        logger.debug("No dtypes from %r: %s", original, error)
        return result
    if jax.tree.structure(expected) != structure:
        return result
    matched = []
    for leaf, theirs in zip(leaves, jax.tree.leaves(expected)):
        if leaf.dtype != theirs.dtype:
            raise NotImplementedError(
                f"the patch returns {leaf.dtype}, but JAX returns {theirs.dtype}"
            )
        weak = theirs.weak_type and not leaf.weak_type
        matched.append(as_weakly_typed(leaf) if weak else leaf)
    return jax.tree.unflatten(structure, matched)


def _wrap_patch(
    original: Callable[..., Any],
    patched: Callable[..., Any],
    scope: Callable[[Any], Any] | None = None,
    check_dtypes: bool = True,
) -> Callable[..., Any]:
    """Give ``patched`` the calling convention and attributes of ``original``.

    ``patched`` may raise one of the errors in ``_DECLINES``.
    ``scope`` returns the name scope of a call for its first argument.
    ``check_dtypes`` compares results that may be weakly typed with ``original``,
    which must then have no side effects.
    """
    translator: _CallTranslator | None = None

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal translator
        if is_outside_export((args, kwargs)):
            return original(*args, **kwargs)
        if translator is None:
            translator = _CallTranslator(original, patched)
        translated = translator.translate(args, kwargs)
        if _can_keep_64_bits(translated):
            try:
                return original(*args, **kwargs)
            except UnfaithfulExportError:
                raise
            except _DECLINES as refusal:
                # The size of ``jnp.arange(n)``, for example, can be unknown to JAX.
                logger.debug("Tracing the patch of %r: %s", original, refusal)
        # The operations of the original function have forms for complex numbers.
        if translated is not None and not any(
            _is_complex(leaf) for leaf in jax.tree.leaves(translated)
        ):
            token = inside_a_patch.set(True)
            try:
                with nullcontext() if scope is None else scope(args[0]):
                    result = patched(*translated[0], **translated[1])
                if check_dtypes and _needs_a_dtype_check((args, kwargs)):
                    result = _with_original_dtypes(original, args, kwargs, result)
                return result
            except UnfaithfulExportError:
                raise
            except _DECLINES as refusal:
                # The patch has no ONNX equivalent for this call. The original
                # implementation consists of simpler operations that may have one.
                logger.debug("Tracing %r as it is: %s", original, refusal)
            finally:
                inside_a_patch.reset(token)
        return original(*args, **kwargs)

    if not inspect.isroutine(original):
        # Objects such as jnp.add keep methods (reduce, at, outer, ...) that a
        # plain function lacks.
        for name in dir(original):
            if not name.startswith("_") and not hasattr(wrapper, name):
                setattr(wrapper, name, getattr(original, name))
    return wrapper


def _observable(
    original: Callable[..., Any],
    patched: Callable[..., Any],
    make_value: Callable[[Any], Any],
) -> Callable[..., Any]:
    """Let a program observe the calls of a Flax Linen layer that a plugin replaced.

    Flax wraps each method to record its result or to call interceptors. ``patched``
    replaces the wrapper as well.
    """
    from jax2onnx._compat.flax import are_calls_observed, call_method, has_layers

    method = inspect.unwrap(original)
    patched_method = _wrap_patch(method, make_value(method), check_dtypes=False)

    @functools.wraps(original)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not are_calls_observed():
            return patched(self, *args, **kwargs)
        if has_layers(self):  # The program observes their calls, too.
            return original(self, *args, **kwargs)
        return call_method(self, patched_method, *args, **kwargs)

    return call


def stored_attribute(target: Any, name: str) -> Any:
    """Return what ``target`` itself stores under ``name``, to restore it later.

    A class can inherit an attribute, or store a descriptor such as a static
    method. ``getattr`` returns neither of the two facts.
    """
    try:
        return vars(target).get(name, _MISSING)
    except TypeError:  # An object without a dictionary.
        return getattr(target, name, _MISSING)


def restore_attribute(target: Any, name: str, stored: Any) -> None:
    if stored is _MISSING:
        delattr(target, name)
    else:
        setattr(target, name, stored)


@contextmanager
def apply_patches(specs: list[PatchSpec]) -> Iterator[None]:
    applied: list[Tuple[Any, str, Any]] = []
    try:
        for s in specs:
            if isinstance(s.target, str) and not is_usable(s.target.partition(".")[0]):
                continue
            tgt = _resolve(s.target)
            stored = stored_attribute(tgt, s.attr)
            if isinstance(s, AssignSpec):
                setattr(tgt, s.attr, s.value)
            else:  # MonkeyPatchSpec
                orig = getattr(tgt, s.attr, None)
                new_val = s.make_value(orig)
                if (
                    new_val is not orig
                    and callable(orig)
                    and inspect.isroutine(new_val)
                ):
                    is_call = s.attr == "__call__" and _is_linen_module(tgt)
                    new_val = _wrap_patch(
                        orig,
                        new_val,
                        linen_call_scope if is_call else None,
                        check_dtypes=not inspect.isclass(tgt),
                    )
                    if is_call:
                        new_val = _observable(orig, new_val, s.make_value)
                setattr(tgt, s.attr, new_val)
            applied.append((tgt, s.attr, stored))
        yield
    finally:
        # unwind in reverse order
        for tgt, attr, stored in reversed(applied):
            restore_attribute(tgt, attr, stored)
