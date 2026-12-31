# jax2onnx/converter/lowering_dispatch.py

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from functools import cache
import importlib.util
import inspect
import os
from typing import Final, Iterator, TypeVar

import jax

from jax2onnx._compat.jax import (
    Jaxpr,
    JaxprEqn,
    Literal,
    ShapedArray,
    Var,
    equation_has_long_types,
)

from jax2onnx.utils.debug import RecordedPrimitiveCallLog, save_primitive_calls_log

from .faithfulness import python_callback_error
from .output_binding import (
    assert_eqn_inputs_bound,
    assert_eqn_outputs_bound,
)
from .typing_support import (
    FunctionLowering,
    IRBuilderAPI,
    ConverterContext,
    PrimitiveLowering,
)
from .lowering_registry import (
    RegisteredLowering,
    make_converter_facade as make_converter_facade,
    prepare_legacy_call,
    prepare_lowering,
    prepared_lowerings,
)

_PluginT = TypeVar("_PluginT")

_REASONS: Final[Mapping[str, str]] = {
    "call_exported": (
        " jax.export keeps only a compiled program. Pass the original function."
    ),
}


def get_registered_lowering_plugin(
    registry: Mapping[str, _PluginT],
    primitive_name: str,
    *,
    source: str,
    detail: str | None = None,
) -> _PluginT:
    """Return the registered plugin for ``primitive_name`` or raise a source label."""
    plugin = registry.get(primitive_name)
    if plugin is not None:
        return plugin

    callback_error = python_callback_error(primitive_name)
    if callback_error is not None:
        raise callback_error
    detail_text = f" {detail}" if detail else ""
    raise NotImplementedError(
        f"[{source}] No plugins registered for primitive "
        f"'{primitive_name}'{detail_text}.{_REASONS.get(primitive_name, '')}"
    )


def identify_lowering_plugin(
    plugin: object, primitive_name: str
) -> tuple[str, str | None]:
    """Return a stable plugin identifier and optional source line for metadata."""
    if plugin is None:
        return primitive_name, None

    plugin_class = f"{type(plugin).__module__}.{type(plugin).__name__}"
    if isinstance(plugin, PrimitiveLowering):
        lower = plugin.lower
        func_name = getattr(lower, "__name__", "lower")
        identifier = f"{plugin_class}.{func_name}"
        try:
            _, start_line = inspect.getsourcelines(lower)
        except (OSError, TypeError):
            return identifier, None
        return identifier, str(start_line)

    if isinstance(plugin, FunctionLowering):
        return f"{plugin_class}.get_handler", None
    return plugin_class, None


def _aval_log_entry(var: Var | Literal) -> tuple[tuple[object, ...], str, str]:
    aval = var.aval
    if isinstance(aval, ShapedArray):
        return tuple(aval.shape), str(aval.dtype), type(aval).__name__
    return (), "", type(aval).__name__


def _var_log_name(var: object) -> str:
    try:
        return str(var)
    except Exception:
        return repr(var)


def _bound_value_name(ctx: ConverterContext, var: object) -> str:
    value = ctx.lookup_value_for_var(var)
    if value is None:
        return ""
    return value.name or ""


def _params_repr(params: Mapping[str, object]) -> str:
    if not params:
        return ""
    lines: list[str] = []
    for key in sorted(params):
        try:
            value_repr = repr(params[key])
        except Exception:
            value_repr = f"<unrepresentable:{type(params[key]).__name__}>"
        lines.append(f"  {key}: {value_repr}")
    return "\n".join(lines)


def _plugin_file_hint(plugin_ref: object, prim_name: str) -> str:
    if plugin_ref is None:
        return prim_name
    return f"{type(plugin_ref).__module__}.{type(plugin_ref).__name__}"


def _primitive_call_record(
    ctx: ConverterContext,
    eqn: JaxprEqn,
    *,
    eqn_index: int,
    primitive_name: str,
    plugin_ref: object,
) -> RecordedPrimitiveCallLog:
    invars = eqn.invars
    outvars = eqn.outvars
    params = eqn.params
    return RecordedPrimitiveCallLog(
        sequence_id=eqn_index,
        primitive_name=primitive_name,
        plugin_file_hint=_plugin_file_hint(plugin_ref, primitive_name),
        params=dict(params),
        params_repr=_params_repr(params),
        inputs_aval=[_aval_log_entry(var) for var in invars],
        outputs_aval=[_aval_log_entry(var) for var in outvars],
        inputs_jax_vars=[_var_log_name(var) for var in invars],
        inputs_onnx_names=[_bound_value_name(ctx, var) for var in invars],
        outputs_jax_vars=[_var_log_name(var) for var in outvars],
        outputs_onnx_names=[_bound_value_name(ctx, var) for var in outvars],
    )


def _append_primitive_call_record(
    ctx: ConverterContext,
    eqn: JaxprEqn,
    *,
    eqn_index: int,
    primitive_name: str,
    plugin_ref: object,
) -> None:
    if not ctx.record_primitive_calls_file:
        return
    ctx._lowering_record_owner._primitive_call_records.append(
        _primitive_call_record(
            ctx,
            eqn,
            eqn_index=eqn_index,
            primitive_name=primitive_name,
            plugin_ref=plugin_ref,
        )
    )


@contextmanager
def primitive_recording_scope(ctx: ConverterContext) -> Iterator[None]:
    owner = ctx._lowering_record_owner
    previous_depth = owner._lowering_record_depth
    owner._lowering_record_depth = previous_depth + 1
    try:
        yield
    finally:
        owner._lowering_record_depth = previous_depth
        if previous_depth == 0 and ctx.record_primitive_calls_file:
            save_primitive_calls_log(
                owner._primitive_call_records, ctx.record_primitive_calls_file
            )


_LIBRARIES: Final[tuple[str, ...]] = ("jax", "jaxlib", "flax", "equinox", "jax2onnx")
_SOURCE_NOTE: Final[str] = "The error belongs to the JAX operation"


@cache
def _library_directories() -> tuple[str, ...]:
    specs = [importlib.util.find_spec(name) for name in _LIBRARIES]
    return tuple(
        os.path.join(directory, "")
        for spec in specs
        if spec is not None
        for directory in spec.submodule_search_locations or ()
    )


def _is_library_file(path: str) -> bool:
    is_example = f"plugins{os.sep}examples{os.sep}" in path
    return path.startswith(_library_directories()) and not is_example


def _note_source(error: Exception, eqn: JaxprEqn) -> None:
    """Name the failing equation and the line of the user's code that produced it."""
    if any(_SOURCE_NOTE in note for note in getattr(error, "__notes__", ())):
        return  # An equation inside this one is more precise.
    # JAX records a part of the stack. Without the user's code, an outer equation has it.
    operation = vars(error).setdefault("_jax_operation", eqn.primitive.name)
    frames = getattr(eqn.source_info.traceback, "frames", None) or ()
    for frame in frames:
        if not _is_library_file(frame.file_name):
            error.add_note(
                f"{_SOURCE_NOTE} '{operation}' traced at "
                f"{frame.file_name}:{frame.line_num} in {frame.function_name}."
            )
            return


def _eqn_jax_traceback(eqn: JaxprEqn) -> str | None:
    traceback = eqn.source_info.traceback
    return str(traceback) if traceback is not None else None


@contextmanager
def staged_lowering_metadata(
    builder: IRBuilderAPI,
    *,
    eqn: JaxprEqn,
    plugin_ref: object,
    primitive_name: str,
) -> Iterator[None]:
    prev_jax_trace = builder.current_jax_traceback
    prev_plugin_id = builder.current_plugin_identifier
    prev_plugin_line = builder.current_plugin_line
    jax_trace: str | None = None
    plugin_identifier: str | None = None
    plugin_line: str | None = None

    if builder.stacktrace_metadata_enabled:
        jax_trace = _eqn_jax_traceback(eqn)
        plugin_identifier, plugin_line = identify_lowering_plugin(
            plugin_ref,
            primitive_name,
        )

    builder.set_current_jax_traceback(jax_trace)
    builder.set_current_plugin_identifier(plugin_identifier, plugin_line)
    try:
        yield
    finally:
        builder.set_current_jax_traceback(prev_jax_trace)
        builder.set_current_plugin_identifier(prev_plugin_id, prev_plugin_line)


@contextmanager
def current_eqn_scope(ctx: ConverterContext, eqn: JaxprEqn) -> Iterator[None]:
    previous_eqn = ctx._current_eqn
    ctx._current_eqn = eqn
    try:
        yield
    finally:
        ctx._current_eqn = previous_eqn


def dispatch_plugin_lowering(
    plugin: object,
    *,
    ctx: ConverterContext,
    eqn: JaxprEqn,
    primitive_name: str,
    source: str,
    converter: object | None = None,
) -> object:
    """Compatibility call for raw plugins; preserve their returned result."""
    call = prepare_legacy_call(plugin, primitive_name=primitive_name, source=source)
    return call(ctx, eqn, converter)


def lower_equation_with_plugin(
    plugin: object,
    *,
    ctx: ConverterContext,
    eqn: JaxprEqn,
    primitive_name: str,
    eqn_index: int,
    source: str,
    converter: object | None = None,
) -> None:
    """Prepare a raw plugin at this compatibility boundary, then lower it."""
    entry = prepare_lowering(plugin, primitive_name=primitive_name, source=source)
    if converter is not None:
        entry = entry.with_converter(converter)
    _lower_registered_equation(
        entry,
        ctx=ctx,
        eqn=eqn,
        primitive_name=primitive_name,
        eqn_index=eqn_index,
    )


def _lower_registered_equation(
    entry: RegisteredLowering,
    *,
    ctx: ConverterContext,
    eqn: JaxprEqn,
    primitive_name: str,
    eqn_index: int,
) -> None:
    """Invoke the canonical contract and validate graph-connected outputs."""
    # The plugins import this module.
    from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
    from jax2onnx.plugins.jax.lax._complex_forms import complex_form

    with (
        current_eqn_scope(ctx, eqn),
        ctx.equation_name_scope(eqn),
        staged_lowering_metadata(
            ctx.builder,
            eqn=eqn,
            plugin_ref=entry.plugin,
            primitive_name=primitive_name,
        ),
    ):
        assert_eqn_inputs_bound(
            ctx,
            eqn,
            primitive_name=primitive_name,
            eqn_index=eqn_index,
        )
        form = complex_form(eqn)
        if form is not None:
            lower_decomposition(ctx, eqn, form)
        else:
            entry.lower(ctx, eqn)
            ctx.note_index_calculation(eqn)
        assert_eqn_outputs_bound(
            ctx,
            eqn,
            primitive_name=primitive_name,
            eqn_index=eqn_index,
        )
        _append_primitive_call_record(
            ctx,
            eqn,
            eqn_index=eqn_index,
            primitive_name=primitive_name,
            plugin_ref=entry.plugin,
        )


def _needed_equations(jaxpr: Jaxpr) -> list[JaxprEqn]:
    """The equations that have an effect or contribute to a result.

    Derivatives of JAX contain equations that nothing reads. Some of them have
    the type ``float0``, which does not exist in ONNX.
    """
    needed: list[JaxprEqn] = []
    used: set[Var] = {var for var in jaxpr.outvars if isinstance(var, Var)}
    for eqn in reversed(jaxpr.eqns):
        if eqn.effects or not eqn.outvars or not used.isdisjoint(eqn.outvars):
            needed.append(eqn)
            used.update(var for var in eqn.invars if isinstance(var, Var))
    return needed[::-1]


def _lowering_of(
    eqn: JaxprEqn,
    lowerings: Mapping[str, RegisteredLowering],
    *,
    source: str,
    detail: str | None,
) -> RegisteredLowering:
    """The plugin of ``eqn``, or the operations that JAX runs for its primitive."""
    # The plugins import this module.
    from jax2onnx.plugins.jax.core._own_implementation import implementation_of

    name = eqn.primitive.name
    failure: Exception | None = None
    if name not in lowerings:
        try:
            implementation = implementation_of(eqn)
        except Exception as error:
            # It can expect concrete numbers, for example.
            failure = error
        else:
            if implementation is not None:
                return RegisteredLowering(implementation, implementation.lower)
    try:
        return get_registered_lowering_plugin(
            lowerings, name, source=source, detail=detail
        )
    except NotImplementedError as error:
        raise error from failure


def lower_jaxpr_with_plugins(
    *,
    ctx: ConverterContext,
    jaxpr: Jaxpr,
    registry: Mapping[str, object],
    source: str,
    converter: object | None = None,
    missing_plugin_detail: str | None = None,
) -> None:
    """Lower equations through prepared ``(ctx, eqn) -> None`` plugins."""
    lowerings = prepared_lowerings(registry, converter)
    with primitive_recording_scope(ctx), ctx.program_name_scope(jaxpr):
        for eqn_index, eqn in enumerate(_needed_equations(jaxpr)):
            primitive_name = eqn.primitive.name
            try:
                # Without x64 mode, JAX narrows long types when a plugin traces them.
                with jax.enable_x64(ctx._program_x64 or equation_has_long_types(eqn)):
                    plugin = _lowering_of(
                        eqn, lowerings, source=source, detail=missing_plugin_detail
                    )
                    _lower_registered_equation(
                        plugin,
                        ctx=ctx,
                        eqn=eqn,
                        primitive_name=primitive_name,
                        eqn_index=eqn_index,
                    )
            except Exception as error:
                _note_source(error, eqn)
                raise
