# jax2onnx/plugins/plugin_system.py

from __future__ import annotations

import functools
import re
import importlib
import inspect
import logging
import weakref
from abc import ABC, abstractmethod
from collections.abc import Collection
from contextlib import contextmanager, ExitStack
from pathlib import Path
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Final,
    Iterator,
    Mapping,
    Optional,
    Sequence,
    Set,
    Union,
)

import jax
import numpy as np
import onnx_ir as ir

from jax2onnx.plugins._compile_time import (
    PLUGIN_JIT_CONTEXT,
    is_outside_export,
    original_functions_at_compile_time,
)
from jax2onnx.plugins._optional_libraries import OPTIONAL_LIBRARIES, is_usable
from jax2onnx.plugins._patching import (
    AssignSpec,
    MonkeyPatchSpec,
    apply_patches,
    restore_attribute,
    stored_attribute,
)
from jax2onnx.plugins._function_calls import (
    FunctionCall,
    FunctionSettings,
    RecordedBody,
    drop_unused_state,
    record_batched_call,
    record_call,
    record_with_flags,
    without_unused_state,
)
from jax2onnx.plugins._function_keys import static_value_key
from jax2onnx.plugins._undecided_sizes import undecided_sizes_reported
from jax2onnx.plugins.jax._autodiff_utils import (
    derive_missing_rules,
    differentiate,
    register_jvp_rule,
)
from jax2onnx._compat.jax import (
    NOT_MAPPED,
    ClosedJaxpr,
    JaxprEqn,
    Primitive,
    batching,
    ensure_batching_not_mapped_attr,
)
from jax2onnx.converter.function_scope import FunctionScope, FunctionKey
from jax2onnx.converter.name_scopes import (
    bound_method,
    linen_scope,
    module_call_scopes,
)
from jax2onnx.converter.pytree_io import unique_names
from jax2onnx.converter.lowering_dispatch import (
    lower_jaxpr_with_plugins,
)
from jax2onnx.converter.lowering_registry import PluginRegistry
from jax2onnx.converter.typing_support import (
    LoweringContextProtocol,
    ConverterContext,
    PrimitiveLowering,
    RngTrace,
)

logger: logging.Logger = logging.getLogger("jax2onnx.plugins.plugin_system")

ensure_batching_not_mapped_attr()

# ------------------------------------------------------------------------------
# Registries and state
# ------------------------------------------------------------------------------

# Deprecated compatibility alias for TYPE_CHECKING-only legacy plugin imports.
_IRBuildContext = LoweringContextProtocol

# Use a small private domain for ONNX functions. Netron shows the "f"
# marker only when it can resolve a FunctionProto in a domain; ORT also
# requires an opset import for non-empty domains.
_FUNCTION_DOMAIN: Final[str] = "custom"


def _sanitize_op_type(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


# Primitive name -> plugin (FunctionPlugin or PrimitiveLeafPlugin instance)
PluginEntry = Union["FunctionPlugin", PrimitiveLowering]
PLUGIN_REGISTRY: PluginRegistry = PluginRegistry()
PatchCallable = Callable[[Callable[..., Any]], Callable[..., Any]]
PatchSpec = tuple[PatchCallable, list[Any], str]

# Primitive names of @onnx_function calls: f"{prefix}{qualified target}".
ONNX_FUNCTION_PRIMITIVE_PREFIX: Final[str] = "onnx_fn::"

# Attribute of the function that takes the place of a decorated one: its plugin.
_WRAPPER_PLUGIN: Final[str] = "__j2o_onnx_function_plugin__"

# Attribute of the patched ``__call__`` of a decorated class: what the class stores.
_PATCHED_CALL: Final[str] = "__j2o_patched_call__"

# Qualified target name -> FunctionPlugin (for reference)
ONNX_FUNCTION_PLUGIN_REGISTRY: Dict[str, "FunctionPlugin"] = {}

# Identity of a decorated class or function -> FunctionPlugin, while it exists
_DECORATED_TARGETS: Dict[int, "FunctionPlugin"] = {}

# Optional examples registry (used by docs/test generation tooling)
EXAMPLE_REGISTRY: Dict[str, dict[str, Any]] = {}

# Patching state
_PATCH_STATE: dict[tuple[Any, str], dict[str, Any]] = {}

_RNG_TRACE_REGISTRY: Set[str] = set()


def _register_rng_trace(trace: RngTrace) -> None:
    """Record RNG helpers for CI reporting."""

    _RNG_TRACE_REGISTRY.add(trace.describe())


def list_registered_rng_traces() -> list[str]:
    """Return sorted human-readable RNG helper descriptions."""

    return sorted(_RNG_TRACE_REGISTRY)


def _sanitize_op_type_name(name: str) -> str:
    """Make a string safe for ONNX op_type (letters, digits, underscore)."""
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def _normalize_namespace(namespace: str | None) -> str:
    raw = namespace if namespace is not None else _FUNCTION_DOMAIN
    parts = [part for part in raw.split(".") if part]
    sanitized_parts: list[str] = []
    for part in parts:
        cleaned = _sanitize_op_type_name(part)
        if cleaned:
            sanitized_parts.append(cleaned)
    if not sanitized_parts:
        return _FUNCTION_DOMAIN
    return ".".join(sanitized_parts)


_PLUGINS_DIR: Final[Path] = Path(__file__).parent
_conversion_plugins_imported: bool = False
_already_imported_plugins: bool = False


# ------------------------------------------------------------------------------
# Callable factory helpers
# ------------------------------------------------------------------------------


class _FactoryValue:
    """Sentinel wrapping a callable that produces a value given the requested dtype."""

    __slots__ = ("_fn", "_metadata")

    def __init__(
        self,
        fn: Callable[[Any], Any],
        *,
        metadata: Optional[dict[str, Any]] = None,
    ):
        self._fn = fn
        self._metadata = metadata or {}
        trace = self._metadata.get("rng_trace")
        if isinstance(trace, RngTrace):
            _register_rng_trace(trace)

    def resolve(self, dtype: Any) -> Any:  # noqa: D401 - tiny helper
        return self._fn(dtype)

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


def _materialize(value: Any, dtype: Any) -> Any:
    """Resolve dtype-dependent values inside nested containers."""

    if isinstance(value, _FactoryValue):
        return value.resolve(dtype)
    if isinstance(value, dict):
        return {k: _materialize(v, dtype) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        seq_type = type(value)
        return seq_type(_materialize(v, dtype) for v in value)
    return value


def make_callable_factory(
    ctor: Callable[..., Any],
    /,
    *ctor_args: Any,
    **ctor_kwargs: Any,
) -> Callable[[Any], Any]:
    """Build a `callable_factory` compatible with tests.t_generator.

    Each invocation materializes fresh constructor arguments, resolving any
    `_FactoryValue` placeholders with the requested dtype.
    """

    def _factory(dtype: Any) -> Any:
        resolved_args = [_materialize(arg, dtype) for arg in ctor_args]
        resolved_kwargs = {k: _materialize(v, dtype) for k, v in ctor_kwargs.items()}
        return ctor(*resolved_args, **resolved_kwargs)

    return _factory


def with_requested_dtype() -> _FactoryValue:
    """Placeholder that resolves to the dtype requested by the test harness."""

    return _FactoryValue(lambda dtype: dtype)


def with_rng_seed(seed: int | Callable[[Any], int]) -> _FactoryValue:
    """Placeholder that builds an `nnx.Rngs` seeded per request."""

    def _build(dtype: Any) -> Any:
        from flax import nnx  # Local import to avoid mandatory dependency during import

        seed_value = seed(dtype) if callable(seed) else seed
        return nnx.Rngs(seed_value)

    trace = RngTrace(kind="nnx_rng", seed=seed if isinstance(seed, int) else None)
    return _FactoryValue(_build, metadata={"rng_trace": trace})


def with_prng_key(seed: int | Callable[[Any], int]) -> _FactoryValue:
    """Placeholder that returns a JAX `PRNGKey` seeded per request."""

    def _build(dtype: Any) -> Any:
        import jax  # Local import to avoid unconditional dependency at module import time

        seed_value = seed(dtype) if callable(seed) else seed
        return jax.random.PRNGKey(seed_value)

    trace = RngTrace(kind="jax_prng", seed=seed if isinstance(seed, int) else None)
    return _FactoryValue(_build, metadata={"rng_trace": trace})


class _DynamicParamWrapper:
    """Legacy hashable value wrapper retained for primitive-specific plugins."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value

    def __hash__(self) -> int:  # pragma: no cover - trivial
        return hash(id(self.value))

    def __eq__(self, other: object) -> bool:  # pragma: no cover - trivial
        return isinstance(other, _DynamicParamWrapper) and other.value is self.value


class _ConstructAndCall:
    __slots__ = ("_ctor", "_args", "_kwargs", "_dtype", "_instance")
    __jax2onnx_factory__ = True

    def __init__(
        self,
        ctor: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        dtype: Any | None,
        instance: Any | None = None,
    ) -> None:
        self._ctor = ctor
        self._args = args
        self._kwargs = kwargs
        self._dtype = dtype
        self._instance = instance

    def with_dtype(self, dtype: Any) -> "_ConstructAndCall":
        return _ConstructAndCall(
            self._ctor,
            self._args,
            self._kwargs,
            dtype,
            instance=None,  # Defer instantiation until explicit `.instantiate()` call
        )

    def instantiate(self) -> Any:
        dtype = self._dtype
        if dtype is None:
            import jax.numpy as jnp  # Local import to avoid mandatory dependency on module import

            dtype = jnp.float32

        resolved_args = [_materialize(arg, dtype) for arg in self._args]
        resolved_kwargs = {k: _materialize(v, dtype) for k, v in self._kwargs.items()}
        instance = self._ctor(*resolved_args, **resolved_kwargs)
        if not callable(instance):
            raise TypeError(
                "construct_and_call expected constructor to return a callable object"
            )
        return instance

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        instance = self._instance
        if instance is None:
            raise RuntimeError(
                "Deferred _ConstructAndCall was called without being instantiated first. "
                "Call `.instantiate()` to resolve the underlying test callable before tracing/executing."
            )
        return instance(*args, **kwargs)


def construct_and_call(
    ctor: Callable[..., Any],
    /,
    *ctor_args: Any,
    **ctor_kwargs: Any,
) -> _ConstructAndCall:
    """Construct a fresh callable on each invocation, then immediately call it."""

    return _ConstructAndCall(ctor, tuple(ctor_args), dict(ctor_kwargs), dtype=None)


# ------------------------------------------------------------------------------
# Primitive plugin base
# ------------------------------------------------------------------------------


class PrimitivePlugin(ABC):
    @abstractmethod
    def get_patch_params(self) -> list[tuple[Any, str, Callable[..., Any]]]:
        raise NotImplementedError


class PrimitiveLeafPlugin(PrimitivePlugin, PrimitiveLowering):
    """Base class for concrete primitive lowerings.

    Implementations are responsible for wiring the underlying JAX primitive:
    define its impl/abstract-eval in the JAX registry *and* register a
    `batching_rule` so tracing under `vmap` succeeds. The converter only calls
    into `lower`; missing batching support shows up as a JAX error long before
    we reach ONNX.
    """

    primitive: str
    metadata: Mapping[str, Any]
    patch_info: Callable[[], dict[str, Any]] | None = None

    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if getattr(cls, "_ABSTRACT_EVAL_BOUND", False):
            return
        prim = getattr(cls, "_PRIM", None)
        abstract_eval = getattr(cls, "abstract_eval", None)
        if prim is not None and callable(abstract_eval):
            prim.def_abstract_eval(abstract_eval)  # noqa: SLF001
        cls._ABSTRACT_EVAL_BOUND = True

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return []

    @classmethod
    @contextmanager
    def plugin_binding(cls) -> Iterator[None]:
        with PLUGIN_JIT_CONTEXT(True):
            cls.ensure_abstract_eval_bound()
            with apply_patches(cls.binding_specs()):
                yield

    def get_patch_params(self) -> list[tuple[Any, str, Callable[..., Any]]]:
        if not self.patch_info:
            raise ValueError("patch_info is not defined for this plugin.")
        info = self.patch_info()
        targets = info["patch_targets"]
        patch_func = info["patch_function"]
        attr = info.get("target_attribute", "__call__")
        return [(t, attr, patch_func) for t in targets]


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------


def _extract_ir_ctx(converter: Any) -> Any | None:
    """
    Be tolerant about how the IRContext is exposed by the converter facade.
    Different call-sites may attach it under slightly different names.
    """
    # 1) direct attach on the facade
    for attr in ("_ctx", "ctx", "context"):
        if hasattr(converter, attr):
            ctx = object.__getattribute__(converter, attr)
            if ctx is not None:
                return ctx

    # 2) via builder
    b = (
        object.__getattribute__(converter, "builder")
        if hasattr(converter, "builder")
        else None
    )
    if b is None:
        return None
    for attr in ("_ctx", "ctx", "context", "_context", "ir_context", "parent_ctx"):
        if hasattr(b, attr):
            ctx = object.__getattribute__(b, attr)
            if ctx is not None:
                return ctx

    # 3) optional accessor
    getctx = (
        object.__getattribute__(b, "get_context") if hasattr(b, "get_context") else None
    )
    if callable(getctx):
        try:
            return getctx()
        except Exception:
            logger.debug("builder.get_context() failed", exc_info=True)

    return None


def leaf_plugin_classes() -> list[type[PrimitiveLeafPlugin]]:
    """The classes of the leaf plugins, each of them once.

    A plugin can handle several primitives. Applying its patches twice would make
    the first patch the original function of the second one.
    """
    return list(
        dict.fromkeys(
            type(plugin)
            for plugin in PLUGIN_REGISTRY.values()
            if isinstance(plugin, PrimitiveLeafPlugin)
        )
    )


@contextmanager
def _activate_full_plugin_worlds_for_body() -> Iterator[None]:
    """
    For nested function-body tracing: activate BOTH
      1) function patches (via apply_monkey_patches), and
      2) leaf plugin bindings (via PrimitiveLeafPlugin.plugin_binding()).
    Mirrors the outer stack used by converter._activate_plugin_worlds().
    """
    import_conversion_plugins()
    with ExitStack() as stack:
        # Function plugins' monkey patches
        stack.enter_context(apply_monkey_patches())
        # Leaf plugins' binding_specs (e.g., nnx/jnp/lax rewrites)
        leaf_prims: list[Primitive] = []
        for cls in leaf_plugin_classes():
            stack.enter_context(cls.plugin_binding())
            prim = getattr(cls, "_PRIM", None)
            if isinstance(prim, Primitive):
                leaf_prims.append(prim)
        derive_missing_rules(leaf_prims)
        # Last, so that the scopes surround the patched calls.
        stack.enter_context(module_call_scopes())
        yield


def _qualname_of_target(target: Any) -> str:
    module = target.__module__ if inspect.isclass(target) else inspect.getmodule(target)
    name = getattr(module, "__name__", module) or "<unknown>"
    return f"{name}.{target.__name__}"


def _parameters(function: Callable[..., object]) -> Mapping[str, inspect.Parameter]:
    try:
        return inspect.signature(function).parameters
    except (TypeError, ValueError):
        return {}


# ------------------------------------------------------------------------------
# Function plugin (new-world)
# ------------------------------------------------------------------------------


class FunctionPlugin(PrimitivePlugin):
    """
    Wrap a decorated target (class or function) in a JAX Primitive
    ('onnx_fn::<qualified>') and lower each call to an ONNX Function def + call-site.

    A plugin does not keep its target alive: a program can decorate a function
    inside of another one, each time that it runs. Targets with the same qualified
    name share the primitive. A recorded call has the settings of its target, so
    each of their plugins can lower it.
    """

    def __init__(
        self,
        primitive_name: str,
        target: Any,
        *,
        unique: bool = False,
        namespace: str | None = None,
    ) -> None:
        self.name = primitive_name
        self.unique = bool(unique)
        self.namespace = _normalize_namespace(namespace)
        # Optional human-readable override for the function base name/op_type.
        # When unset, we fall back to the underlying callable name.
        self.display_name: str | None = None
        self.primitive = _function_primitive(primitive_name)
        key = id(target)
        self._target = _weak_reference(
            target, lambda: _DECORATED_TARGETS.pop(key, None)
        )
        self._wrapper: Callable[[], Callable[..., Any] | None] = lambda: None

    def __reduce__(self) -> tuple[Any, ...]:
        # Tools such as cloudpickle store the functions of a notebook with all that
        # they refer to.
        settings = self.unique, self.namespace, self.display_name
        return _decorated_target_plugin, (self.target, *settings)

    @property
    def target(self) -> Any:
        """The decorated class or function, or None if it does not exist any more."""
        return self._target()

    @property
    def wrapper(self) -> Callable[..., Any] | None:
        """The function that takes the place of the target; classes keep theirs."""
        return self._wrapper()

    @property
    def settings(self) -> FunctionSettings:
        name = self.display_name or getattr(self.target, "__name__", "") or "Function"
        return FunctionSettings(self.name, name, self.namespace, self.unique)

    # Implement abstract method (used by monkey-patch activator)
    def get_patch_params(self) -> list[tuple[Any, str, Callable[..., Any]]]:
        info = self.patch_info()
        return [
            (target, info["target_attribute"], info["patch_function"])
            for target in info.get("patch_targets", [])
        ]

    def patch_info(self) -> dict[str, Any]:
        target = self.target
        if target is None:
            return {}
        if inspect.isclass(target):
            return {
                "patch_targets": [target],
                "patch_function": self._wrap_method,
                "target_attribute": "__call__",
            }
        # The decorator returned the wrapper. Its result was dropped if the
        # module still has the function itself.
        module = inspect.getmodule(target)
        name = target.__name__
        replaces = getattr(module, name, None) is target
        return {
            "patch_targets": [module] if replaces else [],
            "patch_function": lambda original: self.wrapper or self.wrap_function(),
            "target_attribute": name,
        }

    def _wrap_method(self, original: Callable[..., Any]) -> Callable[..., Any]:
        # ``original`` no longer tells whether the class stores a static method.
        stored = inspect.getattr_static(self.target, "__call__")
        # A call inherited from another decorated class is not a second call.
        stored = getattr(stored, "__dict__", {}).get(_PATCHED_CALL, stored)

        @functools.wraps(original)
        def wrapper(instance: Any, /, *args: Any, **kwargs: Any) -> Any:
            method = bound_method(stored, instance)
            if is_outside_export((args, kwargs)):
                return method(*args, **kwargs)
            return self._call(method, instance, args, kwargs)

        setattr(wrapper, _PATCHED_CALL, stored)
        return wrapper

    def wrap_function(self) -> Callable[..., Any]:
        """A function that calls the target and becomes an ONNX function in exports."""
        function = self.target
        is_method = next(iter(_parameters(function)), None) == "self"

        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if is_outside_export((args, kwargs)):
                return function(*args, **kwargs)
            if not is_method:
                return self._call(function, function, args, kwargs)
            method = function.__get__(args[0], type(args[0]))
            return self._call(method, args[0], args[1:], kwargs)

        setattr(wrapper, _WRAPPER_PLUGIN, self)
        self._wrapper = weakref.ref(wrapper)
        return wrapper

    def _call(
        self,
        function: Callable[..., Any],
        owner: object,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        call, operands, finish = record_call(
            self.settings, function, owner, args, kwargs
        )
        return finish(self.primitive.bind(*operands, call=call) if call.results else ())

    def lower(self, ctx: ConverterContext, eqn: JaxprEqn) -> None:
        """Lower directly in the context and bind every function-call output."""
        call = eqn.params["call"]
        assert isinstance(call, FunctionCall)
        registry = ctx.get_function_registry()
        if registry is None:
            raise RuntimeError("[onnx_function] Function registry missing")
        with call.context.restored():
            body, names = self._function_body(call, self._model_input_flags(ctx, call))
            flags = {name: ctx.ensure_external_flag(name, None) for name in names}
            body, eqn, result_names = without_unused_state(call, body, eqn)
            # Without `unique`, each instance has a function of its own.
            key = FunctionKey(
                call.settings,
                None if call.settings.unique else id(call.owner),
                RecordedBody(body),
                call.context,
            )
            definition = registry.get(key)
            if definition is None:
                definition = self._build_function(
                    ctx, call, body, eqn, flags, result_names
                )
                registry.put(key, definition)
        self._emit_function_call(ctx, call, eqn, definition, flags)

    def get_handler(self, converter: Any) -> Callable[[Any, Any, dict[str, Any]], Any]:
        """Retain the converter-facade entry point for legacy callers."""
        return self._lower_and_call

    def _lower_and_call(self, converter: Any, eqn: Any, params: dict[str, Any]) -> None:
        ctx = _extract_ir_ctx(converter)
        if ctx is None:
            raise RuntimeError("[onnx_function] Cannot locate IRContext")
        self.lower(ctx, eqn)

    @staticmethod
    def _allocate_friendly_name(
        ctx: ConverterContext, settings: FunctionSettings
    ) -> tuple[str, str]:
        """
        Produce the human-readable FunctionProto identifiers.

        Returns
        -------
        tuple[str, str]
            (op_type, domain) where `op_type` preserves the original callable
            name and `domain` carries the per-instance suffix to keep the
            (domain, name) pair unique inside the model.
        """
        base = _sanitize_op_type_name(settings.name)
        namespace = settings.namespace or _FUNCTION_DOMAIN
        kind = "unique" if settings.unique else "shared"
        counter_key = (namespace, base, kind)
        idx = ctx._func_name_counters.get(counter_key, 0) + 1
        ctx._func_name_counters[counter_key] = idx
        if settings.unique:
            if idx == 1:
                domain = f"{namespace}.{base}.unique"
            else:
                domain = f"{namespace}.{base}.unique.{idx}"
            return base, domain
        domain = f"{namespace}.{base}.{idx}"
        return base, domain

    @staticmethod
    def _model_input_flags(ctx: ConverterContext, call: FunctionCall) -> list[str]:
        """Arguments of the call that are flags in the ``input_params`` of the export.

        The recorded call contains only the value of such a flag. An argument with
        another value, such as a dropout that is always active, is not the flag.
        """
        if not ctx._promote_call_input_params:
            return []
        values = call.argument_values
        return [
            name
            for name, literal in ctx._call_input_param_literals.items()
            if isinstance(literal, (bool, np.bool_))
            and name in values
            and static_value_key(values[name]) == static_value_key(literal)
        ]

    @staticmethod
    def _function_body(
        call: FunctionCall, flags: Sequence[str]
    ) -> tuple[ClosedJaxpr, Sequence[str]]:
        """The operations of a call, and the flags that are additional operands."""
        # Imported here because _physicalize imports this module.
        from jax2onnx.plugins.jax.random._physicalize import physicalize_closed_jaxpr

        body = call.body
        if flags:
            with _activate_full_plugin_worlds_for_body():
                body, flags = record_with_flags(call, flags)
        # Typed PRNG keys travel as their key data, as in the outer JAXPR.
        return drop_unused_state(physicalize_closed_jaxpr(body)), flags

    def _build_function(
        self,
        ctx: ConverterContext,
        call: FunctionCall,
        closed: ClosedJaxpr,
        eqn: JaxprEqn,
        flags: Mapping[str, ir.Value],
        result_names: Sequence[str],
    ) -> ir.Function:
        name, domain = self._allocate_friendly_name(ctx, call.settings)
        scope = FunctionScope(ctx, name=name, domain=domain)
        scope.ctx.enter_module(call.path, linen_scope(call.owner))
        parent_values = [ctx.require_value_for_var(var) for var in eqn.invars]
        formals = scope.begin(
            [*parent_values, *flags.values()], unique_names((*call.names, *flags))
        )
        scope.ctx._call_param_value_by_name.update(zip((*call.names, *flags), formals))
        body = closed.jaxpr
        scope.ctx.bind_captured_arrays(body.constvars, closed.consts)
        for var, value in zip(body.invars, formals, strict=True):
            scope.ctx.bind_value_for_var(var, value)
        lower_jaxpr_with_plugins(
            ctx=scope.ctx,
            jaxpr=body,
            registry=PLUGIN_REGISTRY,
            source="onnx_function",
            missing_plugin_detail="in function body",
        )
        outputs = [scope.ctx.require_value_for_var(var) for var in body.outvars]
        definition = scope.end(outputs=outputs, names=result_names)
        ctx.ir_functions.append(definition)
        ctx.ir_functions.extend(scope.ctx.ir_functions)
        return definition

    @staticmethod
    def _emit_function_call(
        ctx: ConverterContext,
        call: FunctionCall,
        eqn: JaxprEqn,
        definition: ir.Function,
        flags: Mapping[str, ir.Value],
    ) -> None:
        inputs = [ctx.require_value_for_var(var) for var in eqn.invars]
        for var, declared in zip(eqn.outvars, definition.outputs):
            if jax.dtypes.issubdtype(var.aval.dtype, jax.dtypes.prng_key):
                # A typed key has no ONNX dtype; the function returns its key data.
                ctx.bind_value_for_var(
                    var,
                    ir.Value(
                        name=ctx.fresh_name("key_data"),
                        type=declared.type,
                        shape=declared.shape,
                    ),
                )
        name = ctx.call_name(call.path, definition.name)
        outputs = [
            ctx.allocate_value_for_var(
                var, name_hint=ctx.builder.reserve_name(f"{name}/{declared.name}")
            )
            for var, declared in zip(eqn.outvars, definition.outputs)
        ]
        ctx.builder.op_multi_out(
            definition.name,
            [*inputs, *flags.values()],
            outputs=outputs,
            domain=definition.domain,
            name=name,
        )


def _weak_reference(value: Any, forget: Callable[[], object]) -> Callable[[], Any]:
    """A reference to ``value`` that does not keep it; ``forget`` is called at its end."""
    try:
        return weakref.ref(value, lambda _: forget())
    except TypeError:
        return lambda: value  # For example a NumPy function.


@functools.cache
def _function_primitive(name: str) -> Primitive:
    """The primitive for the calls of all functions with the same qualified name.

    JAX keeps every primitive that has rules, so there cannot be one per function.
    """
    primitive = Primitive(name)
    primitive.multiple_results = True
    primitive.def_abstract_eval(lambda *_, call: call.results)
    primitive.def_impl(lambda *operands, call: list(call(*operands)))
    register_jvp_rule(primitive, _differentiate_call)
    batching.axis_primitive_batchers[primitive] = functools.partial(
        _batch_call, primitive
    )
    return primitive


def _differentiate_call(
    operands: Sequence[Any], tangents: Sequence[Any], *, call: FunctionCall
) -> tuple[list[Any], list[Any]]:
    """Derivatives apply to the recorded operations, not to an ONNX function."""
    return differentiate(call, operands, tangents)


def _batch_call(
    primitive: Primitive,
    size: int,
    axis_name: object,
    _: object,
    operands: Sequence[Any],
    axes: Sequence[int | None],
    *,
    call: FunctionCall,
) -> tuple[list[Any], list[int]]:
    batched = record_batched_call(
        call,
        operands,
        [None if axis is NOT_MAPPED else axis for axis in axes],
        axis_name=axis_name,
        axis_size=size,
    )
    results = primitive.bind(*operands, call=batched)
    return results, [0] * len(results)


# ------------------------------------------------------------------------------
# Decorators & helpers
# ------------------------------------------------------------------------------


def _onnx_function_override_name(name: str | None, type_name: str | None) -> str | None:
    # Prefer `type` override; fall back to `name` for backwards compatibility.
    return type_name if isinstance(type_name, str) and type_name else name


def _decorated_target_plugin(
    actual_target: Any,
    unique: bool,
    normalized_namespace: str,
    override_name: str | None,
) -> FunctionPlugin:
    """Find or register the plugin of a class or function."""
    qual = _qualname_of_target(actual_target)
    prim_name = f"{ONNX_FUNCTION_PRIMITIVE_PREFIX}{qual}"
    registered = PLUGIN_REGISTRY.get(prim_name)
    if registered is not None and not isinstance(registered, FunctionPlugin):
        raise ValueError(
            f"@onnx_function registry collision for {qual}: "
            f"{registered.__class__.__name__} already owns {prim_name}"
        )
    # Local functions and the repeated definitions of a notebook share a name.
    plugin = _DECORATED_TARGETS.get(id(actual_target))
    if registered is None or plugin is None or plugin.name != prim_name:
        plugin = FunctionPlugin(
            prim_name,
            actual_target,
            unique=unique,
            namespace=normalized_namespace,
        )
        plugin.display_name = override_name or None
        _DECORATED_TARGETS[id(actual_target)] = plugin
    else:
        if normalized_namespace and plugin.namespace != normalized_namespace:
            raise ValueError(
                f"@onnx_function namespace mismatch for {qual}: "
                f"{plugin.namespace} vs {normalized_namespace}"
            )
        if override_name and (plugin.display_name or override_name) != override_name:
            raise ValueError(
                f"@onnx_function name/type mismatch for {qual}: "
                f"{plugin.display_name} vs {override_name}"
            )
        plugin.display_name = plugin.display_name or override_name
        plugin.unique = plugin.unique or unique
    ONNX_FUNCTION_PLUGIN_REGISTRY[qual] = plugin
    PLUGIN_REGISTRY.register_canonical(prim_name, plugin)
    return plugin


def _mark_onnx_function_target(
    actual_target: Any,
    *,
    unique: bool,
    normalized_namespace: str,
    override_name: str | None,
) -> None:
    try:
        setattr(actual_target, "__j2o_onnx_function__", True)
        if unique:
            setattr(actual_target, "__j2o_onnx_function_unique__", True)
        setattr(actual_target, "__j2o_onnx_function_namespace__", normalized_namespace)
        if isinstance(override_name, str) and override_name:
            setattr(actual_target, "__j2o_onnx_function_name__", override_name)
            setattr(actual_target, "__j2o_onnx_function_type__", override_name)
    except Exception:
        pass


def onnx_function(
    target: Any | None = None,
    *,
    unique: bool = False,
    namespace: str | None = None,
    name: str | None = None,
    type: str | None = None,  # noqa: A002 - allow user-facing keyword 'type'
) -> Any:
    """Mark a class or function as an ONNX function boundary.

    The calls of a class are intercepted during an export only. A function is
    replaced by a wrapper, so that every reference to it works the same: an
    import by name, an entry of a table, a method or a function in a function.
    """
    if target is None:
        return functools.partial(
            onnx_function, unique=unique, namespace=namespace, name=name, type=type
        )
    # Decorating a function again changes its settings.
    target = undecorated(target)
    if isinstance(target, (staticmethod, classmethod, property)):
        raise TypeError(
            f"@onnx_function must be applied before @{target.__class__.__name__}: "
            f"write it below @{target.__class__.__name__}"
        )
    if not callable(target) or not hasattr(target, "__name__"):
        raise TypeError(
            "@onnx_function expects a class or function, but got an object of type "
            f"{target.__class__.__name__}. Decorate its class instead"
        )
    normalized_ns = _normalize_namespace(namespace)
    override_name = _onnx_function_override_name(name, type)
    plugin = _decorated_target_plugin(target, unique, normalized_ns, override_name)
    _mark_onnx_function_target(
        target,
        unique=unique,
        normalized_namespace=normalized_ns,
        override_name=override_name,
    )
    if inspect.isclass(target):
        return target
    return plugin.wrapper or plugin.wrap_function()


def undecorated(function: Any) -> Any:
    """The function that ``@onnx_function`` wrapped; anything else as it is."""
    # Functions such as jax.vmap(f) receive a copy of the attributes of f.
    plugin = getattr(function, "__dict__", {}).get(_WRAPPER_PLUGIN)
    if isinstance(plugin, FunctionPlugin) and plugin.wrapper is function:
        return plugin.target
    return function


def register_example(**metadata: Any) -> dict[str, Any]:
    """Register example metadata used by plugins/examples/*."""
    comp = metadata.get("component")
    if not isinstance(comp, str) or not comp:
        raise ValueError("register_example requires a non-empty 'component' string.")
    ctx = metadata.get("context")
    key = f"{ctx}::{comp}" if isinstance(ctx, str) and ctx else comp
    if key in EXAMPLE_REGISTRY:
        logger.warning(
            "register_example overriding existing entry for key %s (component=%s, context=%s)",
            key,
            comp,
            ctx,
        )
    EXAMPLE_REGISTRY[key] = metadata

    return metadata


def register_primitive(
    **metadata: Any,
) -> Callable[[type[PrimitiveLeafPlugin]], type[PrimitiveLeafPlugin]]:
    """Register an extension through the legacy calling-convention adapter."""
    return _primitive_decorator(metadata, PLUGIN_REGISTRY.__setitem__)


def register_native_primitive(
    **metadata: Any,
) -> Callable[[type[PrimitiveLeafPlugin]], type[PrimitiveLeafPlugin]]:
    """Register the statically typed ``lower(ctx, eqn) -> None`` contract."""
    return _primitive_decorator(metadata, PLUGIN_REGISTRY.register_canonical)


def _primitive_decorator(
    metadata: dict[str, Any],
    register: Callable[[str, PrimitiveLeafPlugin], None],
) -> Callable[[type[PrimitiveLeafPlugin]], type[PrimitiveLeafPlugin]]:
    primitive = metadata.get("jaxpr_primitive", "")

    def _decorator(cls: type[PrimitiveLeafPlugin]) -> type[PrimitiveLeafPlugin]:
        if not issubclass(cls, PrimitiveLeafPlugin):
            raise TypeError("Plugin must subclass PrimitiveLeafPlugin")
        instance = cls()
        instance.primitive = primitive
        instance.metadata = metadata or {}
        if hasattr(cls, "patch_info"):
            instance.patch_info = cls.patch_info
        if isinstance(primitive, str) and primitive:
            register(primitive, instance)
        return cls

    return _decorator


# ------------------------------------------------------------------------------
# Monkey patching activation
# ------------------------------------------------------------------------------


def _iter_patch_specs() -> Iterator[PatchSpec]:
    """
    Only yield patch specs for function plugins via their patch_info().
    Leaf plugin AssignSpec/MonkeyPatchSpec are handled by apply_patches()
    when a plugin opts into its own @plugin_binding context.
    """
    decorated = [
        p for p in list(_DECORATED_TARGETS.values()) if p.name in PLUGIN_REGISTRY
    ]
    plugins = {id(p): p for p in (*PLUGIN_REGISTRY.values(), *decorated)}
    for plugin in plugins.values():
        pinfo = getattr(plugin, "patch_info", None)
        # Only function plugins implement patch_info() in this system.
        if callable(pinfo):
            info = pinfo()
            if not info:
                continue
            patch_fn = info.get("patch_function")
            targets = info.get("patch_targets", [])
            attr = info.get("target_attribute", "__call__")
            if callable(patch_fn) and targets:
                yield patch_fn, targets, attr


@contextmanager
def apply_monkey_patches() -> Iterator[None]:
    """Temporarily swap in tracing-time shims.

    Conversion may patch framework call-sites so tracing emits custom
    primitives, but those shims must *never* leak beyond the converter’s
    scope—tests/numeric validation run against upstream JAX behaviour. This
    context manager mirrors the policy: apply each patch on entry, reference
    count nested uses, then restore the original attribute on exit so user code
    stays pristine once conversion finishes.
    """
    with (
        PLUGIN_JIT_CONTEXT(True),
        original_functions_at_compile_time(),
        undecided_sizes_reported(),
    ):
        touched: list[tuple[Any, str]] = []
        try:
            for patch_fn, targets, attr in _iter_patch_specs():
                for tgt in targets:
                    key = (tgt, attr)
                    st = _PATCH_STATE.get(key)
                    if st is None:
                        stored = stored_attribute(tgt, attr)
                        new = patch_fn(getattr(tgt, attr))
                        setattr(tgt, attr, new)
                        _PATCH_STATE[key] = {"stored": stored, "count": 1}
                    else:
                        st["count"] += 1
                    touched.append(key)
            yield
        finally:
            for key in reversed(touched):
                st = _PATCH_STATE.get(key)
                if not st:
                    continue
                st["count"] -= 1
                if st["count"] == 0:
                    tgt, attr = key
                    try:
                        restore_attribute(tgt, attr, st["stored"])
                    finally:
                        _PATCH_STATE.pop(key, None)


# ------------------------------------------------------------------------------
# Discovery
# ------------------------------------------------------------------------------


def _import_tree(
    root_dir: Path, pkg_prefix: str, *, skip: Collection[str] = ()
) -> None:
    """Import every module below a folder. ``skip`` names direct subfolders."""
    modules = []
    # The file scan also finds modules in folders without an __init__.py.
    for py in sorted(root_dir.rglob("*.py")):
        if py.name in {"plugin_system.py", "__init__.py"}:
            continue
        parts = py.relative_to(root_dir).with_suffix("").parts
        if parts[0] not in skip:
            modules.append(".".join((pkg_prefix, *parts)))

    # A second attempt helps modules that depend on one further down the list.
    for attempt in ("first", "second"):
        failed = []
        for module in modules:
            try:
                importlib.import_module(module)
            except Exception as exc:
                failed.append(module)
                # Surface import problems loudly so you can spot why a tree
                # didn't load.
                logger.warning(
                    "Skipping import of %s due to error in the %s attempt: %s",
                    module,
                    attempt,
                    exc,
                    exc_info=True,
                )
        modules = failed


def import_conversion_plugins() -> None:
    """Import the plugins that an export can need.

    These are the plugins for JAX and for the installed libraries. The examples
    are material for tests and documentation, so exports do not load them.
    """
    global _conversion_plugins_imported
    if _conversion_plugins_imported:
        return
    _import_tree(
        _PLUGINS_DIR,
        "jax2onnx.plugins",
        skip={"examples", *(x for x in OPTIONAL_LIBRARIES if not is_usable(x))},
    )
    _conversion_plugins_imported = True


def import_all_plugins() -> None:
    """Import every plugin and every example, so that all of them register."""
    global _already_imported_plugins
    if _already_imported_plugins:
        return
    import_conversion_plugins()
    _import_tree(_PLUGINS_DIR / "examples", "jax2onnx.plugins.examples")
    _already_imported_plugins = True
