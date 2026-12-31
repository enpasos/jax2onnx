# jax2onnx/_compat/jax.py

"""Compatibility helpers for JAX APIs that are moving across releases."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, ContextManager, Final, cast

import jax
from jax import core as jax_core
from jax import export as jax_export
import numpy as np

try:  # JAX 0.10+ exposes this through jax.errors.
    from jax.errors import InconclusiveDimensionOperation
except ImportError:  # pragma: no cover - compatibility with older JAX versions
    from jax.core import InconclusiveDimensionOperation
from jax.extend import core as jax_core_ext
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn, Primitive, jaxpr_as_fun
from jax.extend.core import primitives as jax_primitives
from jax.interpreters import ad, batching, partial_eval

try:
    from jax.dtypes import TypePromotionError
except ImportError:  # JAX 0.8 exposes the same exception only internally.
    from jax._src.dtypes import TypePromotionError

AbstractValue = jax_core.AbstractValue
ShapedArray = jax_core.ShapedArray
Tracer = jax_core.Tracer
Var = jax_core_ext.Var
try:
    DropVar = jax_core_ext.DropVar
except AttributeError:  # pragma: no cover - compatibility with older JAX versions
    DropVar = jax_core.DropVar


# The type of a size that is unknown at export, such as ``N`` or ``2*N + 1``.
SymbolicSize: type[Any] = type(jax_export.symbolic_shape("N")[0])


def fresh_var_like(
    var: Any,
    *,
    dtype: np.dtype[Any] | None = None,
    shape: tuple[Any, ...] | None = None,
) -> Any:
    """Return a fresh ``Var`` while preserving supported quantization metadata.

    With ``dtype`` or ``shape``, the new variable holds an array of another kind.

    JAX 0.11 reduced ``Var`` construction to the abstract value alone. Older
    supported releases expose optional quantization metadata on both the value
    and constructor, so forward only fields that exist on the active object.
    """

    metadata = {
        name: getattr(var, name)
        for name in ("initial_qdd", "final_qdd")
        if hasattr(var, name)
    }
    aval = var.aval if dtype is None else var.aval.update(dtype=dtype, weak_type=False)
    if shape is not None:
        aval = aval.update(shape=shape)
    return Var(aval, **metadata)


def trace_decomposition(
    decomposition: Callable[..., Any],
    in_avals: Sequence[Any],
    params: Mapping[str, Any],
) -> ClosedJaxpr:
    """Trace an array decomposition without materializing its operands.

    Preserve weak scalar types: recreating inputs from shape and dtype alone
    changes JAX's promotion rules inside a decomposition.
    """

    if any(not isinstance(aval, ShapedArray) for aval in in_avals):
        raise NotImplementedError("JAX decompositions require array operands")
    inputs = [
        jax.ShapeDtypeStruct(aval.shape, aval.dtype, weak_type=aval.weak_type)
        for aval in in_avals
    ]
    return cast(ClosedJaxpr, jax.make_jaxpr(partial(decomposition, **params))(*inputs))


def call_hi_primitive_jaxpr(eqn: JaxprEqn) -> ClosedJaxpr:
    """Expand JAX 0.12's pure array HiPrim calls with JAX's flattening rules."""

    hi_primitive = eqn.params["_prim"]
    if eqn.effects or hi_primitive.effects:
        raise NotImplementedError("Effectful call_hi_primitive is not supported")
    decomposition = getattr(eqn.primitive, "to_lojax", None)
    if not callable(decomposition):
        raise NotImplementedError("call_hi_primitive requires JAX's to_lojax rule")
    closed = trace_decomposition(
        decomposition, [var.aval for var in eqn.invars], eqn.params
    )
    if closed.effects:
        raise NotImplementedError("Effectful call_hi_primitive is not supported")
    for original, expanded in (
        (eqn.invars, closed.jaxpr.invars),
        (eqn.outvars, closed.jaxpr.outvars),
    ):
        if len(original) != len(expanded) or any(
            outer.aval != inner.aval for outer, inner in zip(original, expanded)
        ):
            raise ValueError("call_hi_primitive decomposition changed its signature")
    return closed


def polynomial_decomposition(*args: Any, **params: Any) -> Any:
    """Use the reference decomposition when JAX emits ``polynomial``."""

    from jax._src.lax import lax as lax_internal

    # JAX 0.12.1 renamed the private ``_polynomial_lower``.
    decomposition = getattr(lax_internal, "polynomial_lower", None)
    if decomposition is None:
        decomposition = getattr(lax_internal, "_polynomial_lower")
    return cast(Callable[..., Any], decomposition)(*args, **params)


def _resolve_literal_type() -> type[Any]:
    literal_type = getattr(jax_core_ext, "Literal", None)
    if isinstance(literal_type, type):
        return cast(type[Any], literal_type)
    literal_type = getattr(jax_core, "Literal", None)
    if isinstance(literal_type, type):
        return cast(type[Any], literal_type)
    from jax._src import core as jax_core_src

    return cast(type[Any], jax_core_src.Literal)


if TYPE_CHECKING:
    from jax.extend.core import Literal as Literal
else:
    Literal = _resolve_literal_type()


def _resolve_concrete_or_error() -> Callable[..., Any]:
    # JAX 0.11 removed ``jax.core.concrete_or_error`` in favour of the
    # ``jax.extend.core`` re-export.
    fn = getattr(jax_core_ext, "concrete_or_error", None)
    if callable(fn):
        return cast(Callable[..., Any], fn)
    return cast(Callable[..., Any], getattr(jax_core, "concrete_or_error"))


concrete_or_error: Callable[..., Any] = _resolve_concrete_or_error()


def current_trace() -> object:
    """The trace that records operations now; it has no public name."""
    from jax._src import core as jax_core_src

    return jax_core_src.trace_ctx.trace


def in_trace(trace: object) -> ContextManager[None]:
    """Let ``trace`` record the operations, although another one is running."""
    # JAX before 0.10 has the function only in ``jax.core``.
    provider = jax_core_ext if hasattr(jax_core_ext, "set_current_trace") else jax_core
    return cast("ContextManager[None]", getattr(provider, "set_current_trace")(trace))


def _resolve_new_jaxpr_eqn() -> Callable[..., Any]:
    # JAX 0.11 removed ``jax.core.new_jaxpr_eqn``; ``jax.extend.core`` carries it.
    fn = getattr(jax_core_ext, "new_jaxpr_eqn", None)
    if callable(fn):
        return cast(Callable[..., Any], fn)
    return cast(Callable[..., Any], getattr(jax_core, "new_jaxpr_eqn"))


new_jaxpr_eqn: Callable[..., Any] = _resolve_new_jaxpr_eqn()


def _resolve_abstract_token() -> type[Any]:
    # ``AbstractToken`` sits on ``jax.core`` up to JAX 0.10 and moved to
    # ``jax.extend.core``; JAX 0.11 dropped the ``jax.core`` alias.
    token = getattr(jax_core_ext, "AbstractToken", None)
    if isinstance(token, type):
        return cast(type[Any], token)
    return cast(type[Any], getattr(jax_core, "AbstractToken"))


AbstractToken: type[Any] = _resolve_abstract_token()


def scan_arity(params: Any, total_invars: int) -> tuple[int, int, int]:
    """Return ``(num_consts, num_carry, num_xs)`` for a ``scan`` equation.

    JAX 0.11 dropped the ``num_consts``/``num_carry`` scan params in favour of
    ``ft_in``, a ``(consts, carry, xs)`` triple whose entries carry one item per
    operand. Older releases only expose the integer counts.
    """

    ft_in = params.get("ft_in")
    if ft_in is not None:
        # ``ft_in`` is a flat tree: iterating it yields leaves. ``unpack()``
        # splits it into the ``(consts, carry, xs)`` groups, as JAX's own scan
        # rules do. That covers a tuple of groups, a pytree whose groups can be
        # nested (a transposed scan), and a tree filtered by dead-code
        # elimination; ``len`` of a group counts its leaves.
        groups = ft_in.unpack()
        if len(groups) != 3:
            raise ValueError(f"Unexpected scan ft_in arity: {len(groups)}")
        num_consts, num_carry, num_xs = (len(group) for group in groups)
    else:
        num_carry = int(params.get("num_carry", 0))
        num_consts = int(params.get("num_consts", 0) or 0)
        num_xs = int(params.get("num_xs", total_invars - num_carry - num_consts))
    if num_xs < 0 or (num_consts + num_carry + num_xs) != total_invars:
        raise ValueError(
            "Inconsistent Scan arity: expected consts/carry/scan to match jaxpr invars"
        )
    return num_consts, num_carry, num_xs


def atom_position(atoms: Sequence[Any], atom: Any) -> int | None:
    """The first position of ``atom`` in ``atoms``."""
    # Atoms are compared by identity, because a Literal may not be hashable.
    return next((i for i, other in enumerate(atoms) if other is atom), None)


def _unchanged_operand(eqn: JaxprEqn, index: int) -> Any | None:
    """The operand that ``eqn`` returns unchanged as its result ``index``."""
    name, params = eqn.primitive.name, eqn.params
    if name in ("copy", "copy_p", "device_put", "name", "optimization_barrier"):
        return eqn.invars[index]
    if name == "cond":
        bodies, offset = list(params["branches"]), 1
    elif name == "while":
        bodies, offset = [params["body_jaxpr"]], int(params["cond_nconsts"])
    else:
        body = params.get("jaxpr", params.get("call_jaxpr"))
        bodies, offset = [body], 0
    sources: set[int | None] = set()
    for body in bodies:
        inner = getattr(body, "jaxpr", body)
        if not isinstance(inner, Jaxpr) or index >= len(inner.outvars):
            return None
        source = forwarded_atom(inner, inner.outvars[index])
        sources.add(atom_position(inner.invars, source))
    operand = sources.pop()
    if operand is None or sources:
        return None
    if name == "while" and operand != int(params["body_nconsts"]) + index:
        return None  # The loop rotates its state.
    if name == "scan":
        constants, carried, _ = scan_arity(params, len(eqn.invars))
        is_carry = index < carried
        if operand != constants + index if is_carry else operand < constants + carried:
            return None  # A rotated state, or one value repeated for every step.
    return eqn.invars[offset + operand]


def forwarded_atoms(jaxpr: Jaxpr, atoms: Sequence[Any]) -> list[Any]:
    """Follow ``atoms`` through the equations of ``jaxpr`` that only pass them on.

    Return for each the first input, constant, literal or computed variable that has
    its value. Calls such as ``jit`` and ``checkpoint`` return state that they do
    not change.
    """
    producers = {
        id(var): (eqn, index)
        for eqn in jaxpr.eqns
        for index, var in enumerate(eqn.outvars)
    }

    def followed(atom: Any) -> Any:
        while (producer := producers.get(id(atom))) is not None:
            operand = _unchanged_operand(*producer)
            if operand is None:
                break
            atom = operand
        return atom

    return [followed(atom) for atom in atoms]


def forwarded_atom(jaxpr: Jaxpr, atom: Any) -> Any:
    """Follow one atom as ``forwarded_atoms`` does."""
    return forwarded_atoms(jaxpr, [atom])[0]


def live_equations(jaxpr: Jaxpr, results: int) -> list[JaxprEqn]:
    """Return the equations that the first ``results`` results depend on."""
    used = [position < results for position in range(len(jaxpr.outvars))]
    live, _ = partial_eval.dce_jaxpr(jaxpr, used)
    return cast(list[JaxprEqn], live.eqns)


def constant_atom(closed: ClosedJaxpr, atom: Any) -> tuple[bool, Any]:
    """Whether ``atom`` is a constant of ``closed``, and its value."""
    if isinstance(atom, Literal):
        return True, np.asarray(atom.val, dtype=atom.aval.dtype)
    position = atom_position(closed.jaxpr.constvars, atom)
    return (False, None) if position is None else (True, closed.consts[position])


def computed_constant(closed: ClosedJaxpr, atom: Any) -> tuple[bool, Any]:
    """Whether ``atom`` depends on no input of ``closed``, and its value."""
    jaxpr = closed.jaxpr.replace(outvars=[atom])
    equations = live_equations(jaxpr, 1)
    used = {id(atom), *(id(variable) for eqn in equations for variable in eqn.invars)}
    if any(id(variable) in used for variable in jaxpr.invars):
        return False, None
    constant = ClosedJaxpr(jaxpr.replace(eqns=equations, invars=[]), closed.consts)
    with jax.ensure_compile_time_eval():
        (value,) = jaxpr_as_fun(constant)()
    return True, value


def lax_special_function(name: str) -> Callable[..., jax.Array] | None:
    """Return the ``lax`` operations with which JAX computes a special function.

    JAX compiles primitives such as ``igamma`` from Python implementations that
    are not public. The result computes half precision in float32, as JAX does.
    It is None if this JAX version leaves the function to the compiler.
    """
    from jax._src.lax import special

    implementation = getattr(special, f"{name}_impl", None)
    if implementation is None:
        return None
    if "dtype" in inspect.signature(implementation).parameters:
        implementation = special._up_and_broadcast(implementation)
    return cast(Callable[..., jax.Array], implementation)


def own_implementation(primitive: Primitive) -> Callable[..., Any] | None:
    """The JAX operations that compute ``primitive``, or ``None`` if XLA compiles it."""
    from jax._src import dispatch

    implementation = vars(primitive).get("impl")
    if getattr(implementation, "func", None) is dispatch.apply_primitive:
        # JAX compiles a sparse primitive from a function next to it.
        storage = primitive.name.partition("_")[0]
        module = sys.modules.get(f"jax.experimental.sparse.{storage}")
        implementation = getattr(module, f"_{primitive.name}_impl", None)
    return cast(Callable[..., Any] | None, implementation)


def random_sampler(name: str) -> Callable[..., jax.Array] | None:
    """Return the JAX operations behind a sampling primitive such as ``random_gamma``.

    The result takes the typed keys and the parameters of the primitive. It is
    None if ``name`` is not a primitive that JAX samples with a Python function.
    """
    if name not in ("random_gamma", "random_poisson"):
        return None
    from jax._src import random

    # JAX 0.10 turned the module into a package.
    module = random.core if hasattr(random, "__path__") else random
    distribution = name.removeprefix("random")
    implementation = getattr(module, f"{distribution}_impl_local", None) or getattr(
        module, f"{distribution}_impl"
    )
    if name == "random_gamma":
        # Sample all elements in one loop, as compiled code does.
        implementation = partial(implementation, use_vmap=True)
    return cast(Callable[..., jax.Array], implementation)


def as_weakly_typed(value: Any) -> Any:
    """Return the array ``value`` with a dtype that yields to other dtypes."""
    primitive = jax_primitives.convert_element_type_p
    return primitive.bind(value, new_dtype=value.dtype, weak_type=True, sharding=None)


def dim_constant(value: int) -> Any:
    """Return a symbolic dimension constant when the active JAX exposes one."""

    dim_constant_fn = getattr(jax_core, "dim_constant", None)
    if callable(dim_constant_fn):
        return dim_constant_fn(value)
    return value


def batching_rule(primitive: Primitive) -> Callable[..., Any] | None:
    """The rule of ``primitive``, called with the axis, the operands and their axes.

    Older JAX versions keep the rules without the axis in a dictionary of their own.
    """

    rule: Callable[..., Any] | None = batching.fancy_primitive_batchers.get(primitive)
    if rule is not None or not isinstance(batching.primitive_batchers, dict):
        return rule
    plain: Callable[..., Any] | None = batching.primitive_batchers.get(primitive)
    if plain is None:
        return None

    # Primitives can have parameters with names such as ``axes``.
    def rule_with_axis(_axis: Any, operands: Any, axes: Any, /, **params: Any) -> Any:
        if any(axis is not NOT_MAPPED for axis in axes):
            return plain(operands, axes, **params)
        # JAX does not call a plain rule if no operand is mapped.
        results = primitive.bind(*operands, **params)
        if primitive.multiple_results:
            return results, [NOT_MAPPED] * len(results)
        return results, NOT_MAPPED

    return rule_with_axis


def ensure_batching_not_mapped_attr() -> Any:
    """Expose the legacy ``batching.not_mapped`` name when JAX uses ``None``."""

    try:
        return batching.not_mapped
    except AttributeError:
        setattr(batching, "not_mapped", None)
        return None


NOT_MAPPED: Any = ensure_batching_not_mapped_attr()


def is_mapped(value: object) -> bool:
    """Whether ``value`` has an axis of the ``jax.vmap`` that computes it.

    JAX does not export the class of these tracers.
    """

    return getattr(value, "batch_dim", None) is not None


def explicit_x64_dtypes(mode: str) -> ContextManager[None]:
    """Scope JAX's explicit-64-bit policy, not currently re-exported publicly."""
    from jax._src import config as jax_config

    return cast(ContextManager[None], jax_config.explicit_x64_dtypes(mode))


def canonicalize_precision(precision: Any) -> Any:
    """Resolve explicit precision and the effective JAX matmul default."""
    from jax._src.lax import lax as lax_internal

    return lax_internal.canonicalize_precision(precision)


@contextmanager
def preserve_precision_globals() -> Iterator[None]:
    """Restore source mutations without overriding active JAX precision scopes."""
    from jax._src import config as jax_config

    states = (
        ("jax_enable_x64", jax_config.enable_x64),
        ("jax_default_matmul_precision", jax_config.default_matmul_precision),
        ("jax_explicit_x64_dtypes", jax_config.explicit_x64_dtypes),
        ("jax_numpy_dtype_promotion", jax_config.numpy_dtype_promotion),
    )
    originals = [(name, state, state.get_global()) for name, state in states]
    try:
        yield
    finally:
        for name, state, original in originals:
            if state.get_global() != original:
                jax.config.update(name, original)


def bind_eqn_primitive(eqn: JaxprEqn, args: Sequence[Any], params: Any) -> Any:
    """Bind ``eqn``'s primitive to ``args`` with ``params``, as ``eval_jaxpr`` does.

    ``get_bind_params`` turns the body of ``shard_map`` and other call
    primitives into what ``bind`` expects. JAX 0.12 returns only the bind
    parameters; older releases also return functions that precede the operands.
    """
    bind_params = eqn.primitive.get_bind_params(params)
    if isinstance(bind_params, tuple):
        subfuns, bind_params = bind_params
        return eqn.primitive.bind(*subfuns, *args, **bind_params)
    return eqn.primitive.bind(*args, **bind_params)


def named_scopes(eqn: JaxprEqn) -> tuple[str, ...]:
    """Names of the ``jax.named_scope`` contexts that ``eqn`` was traced in.

    The stack also holds transformations such as ``vmap``, which are left out.
    """
    return tuple(
        entry.name
        for entry in eqn.source_info.name_stack.stack
        if type(entry).__name__ == "Scope"
    )


def traced_like(eqn: JaxprEqn) -> ContextManager[Any]:
    """Trace operations that replace ``eqn`` with its named scopes and source line."""
    from jax._src import source_info_util

    source = eqn.source_info
    scopes = source_info_util.current_name_stack() + source.name_stack
    return cast(
        ContextManager[Any],
        source_info_util.user_context(source.traceback, name_stack=scopes),
    )


def outside_named_scopes() -> ContextManager[Any]:
    """Trace a function on its own, without the names of the surrounding scopes."""
    from jax._src import source_info_util

    return cast(ContextManager[Any], source_info_util.reset_name_stack())


def called_function(eqn: JaxprEqn) -> tuple[str, ...]:
    """The function that a call such as ``jit`` runs, for example ``("silu()",)``."""
    name = eqn.params.get("name")
    if not isinstance(name, str) or not {"jaxpr", "call_jaxpr"} & eqn.params.keys():
        return ()
    # Flax Linen compiles a function ``core_fn`` for ``nn.jit``.
    if name in ("__call__", "core_fn") or not name.strip("_").isidentifier():
        return ()
    return (f"{name}()",)


def bodies(eqn: JaxprEqn) -> Iterator[tuple[Jaxpr, Sequence[Any]]]:
    """The JAXPRs inside ``eqn``, such as the branches of ``cond``, with constants."""
    for param in eqn.params.values():
        for entry in param if isinstance(param, (tuple, list)) else (param,):
            body = getattr(entry, "jaxpr", entry)
            if isinstance(body, Jaxpr):
                yield body, getattr(entry, "consts", ())


_LONG_TYPES: Final[frozenset[np.dtype[Any]]] = frozenset(
    map(np.dtype, (np.float64, np.int64, np.uint64, np.complex128))
)


def _are_long(atoms: Iterable[Any]) -> bool:
    return any(getattr(atom.aval, "dtype", None) in _LONG_TYPES for atom in atoms)


def equation_has_long_types(eqn: JaxprEqn) -> bool:
    """Whether ``eqn``, or a JAXPR inside of it, has a type of JAX's x64 mode."""
    return _are_long((*eqn.invars, *eqn.outvars)) or any(
        has_long_types(body) for body, _ in bodies(eqn)
    )


def has_long_types(jaxpr: Jaxpr) -> bool:
    """Whether a value in ``jaxpr`` has a type of JAX's x64 mode."""
    return _are_long((*jaxpr.constvars, *jaxpr.invars, *jaxpr.outvars)) or any(
        map(equation_has_long_types, jaxpr.eqns)
    )


def prng_impl(dtype: Any) -> Any:
    """Generator implementation behind a typed PRNG key dtype, or ``None``.

    JAX keeps it on the private ``_impl`` attribute of the key dtype. Its
    ``name`` is ``threefry2x32`` for JAX's default generator.
    """
    return getattr(dtype, "_impl", None)


def _resolve_definitely_equal_shape() -> Callable[[Any, Any], bool]:
    try:  # Prefer the internal helper when available (moved in newer JAX versions).
        from jax._src import core as jax_core_src

        return cast(Callable[[Any, Any], bool], jax_core_src.definitely_equal_shape)
    except Exception:  # pragma: no cover - fallback for older/older-stub JAX
        try:
            return cast(
                Callable[[Any, Any], bool],
                getattr(jax_core, "definitely_equal_shape"),
            )
        except Exception:  # pragma: no cover - minimal fallback

            def fallback(s1: Any, s2: Any) -> bool:
                if len(s1) != len(s2):
                    return False
                for d1, d2 in zip(s1, s2):
                    if d1 is d2:
                        continue
                    try:
                        if d1 != d2:
                            return False
                    except Exception:
                        return False
                return True

            return fallback


definitely_equal_shape: Callable[[Any, Any], bool] = _resolve_definitely_equal_shape()


def named_axis_size(name: object) -> Any:
    """Return the size of a named ``vmap`` axis, which may be symbolic.

    The public ``jax.lax.axis_size`` converts the size to a Python integer and
    therefore fails for a symbolic batch.
    """
    from jax._src import core as jax_core_src

    return jax_core_src.get_axis_env().axis_size(name)


def resize_implementation() -> Callable[..., jax.Array] | None:
    """The function behind ``jax.image.resize``, without its checks of the method.

    It takes ``(image, shape, method, antialias, precision)``.
    """
    try:
        from jax._src.image import scale
    except ImportError:
        return None
    return getattr(scale, "_resize", None)


__all__ = [
    "AbstractToken",
    "AbstractValue",
    "ClosedJaxpr",
    "DropVar",
    "InconclusiveDimensionOperation",
    "Jaxpr",
    "JaxprEqn",
    "Literal",
    "NOT_MAPPED",
    "Primitive",
    "ShapedArray",
    "SymbolicSize",
    "Tracer",
    "TypePromotionError",
    "Var",
    "ad",
    "as_weakly_typed",
    "atom_position",
    "batching",
    "batching_rule",
    "bind_eqn_primitive",
    "bodies",
    "call_hi_primitive_jaxpr",
    "called_function",
    "canonicalize_precision",
    "computed_constant",
    "concrete_or_error",
    "constant_atom",
    "current_trace",
    "definitely_equal_shape",
    "dim_constant",
    "ensure_batching_not_mapped_attr",
    "equation_has_long_types",
    "explicit_x64_dtypes",
    "forwarded_atom",
    "forwarded_atoms",
    "fresh_var_like",
    "has_long_types",
    "is_mapped",
    "jax_core",
    "jax_core_ext",
    "jaxpr_as_fun",
    "lax_special_function",
    "live_equations",
    "named_axis_size",
    "named_scopes",
    "new_jaxpr_eqn",
    "outside_named_scopes",
    "own_implementation",
    "polynomial_decomposition",
    "preserve_precision_globals",
    "prng_impl",
    "random_sampler",
    "resize_implementation",
    "scan_arity",
    "trace_decomposition",
    "traced_like",
]
