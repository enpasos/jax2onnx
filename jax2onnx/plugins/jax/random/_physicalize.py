# jax2onnx/plugins/jax/random/_physicalize.py

"""Replace typed PRNG keys in a JAXPR by their ``uint32[..., 2]`` key data.

Typed keys (``jax.random.key``, ``wrap_key_data``, Flax NNX ``Rngs``) give
values with an extended ``key<fry>`` dtype. Structural operations on them,
such as ``slice`` after ``split(key)[1]``, have no ONNX dtype. In every
``prng_mode`` the converter re-traces the JAXPR so that keys travel as key
data:

* ``random_wrap`` / ``random_unwrap`` / ``random_clone`` become no-ops;
* the placeholder of a key that only another branch of ``cond`` creates is zero;
* typed keys that the function captured, for example from a closure or a
  model's state, are replaced by their key data before the re-trace;
* ``random_bits``, ``random_split``, ``random_fold_in`` and ``random_seed``,
  the samplers that ``prng_mode="onnx"`` binds as primitives of their own,
  ``@onnx_function`` calls and higher-order primitives other than control flow,
  such as ``shard_map``, wrap their key operands locally and unwrap key
  results. Their bodies keep typed keys; a ``shard_map`` body can use mesh
  axes and cannot be re-traced on its own;
* ``random_gamma`` and ``random_poisson`` are replaced by the operations that
  JAX samples with;
* other first-order operations on keys run once per key word and stack the
  results along a trailing axis, two words for ``threefry2x32`` keys and four
  for ``rbg`` keys;
* calls are inlined, and the bodies of ``scan``, ``while``, ``cond`` and
  ``lax.fori_loop`` are re-traced the same way.

Everything else stays as it is. New operations keep the named scopes and the source
line of the operation that they replace.
"""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial
from typing import Any, Callable, Final, Sequence

import jax
from jax import lax

from jax2onnx._compat.jax import (
    ClosedJaxpr,
    Jaxpr,
    Literal,
    bind_eqn_primitive,
    prng_impl,
    random_sampler,
    traced_like,
)
from jax2onnx.converter.name_scopes import body_scopes
from jax2onnx.plugins.plugin_system import ONNX_FUNCTION_PRIMITIVE_PREFIX

_KEY_PRIMITIVES: Final[frozenset[str]] = frozenset(
    {
        "random_bits",
        "random_split",
        "random_fold_in",
        "random_seed",
        # Samplers bound by the plugins in prng_mode="onnx".
        "jax.random.bernoulli",
        "jax.random.categorical",
        "jax.random.normal",
    }
)
# Control flow whose bodies are re-traced so that keys can be carried.
_RETRACED_BODY_PRIMITIVES: Final[frozenset[str]] = frozenset(
    {"cond", "scan", "while", "lax.fori_loop"}
)
_PASSTHROUGH_PRIMITIVES: Final[frozenset[str]] = frozenset(
    {"random_wrap", "random_unwrap", "random_clone"}
)
_PLACEHOLDER_PRIMITIVES: Final[frozenset[str]] = frozenset({"empty", "empty2"})
_INLINE_PRIMITIVES: Final[frozenset[str]] = frozenset(
    {
        "pjit",
        "jit",
        "closed_call",
        "eval_jaxpr",  # the name of closed_call since JAX 0.12
        "core_call",
        "custom_jvp_call",
        "custom_vjp_call",
        "custom_vjp_call_jaxpr",
        "remat2",
    }
)


def _wraps_keys_locally(name: str, params: dict[str, Any]) -> bool:
    if name in _KEY_PRIMITIVES or name.startswith(ONNX_FUNCTION_PRIMITIVE_PREFIX):
        return True
    if name in _RETRACED_BODY_PRIMITIVES or name in _INLINE_PRIMITIVES:
        return False
    return any(_jaxpr_has_keys(_open(sub)) for sub in _sub_jaxprs(params))


def _open(jaxpr: Any) -> Jaxpr:
    """The open JAXPR of ``jaxpr``; JAX 0.12 merged ``ClosedJaxpr`` into ``Jaxpr``."""
    inner = jaxpr.jaxpr if isinstance(jaxpr, ClosedJaxpr) else jaxpr
    return jaxpr if inner is jaxpr else inner


def _is_key_aval(aval: Any) -> bool:
    dtype = getattr(aval, "dtype", None)
    if dtype is None:
        return False
    try:
        return bool(jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key))
    except TypeError:
        return False


def _physical_spec(aval: Any) -> jax.ShapeDtypeStruct:
    if _is_key_aval(aval):
        data = jax.eval_shape(
            jax.random.key_data,
            jax.ShapeDtypeStruct(aval.shape, aval.dtype),
        )
        return jax.ShapeDtypeStruct(data.shape, data.dtype)
    return jax.ShapeDtypeStruct(
        aval.shape, aval.dtype, weak_type=bool(getattr(aval, "weak_type", False))
    )


def _is_key(var: Any) -> bool:
    return _is_key_aval(getattr(var, "aval", None))


def _jaxpr_has_keys(jaxpr: Jaxpr) -> bool:
    variables = (*jaxpr.constvars, *jaxpr.invars, *jaxpr.outvars)
    return any(map(_is_key, variables)) or any(map(_eqn_has_keys, jaxpr.eqns))


def _eqn_has_keys(eqn: Any) -> bool:
    return any(map(_is_key, (*eqn.invars, *eqn.outvars))) or any(
        _jaxpr_has_keys(_open(sub)) for sub in _sub_jaxprs(eqn.params)
    )


def _sub_jaxprs(params: dict[str, Any]) -> list[Any]:
    found: list[Any] = []
    for value in params.values():
        items = value if isinstance(value, (tuple, list)) else (value,)
        found.extend(item for item in items if isinstance(item, (ClosedJaxpr, Jaxpr)))
    return found


def _word(x: Any, index: int) -> Any:
    return lax.index_in_dim(x, index, axis=-1, keepdims=False)


def _stack_words(words: Sequence[Any]) -> Any:
    axis = len(words[0].shape)
    return lax.concatenate([lax.expand_dims(w, (axis,)) for w in words], axis)


def _key_words(aval: Any) -> int:
    """Number of ``uint32`` words in one key of the extended dtype of ``aval``."""
    return int(_physical_spec(aval).shape[-1])


def _bind(eqn: Any, args: Sequence[Any], params: dict[str, Any]) -> list[Any]:
    out = bind_eqn_primitive(eqn, args, params)
    return list(out) if eqn.primitive.multiple_results else [out]


def _sampler_body(eqn: Any) -> ClosedJaxpr | None:
    """The operations of a sampling primitive that JAX expands when it compiles."""
    sampler = random_sampler(eqn.primitive.name)
    if sampler is None:
        return None
    params = {k: v for k, v in eqn.params.items() if k != "out_sharding"}
    specs = [jax.ShapeDtypeStruct(v.aval.shape, v.aval.dtype) for v in eqn.invars]
    body: ClosedJaxpr = jax.make_jaxpr(partial(sampler, **params))(*specs)
    return body


def _physicalize_param(value: Any) -> Any:
    if isinstance(value, ClosedJaxpr):
        return physicalize_closed_jaxpr(value)
    if isinstance(value, Jaxpr):
        # JAX 0.10: an open body, such as the one of lax.fori_loop.
        if not _jaxpr_has_keys(value):
            return value
        if not value.constvars:
            closed = physicalize_closed_jaxpr(ClosedJaxpr(value, ()))
            if not closed.consts:
                return closed.jaxpr
        raise NotImplementedError(
            "cannot rewrite an open JAXPR that carries typed PRNG keys and " "constants"
        )
    if isinstance(value, tuple):
        return tuple(_physicalize_param(v) for v in value)
    if isinstance(value, list):
        return [_physicalize_param(v) for v in value]
    return value


def _physical_constant(value: Any, aval: Any) -> Any:
    """Key data of a captured typed key; any other constant is returned as is.

    The key is concrete, so its data is computed here. Staging the conversion
    into the re-trace would leave the typed key behind as a constant of the
    new JAXPR.
    """
    if not _is_key_aval(aval):
        return value
    with jax.ensure_compile_time_eval():
        return jax.random.key_data(value)


def _eval(jaxpr: Jaxpr, consts: Sequence[Any], args: Sequence[Any]) -> list[Any]:
    env: dict[Any, Any] = {}

    def read(var: Any) -> Any:
        if isinstance(var, Literal):
            return _physical_constant(var.val, var.aval)
        return env[var]

    for var, const in zip(jaxpr.constvars, consts):
        env[var] = _physical_constant(const, var.aval)
    for var, arg in zip(jaxpr.invars, args):
        env[var] = arg

    for eqn in jaxpr.eqns:
        with traced_like(eqn):
            outs = _eval_eqn(eqn, [read(v) for v in eqn.invars])
        env.update(zip(eqn.outvars, outs))

    return [read(v) for v in jaxpr.outvars]


def _eval_eqn(eqn: Any, ins: list[Any]) -> list[Any]:
    if not _eqn_has_keys(eqn):
        return _bind(eqn, ins, dict(eqn.params))

    name = eqn.primitive.name
    in_keys = [_is_key(v) for v in eqn.invars]
    out_keys = [_is_key(v) for v in eqn.outvars]

    if name in _PASSTHROUGH_PRIMITIVES:
        return ins
    if name in _PLACEHOLDER_PRIMITIVES:
        spec = _physical_spec(eqn.outvars[0].aval)
        return [lax.full(spec.shape, 0, spec.dtype)]
    if (body := _sampler_body(eqn)) is not None:
        return _eval(body.jaxpr, body.consts, ins)
    if _wraps_keys_locally(name, eqn.params):
        wrapped = [
            jax.random.wrap_key_data(x, impl=prng_impl(v.aval.dtype)) if k else x
            for x, v, k in zip(ins, eqn.invars, in_keys)
        ]
        raw = _bind(eqn, wrapped, dict(eqn.params))
        return [jax.random.key_data(r) if k else r for r, k in zip(raw, out_keys)]
    if name in _INLINE_PRIMITIVES and _sub_jaxprs(eqn.params):
        sub = next(
            p
            for key in ("jaxpr", "call_jaxpr", "fun_jaxpr")
            if (p := eqn.params.get(key)) is not None
        )
        consts = sub.consts if isinstance(sub, ClosedJaxpr) else ()
        with ExitStack() as scopes:
            for scope in body_scopes(eqn):
                scopes.enter_context(jax.named_scope(scope))
            return _eval(_open(sub), consts, ins)
    if _sub_jaxprs(eqn.params):
        params = {k: _physicalize_param(v) for k, v in eqn.params.items()}
        return _bind(eqn, ins, params)

    key_aval = next(v.aval for v in (*eqn.invars, *eqn.outvars) if _is_key(v))
    per_word = [
        _bind(
            eqn,
            [_word(x, index) if k else x for x, k in zip(ins, in_keys)],
            dict(eqn.params),
        )
        for index in range(_key_words(key_aval))
    ]
    return [
        _stack_words([word[j] for word in per_word]) if k else per_word[0][j]
        for j, k in enumerate(out_keys)
    ]


def physicalize_closed_jaxpr(closed: ClosedJaxpr) -> ClosedJaxpr:
    """Return ``closed`` with typed PRNG keys replaced by key data."""
    if not _jaxpr_has_keys(closed.jaxpr):
        return closed
    specs = [_physical_spec(v.aval) for v in closed.jaxpr.invars]
    fn: Callable[..., list[Any]] = lambda *args: _eval(  # noqa: E731
        closed.jaxpr, closed.consts, args
    )
    result: ClosedJaxpr = jax.make_jaxpr(fn)(*specs)
    return result
