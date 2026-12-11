# jax2onnx/plugins/jax/random/_physicalize.py

"""Replace typed PRNG keys in a JAXPR by their ``uint32[..., 2]`` key data.

Typed keys (``jax.random.key``, ``wrap_key_data``, Flax NNX ``Rngs``) give
values with an extended ``key<fry>`` dtype. Structural operations on them,
such as ``slice`` after ``split(key)[1]``, have no ONNX dtype. With
``prng_mode="threefry"`` the converter re-traces the JAXPR so that keys travel
as key data:

* ``random_wrap`` / ``random_unwrap`` / ``random_clone`` become no-ops;
* typed keys that the function captured, for example from a closure or a
  model's state, are replaced by their key data before the re-trace;
* ``random_bits``, ``random_split``, ``random_fold_in`` and ``random_seed``
  wrap their key operands locally and unwrap key results;
* other first-order operations on keys run once per key word and stack the
  two results along a trailing axis;
* calls are inlined, and nested JAXPRs (``scan``, ``while``, ``cond``) are
  re-traced the same way.
"""

from __future__ import annotations

from typing import Any, Callable, Final, Sequence

import jax
from jax import lax

from jax2onnx._compat.jax import ClosedJaxpr, Jaxpr, Literal, prng_impl

_KEY_PRIMITIVES: Final[frozenset[str]] = frozenset(
    {"random_bits", "random_split", "random_fold_in", "random_seed"}
)
_PASSTHROUGH_PRIMITIVES: Final[frozenset[str]] = frozenset(
    {"random_wrap", "random_unwrap", "random_clone"}
)
_INLINE_PRIMITIVES: Final[frozenset[str]] = frozenset(
    {
        "pjit",
        "jit",
        "closed_call",
        "core_call",
        "custom_jvp_call",
        "custom_vjp_call",
        "custom_vjp_call_jaxpr",
        "remat",
        "checkpoint",
    }
)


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


def _jaxpr_has_keys(jaxpr: Jaxpr) -> bool:
    for var in (*jaxpr.constvars, *jaxpr.invars, *jaxpr.outvars):
        if _is_key_aval(getattr(var, "aval", None)):
            return True
    for eqn in jaxpr.eqns:
        for var in (*eqn.invars, *eqn.outvars):
            if _is_key_aval(getattr(var, "aval", None)):
                return True
        for sub in _sub_jaxprs(eqn.params):
            if _jaxpr_has_keys(sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub):
                return True
    return False


def _sub_jaxprs(params: dict[str, Any]) -> list[Any]:
    found: list[Any] = []
    for value in params.values():
        items = value if isinstance(value, (tuple, list)) else (value,)
        found.extend(item for item in items if isinstance(item, (ClosedJaxpr, Jaxpr)))
    return found


def _word(x: Any, index: int) -> Any:
    return lax.index_in_dim(x, index, axis=-1, keepdims=False)


def _stack_words(a: Any, b: Any) -> Any:
    axis = len(a.shape)
    return lax.concatenate(
        [lax.expand_dims(a, (axis,)), lax.expand_dims(b, (axis,))], axis
    )


def _bind(eqn: Any, args: Sequence[Any], params: dict[str, Any]) -> list[Any]:
    out = eqn.primitive.bind(*args, **params)
    return list(out) if eqn.primitive.multiple_results else [out]


def _physicalize_param(value: Any) -> Any:
    if isinstance(value, ClosedJaxpr):
        return physicalize_closed_jaxpr(value)
    if isinstance(value, Jaxpr):
        if _jaxpr_has_keys(value):
            raise NotImplementedError(
                "prng_mode='threefry' cannot rewrite an open JAXPR that carries "
                "typed PRNG keys"
            )
        return value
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
        ins = [read(v) for v in eqn.invars]
        name = eqn.primitive.name
        in_keys = [_is_key_aval(getattr(v, "aval", None)) for v in eqn.invars]
        out_keys = [_is_key_aval(v.aval) for v in eqn.outvars]

        if name in _PASSTHROUGH_PRIMITIVES:
            outs = ins
        elif name in _KEY_PRIMITIVES:
            wrapped = [
                jax.random.wrap_key_data(x, impl=prng_impl(v.aval.dtype)) if k else x
                for x, v, k in zip(ins, eqn.invars, in_keys)
            ]
            raw = _bind(eqn, wrapped, dict(eqn.params))
            outs = [jax.random.key_data(r) if k else r for r, k in zip(raw, out_keys)]
        elif name in _INLINE_PRIMITIVES and _sub_jaxprs(eqn.params):
            sub = next(
                p
                for key in ("jaxpr", "call_jaxpr", "fun_jaxpr")
                if (p := eqn.params.get(key)) is not None
            )
            if isinstance(sub, ClosedJaxpr):
                outs = _eval(sub.jaxpr, sub.consts, ins)
            else:
                outs = _eval(sub, (), ins)
        elif _sub_jaxprs(eqn.params):
            params = {k: _physicalize_param(v) for k, v in eqn.params.items()}
            outs = _bind(eqn, ins, params)
        elif any(in_keys) or any(out_keys):
            per_word: list[list[Any]] = []
            for index in (0, 1):
                word_args = [_word(x, index) if k else x for x, k in zip(ins, in_keys)]
                per_word.append(_bind(eqn, word_args, dict(eqn.params)))
            outs = [
                _stack_words(a, b) if k else a
                for a, b, k in zip(per_word[0], per_word[1], out_keys)
            ]
        else:
            outs = _bind(eqn, ins, dict(eqn.params))

        for var, value in zip(eqn.outvars, outs):
            env[var] = value

    return [read(v) for v in jaxpr.outvars]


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
