# jax2onnx/plugins/jax/lax/_reducers.py

"""Reductions with the function and the start value of the caller.

ONNX reduces with sums, products and extrema. ``lax.reduce`` and
``lax.reduce_window`` accept any associative function, also of several arrays.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Final

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import ClosedJaxpr, Jaxpr, JaxprEqn, Literal, jaxpr_as_fun

_ALIASES: Final[dict[str, str]] = {
    "maximum": "max",
    "minimum": "min",
    "bitwise_and": "and",
    "bitwise_or": "or",
    "bitwise_xor": "xor",
    "logical_and": "and",
    "logical_or": "or",
    "logical_xor": "xor",
}

# The functions with an ONNX reduction.
MONOIDS: Final[dict[str, Callable[[Any, Any], jax.Array]]] = {
    "add": lax.add,
    "mul": lax.mul,
    "max": lax.max,
    "min": lax.min,
    "and": lax.bitwise_and,
    "or": lax.bitwise_or,
    "xor": lax.bitwise_xor,
}


def monoid_name(eqn: JaxprEqn) -> str | None:
    """The key in ``MONOIDS`` of the function that ``eqn`` reduces with, if any."""
    jaxpr = eqn.params["jaxpr"]
    if len(jaxpr.eqns) != 1 or len(jaxpr.invars) != 2:
        return None
    (inner,) = jaxpr.eqns
    if set(map(id, inner.invars)) != set(map(id, jaxpr.invars)):
        return None
    if [id(var) for var in inner.outvars] != [id(var) for var in jaxpr.outvars]:
        return None
    name = inner.primitive.name.split(".")[-1]
    name = _ALIASES.get(name, name)
    return name if name in MONOIDS else None


def identity(name: str, dtype: Any) -> np.ndarray:
    """The start value that does not change a result."""
    if name in {"add", "or", "xor"}:
        value: Any = 0
    elif name == "mul":
        value = 1
    elif name == "and":
        value = True if dtype == np.bool_ else np.bitwise_not(np.zeros((), dtype))
    elif dtype == np.bool_:
        value = name == "min"
    elif jnp.issubdtype(dtype, jnp.integer):
        value = jnp.iinfo(dtype).min if name == "max" else jnp.iinfo(dtype).max
    else:
        value = -np.inf if name == "max" else np.inf
    start: np.ndarray = np.asarray(value, dtype=dtype)
    return start


def starts_with_identity(name: str, eqn: JaxprEqn) -> bool:
    start = eqn.invars[1]
    return isinstance(start, Literal) and bool(
        np.asarray(start.val) == identity(name, start.aval.dtype)
    )


def elementwise(
    jaxpr: Jaxpr, consts: Sequence[Any]
) -> Callable[..., Sequence[jax.Array]]:
    """The function of scalars that ``jaxpr`` describes, for arrays."""
    if len(jaxpr.constvars) != len(consts):
        raise NotImplementedError("The function uses arrays from its environment")
    of_scalars = jaxpr_as_fun(ClosedJaxpr(jaxpr, consts))

    def of_arrays(*operands: jax.Array) -> Sequence[jax.Array]:
        function = of_scalars
        for _ in range(operands[0].ndim):
            function = jax.vmap(function)
        results: Sequence[jax.Array] = function(*operands)
        return results

    return of_arrays


def array_reducer(eqn: JaxprEqn) -> Callable[..., Sequence[jax.Array]]:
    """The function that ``eqn`` reduces with, for arrays."""
    return elementwise(eqn.params["jaxpr"], eqn.params.get("consts", ()))


def fold(
    arrays: Sequence[jax.Array],
    starts: Sequence[jax.Array],
    reducer: Callable[..., Sequence[jax.Array]],
) -> tuple[jax.Array, ...]:
    """Reduce the first axis of ``arrays``, one element after the other."""

    def step(
        carry: tuple[jax.Array, ...], elements: tuple[jax.Array, ...]
    ) -> tuple[tuple[jax.Array, ...], None]:
        return tuple(reducer(*carry, *elements)), None

    shape = arrays[0].shape[1:]
    carry = tuple(jnp.broadcast_to(start, shape) for start in starts)
    result: tuple[jax.Array, ...]
    result, _ = lax.scan(step, carry, tuple(arrays))
    return result
