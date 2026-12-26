# jax2onnx/plugins/jax/lax/_complex_forms.py

"""Operations on complex arrays, written with their real and imaginary parts.

ONNX operators compute with real numbers. An exported model holds a complex array
as a real array with one more axis for the two parts. A few plugins lower such
pairs themselves. The other operations are traced again here with real arrays:
``lax.real`` and ``lax.imag`` read the parts and ``lax.complex`` joins them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
import math
from typing import Any, Final

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import (
    ClosedJaxpr,
    Jaxpr,
    JaxprEqn,
    bind_eqn_primitive,
    jaxpr_as_fun,
    own_implementation,
)
from jax2onnx.plugins.jax.lax._reducers import fold

# These plugins read and write pairs, or trace the operations that they call.
_LOWERED_AS_PAIRS: Final[frozenset[str]] = frozenset(
    """
    add add_any sub mul div exp conj real imag complex convert_element_type
    broadcast_in_dim transpose fft eig gather pad reduce_window
    reduce_window_sum reduce copy copy_p device_put name jit pjit closed_call
    core_call remat remat2 checkpoint custom_jvp_call custom_vjp_call
    custom_vjp_call_jaxpr polynomial custom_linear_solve lu cholesky
    triangular_solve
    """.split()
)

# f(a + bi) = f(a) + f(b)i
_PARTWISE: Final[frozenset[str]] = frozenset(
    """
    neg reshape squeeze expand_dims slice dynamic_slice dynamic_update_slice
    concatenate rev select select_n scatter scatter-add scatter_add scatter-sub
    scatter_sub reduce_sum cumsum split tile stack unstack optimization_barrier
    reduce_precision stop_gradient
    """.split()
)

# JAX lets one operand of these be a scalar.
_BROADCASTS: Final[frozenset[str]] = frozenset({"add", "sub", "mul", "div", "complex"})

_PRODUCTS: Final[frozenset[str]] = frozenset({"dot_general", "conv_general_dilated"})

_WITH_BODIES: Final[frozenset[str]] = frozenset(
    {"scan", "while", "cond", "lax.fori_loop"}
)


def is_complex(value: Any) -> bool:
    dtype = getattr(value, "dtype", None)
    return dtype is not None and jnp.issubdtype(dtype, jnp.complexfloating)


def _parts(z: jax.Array) -> tuple[jax.Array, jax.Array]:
    return lax.real(z), lax.imag(z)


def _multiply(
    a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array
) -> tuple[jax.Array, jax.Array]:
    return a * c - b * d, a * d + b * c


# --- Elementwise functions ----------------------------------------------------


def _abs(z: jax.Array, **_: Any) -> jax.Array:
    a, b = (lax.abs(part) for part in _parts(z))
    larger, smaller = lax.max(a, b), lax.min(a, b)
    # Dividing first keeps the squares in range. Zero and infinity need no root.
    has_root = (larger > 0) & (larger < np.inf)
    ratio = jnp.where(has_root, smaller, 0) / jnp.where(has_root, larger, 1)
    return larger * lax.sqrt(1 + ratio * ratio)


def _sign(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    size = _abs(z)
    divisor = jnp.where(size == 0, 1, size)
    return lax.complex(a / divisor, b / divisor)


def _log(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    return lax.complex(lax.log(_abs(z)), lax.atan2(b, a))


def _log1p(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    return lax.complex(lax.log1p(a * (2 + a) + b * b) / 2, lax.atan2(b, 1 + a))


def _expm1(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    half = lax.sin(b / 2)
    return lax.complex(
        lax.expm1(a) * lax.cos(b) - 2 * half * half, lax.exp(a) * lax.sin(b)
    )


def _sqrt(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    root = lax.sqrt((lax.abs(a) + _abs(z)) / 2)
    other = lax.abs(b) / jnp.where(root == 0, 1, 2 * root)
    sign = jnp.where(jnp.signbit(b), -1, 1).astype(a.dtype)
    return lax.complex(
        jnp.where(a >= 0, root, other), sign * jnp.where(a >= 0, other, root)
    )


def _rsqrt(z: jax.Array, **_: Any) -> jax.Array:
    return 1 / _sqrt(z)


def _sin(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    return lax.complex(lax.sin(a) * lax.cosh(b), lax.cos(a) * lax.sinh(b))


def _cos(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    return lax.complex(lax.cos(a) * lax.cosh(b), -lax.sin(a) * lax.sinh(b))


def _sinh(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    return lax.complex(lax.sinh(a) * lax.cos(b), lax.cosh(a) * lax.sin(b))


def _cosh(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    return lax.complex(lax.cosh(a) * lax.cos(b), lax.sinh(a) * lax.sin(b))


def _tanh(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    # The squares overflow for large arguments, whose result is close to 1 or -1.
    limit = 20 if a.dtype == jnp.float64 else 9
    is_large = lax.abs(a) > limit
    near = jnp.where(is_large, 0, a)
    sinh, cos, sin = lax.sinh(near), lax.cos(b), lax.sin(b)
    divisor = sinh * sinh + cos * cos
    return lax.complex(
        jnp.where(is_large, lax.sign(a), sinh * lax.cosh(near) / divisor),
        jnp.where(
            is_large, 4 * sin * cos * lax.exp(-2 * lax.abs(a)), sin * cos / divisor
        ),
    )


def _tan(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    c, d = _parts(_tanh(lax.complex(-b, a)))
    return lax.complex(d, -c)


def _log2(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(_log(z))
    return lax.complex(a / math.log(2), b / math.log(2))


def _exp2(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    return lax.exp(lax.complex(a * math.log(2), b * math.log(2)))


def _pow(x: jax.Array, y: jax.Array, **_: Any) -> jax.Array:
    x, y = (
        lax.complex(v, jnp.zeros_like(v)) if not is_complex(v) else v for v in (x, y)
    )
    is_zero = _abs(x) == 0
    result = lax.exp(y * _log(jnp.where(is_zero, 1, x)))
    at_zero = jnp.where(y == 0, 1, jnp.where(y.real > 0, 0, np.nan))
    return jnp.where(is_zero, at_zero.astype(result.dtype), result)


def power_by_multiplication(z: jax.Array, *, y: int) -> jax.Array:
    """Calculate ``z**y`` as JAX does for complex numbers and integers."""
    result, square, exponent = None, z, abs(y)
    while exponent:
        if exponent & 1:
            result = square if result is None else result * square
        exponent >>= 1
        if exponent:
            square = square * square
    if result is None:
        return jnp.ones_like(z)
    return result if y > 0 else 1 / result


def _square(z: jax.Array, **_: Any) -> jax.Array:
    a, b = _parts(z)
    return lax.complex((a - b) * (a + b), 2 * a * b)


def _eq(x: jax.Array, y: jax.Array, **_: Any) -> jax.Array:
    return (x.real == y.real) & (x.imag == y.imag)


def _ne(x: jax.Array, y: jax.Array, **_: Any) -> jax.Array:
    return (x.real != y.real) | (x.imag != y.imag)


# --- Operations along an axis -------------------------------------------------


def _reduce_prod(z: jax.Array, *, axes: Sequence[int], **_: Any) -> jax.Array:
    kept = [axis for axis in range(z.ndim) if axis not in axes]
    size = math.prod(z.shape[axis] for axis in axes)
    factors = [
        jnp.reshape(
            jnp.transpose(part, (*axes, *kept)), (size, *(z.shape[k] for k in kept))
        )
        for part in _parts(z)
    ]
    one = jnp.ones((), factors[0].dtype)
    return lax.complex(*fold(factors, (one, jnp.zeros_like(one)), _multiply))


def _cumprod(z: jax.Array, *, axis: int, reverse: bool, **_: Any) -> jax.Array:
    def step(carry: Any, factor: Any) -> tuple[Any, Any]:
        product = _multiply(*carry, *factor)
        return product, product

    factors = tuple(jnp.moveaxis(part, axis, 0) for part in _parts(z))
    one = jnp.ones_like(factors[0][0])
    _, products = lax.scan(step, (one, jnp.zeros_like(one)), factors, reverse=reverse)
    return jnp.moveaxis(lax.complex(*products), 0, axis)


def _sort(
    *operands: jax.Array, dimension: int, is_stable: bool, num_keys: int
) -> list[jax.Array]:
    """Sort by the real parts, and equal real parts by the imaginary ones."""
    columns: list[jax.Array] = []
    for operand in operands:
        columns.extend(_parts(operand) if is_complex(operand) else (operand,))
    keys = num_keys + sum(is_complex(operand) for operand in operands[:num_keys])
    ordered = iter(
        lax.sort(tuple(columns), dimension, is_stable=is_stable, num_keys=keys)
    )
    return [
        (
            lax.complex(next(ordered), next(ordered))
            if is_complex(operand)
            else next(ordered)
        )
        for operand in operands
    ]


def _iota(*, dtype: Any, shape: Sequence[int], dimension: int, **_: Any) -> jax.Array:
    real = lax.broadcasted_iota(lax.real(jnp.zeros((), dtype)).dtype, shape, dimension)
    return lax.complex(real, jnp.zeros_like(real))


def _scatter_mul(
    z: jax.Array,
    indices: jax.Array,
    updates: jax.Array,
    *,
    dimension_numbers: lax.ScatterDimensionNumbers,
    mode: lax.GatherScatterMode,
    unique_indices: bool,
    **_: Any,
) -> jax.Array:
    """Read the windows, and replace them by their products."""
    batches = dimension_numbers.scatter_indices_batching_dims
    windows_per_batch = math.prod(
        size for axis, size in enumerate(indices.shape[:-1]) if axis not in batches
    )
    if not unique_indices and windows_per_batch != 1:
        raise NotImplementedError(
            "x.at[i].multiply(y) with complex numbers and an array of positions needs "
            "unique_indices=True. A position that occurs twice is not supported."
        )
    numbers = dimension_numbers
    removed = (*numbers.inserted_window_dims, *numbers.operand_batching_dims)
    lengths = iter(updates.shape[axis] for axis in numbers.update_window_dims)
    windows = lax.gather(
        z,
        indices,
        lax.GatherDimensionNumbers(
            offset_dims=numbers.update_window_dims,
            collapsed_slice_dims=numbers.inserted_window_dims,
            start_index_map=numbers.scatter_dims_to_operand_dims,
            operand_batching_dims=numbers.operand_batching_dims,
            start_indices_batching_dims=numbers.scatter_indices_batching_dims,
        ),
        [1 if axis in removed else next(lengths) for axis in range(z.ndim)],
        # The update ignores windows outside of the array.
        mode=lax.GatherScatterMode.CLIP,
    )
    return lax.scatter(
        z, indices, windows * updates, numbers, unique_indices=unique_indices, mode=mode
    )


_FORMULAS: Final[dict[str, Callable[..., Any]]] = {
    "abs": _abs,
    "sign": _sign,
    "log": _log,
    "log1p": _log1p,
    "expm1": _expm1,
    "log2": _log2,
    "exp2": _exp2,
    "sqrt": _sqrt,
    "rsqrt": _rsqrt,
    "sin": _sin,
    "cos": _cos,
    "tan": _tan,
    "sinh": _sinh,
    "cosh": _cosh,
    "tanh": _tanh,
    "pow": _pow,
    "integer_pow": power_by_multiplication,
    "square": _square,
    "eq": _eq,
    "ne": _ne,
    "reduce_prod": _reduce_prod,
    "cumprod": _cumprod,
    "sort": _sort,
    "iota": _iota,
    "scatter-mul": _scatter_mul,
    "scatter_mul": _scatter_mul,
}


# --- Generic forms ------------------------------------------------------------


def _partwise(eqn: JaxprEqn, *operands: Any) -> Any:
    """Apply the operation to the real parts and to the imaginary parts."""

    def apply(part: Callable[[Any], Any]) -> Any:
        values = [part(value) if is_complex(value) else value for value in operands]
        return bind_eqn_primitive(eqn, values, dict(eqn.params))

    return jax.tree.map(lax.complex, apply(lax.real), apply(lax.imag))


def _product(eqn: JaxprEqn, x: jax.Array, y: jax.Array) -> jax.Array:
    """Compute the products of the parts. One operand can be real."""
    params = dict(eqn.params)
    if params["preferred_element_type"] is not None:
        params["preferred_element_type"] = lax.real(
            jnp.zeros((), eqn.outvars[0].aval.dtype)
        ).dtype

    def product(left: jax.Array, right: jax.Array) -> jax.Array:
        return bind_eqn_primitive(eqn, [left, right], params)

    if not is_complex(x):
        return lax.complex(*(product(x, part) for part in _parts(y)))
    if not is_complex(y):
        return lax.complex(*(product(part, y) for part in _parts(x)))
    (a, b), (c, d) = _parts(x), _parts(y)
    return lax.complex(product(a, c) - product(b, d), product(a, d) + product(b, c))


def _broadcast(eqn: JaxprEqn, *operands: Any) -> Any:
    shape = eqn.outvars[0].aval.shape
    values = [jnp.broadcast_to(value, shape) for value in operands]
    return bind_eqn_primitive(eqn, values, dict(eqn.params))


def _gather_or_fill(eqn: JaxprEqn, *operands: Any) -> Any:
    """``gather`` with a fill value of its own for each part."""
    fill = eqn.params["fill_value"]
    fill = np.nan if fill is None else fill
    parts = []
    for part, value in ((lax.real, np.real(fill)), (lax.imag, np.imag(fill))):
        params = {**eqn.params, "fill_value": value}
        x, indices = operands
        parts.append(bind_eqn_primitive(eqn, [part(x), indices], params))
    return lax.complex(*parts)


def _pack(value: Any) -> Any:
    return jnp.stack(_parts(value), axis=-1) if is_complex(value) else value


def _unpack(value: Any, like: Any) -> Any:
    if not is_complex(like):
        return value
    return lax.complex(value[..., 0], value[..., 1])


def _body_with_pairs(body: Any) -> Any:
    """Trace the body of a loop or branch again with pairs at its interface."""
    if isinstance(body, tuple):
        return tuple(_body_with_pairs(entry) for entry in body)
    if not isinstance(body, (ClosedJaxpr, Jaxpr)):
        return body
    closed = body if isinstance(body, ClosedJaxpr) else ClosedJaxpr(body, ())
    inputs = [var.aval for var in closed.jaxpr.invars]

    def with_pairs(*values: Any) -> list[Any]:
        results = jaxpr_as_fun(closed)(*map(_unpack, values, inputs))
        return [_pack(result) for result in results]

    specs = jax.eval_shape(
        lambda *values: [_pack(value) for value in values],
        *(jax.ShapeDtypeStruct(aval.shape, aval.dtype) for aval in inputs),
    )
    traced = jax.make_jaxpr(with_pairs)(*specs)
    return traced if isinstance(body, ClosedJaxpr) or traced.consts else traced.jaxpr


def _with_paired_state(eqn: JaxprEqn, *operands: Any) -> Any:
    """Carry pairs through a loop or a branch instead of complex arrays."""
    params = {name: _body_with_pairs(value) for name, value in eqn.params.items()}
    results = bind_eqn_primitive(eqn, [_pack(value) for value in operands], params)
    return [
        _unpack(value, var.aval)
        for value, var in zip(results, eqn.outvars, strict=True)
    ]


def complex_form(eqn: JaxprEqn) -> Callable[..., Any] | None:
    """The function to trace instead of ``eqn``, if it computes complex numbers.

    ``None`` means that the plugin of the operation can lower ``eqn`` itself.
    """
    if not any(is_complex(atom.aval) for atom in (*eqn.invars, *eqn.outvars)):
        return None
    name = eqn.primitive.name
    if name == "gather" and eqn.params["mode"] == lax.GatherScatterMode.FILL_OR_DROP:
        return partial(_gather_or_fill, eqn)
    if name in _BROADCASTS and eqn.invars[0].aval.shape != eqn.invars[1].aval.shape:
        return partial(_broadcast, eqn)
    # The names of the plugins' own operations contain a dot.
    if name in _LOWERED_AS_PAIRS or ("." in name and name not in _WITH_BODIES):
        return None
    if name in _PRODUCTS:
        return partial(_product, eqn)
    if name in _PARTWISE:
        return partial(_partwise, eqn)
    if name in _WITH_BODIES:
        return partial(_with_paired_state, eqn)
    if name in _FORMULAS:
        return partial(_FORMULAS[name], **eqn.params)
    if own_implementation(eqn.primitive) is not None:
        return None
    raise NotImplementedError(
        f"jax2onnx has no form of the JAX operation {name!r} for complex numbers. "
        "ONNX operators compute with real numbers. Write this step with the real and "
        "the imaginary part, for example with jnp.real and jnp.imag."
    )
