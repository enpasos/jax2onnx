# jax2onnx/plugins/jax/lax/_formulas.py

"""Elementary functions expressed through more basic JAX operations.

ONNX has no operator for some functions of newer JAX versions, and ONNX Runtime
has no float64 kernel for the inverse and error functions. ``erfc`` as
``1 - Erf(x)`` would lose the digits of small results. ``lower_decomposition``
exports the formulas below instead.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import functools
import math
from typing import Final

import jax
import jax.numpy as jnp
from jax import lax

# Rational approximations of the error function from the Cephes library, which
# XLA uses as well. The highest power comes first.
_ERF64_T: Final[tuple[float, ...]] = (
    9.60497373987051638749e0,
    9.00260197203842689217e1,
    2.23200534594684319226e3,
    7.00332514112805075473e3,
    5.55923013010394962768e4,
)
_ERF64_U: Final[tuple[float, ...]] = (
    1.0,
    3.35617141647503099647e1,
    5.21357949780152679795e2,
    4.59432382970980127987e3,
    2.26290000613890934246e4,
    4.92673942608635921086e4,
)
_ERFC64_P: Final[tuple[float, ...]] = (
    2.46196981473530512524e-10,
    5.64189564831068821977e-1,
    7.46321056442269912687e0,
    4.86371970985681366614e1,
    1.96520832956077098242e2,
    5.26445194995477358631e2,
    9.34528527171957607540e2,
    1.02755188689515710272e3,
    5.57535335369399327526e2,
)
_ERFC64_Q: Final[tuple[float, ...]] = (
    1.0,
    1.32281951154744992508e1,
    8.67072140885989742329e1,
    3.54937778887819891062e2,
    9.75708501743205489753e2,
    1.82390916687909736289e3,
    2.24633760818710981792e3,
    1.65666309194161350182e3,
    5.57535340817727675546e2,
)
_ERFC64_R: Final[tuple[float, ...]] = (
    5.64189583547755073984e-1,
    1.27536670759978104416e0,
    5.01905042251180477414e0,
    6.16021097993053585195e0,
    7.40974269950448939160e0,
    2.97886665372100240670e0,
)
_ERFC64_S: Final[tuple[float, ...]] = (
    1.0,
    2.26052863220117276590e0,
    9.39603524938001434673e0,
    1.20489539808096656605e1,
    1.70814450747565897222e1,
    9.60896809063285878198e0,
    3.36907645100081516050e0,
)
_ERFC32_P: Final[tuple[float, ...]] = (
    2.326819970068386e-2,
    -1.387039388740657e-1,
    3.687424674597105e-1,
    -5.824733027278666e-1,
    6.210004621745983e-1,
    -4.944515323274145e-1,
    3.404879937665872e-1,
    -2.741127028184656e-1,
    5.638259427386472e-1,
)
_ERFC32_R: Final[tuple[float, ...]] = (
    -1.047766399936249e1,
    1.297719955372516e1,
    -7.495518717768503e0,
    2.921019019210786e0,
    -1.015265279202700e0,
    4.218463358204948e-1,
    -2.820767439740514e-1,
    5.641895067754075e-1,
)

# Approximations of the inverse error function by Mike Giles ("Approximating the
# erfinv function", 2010), which XLA uses as well. With w = -log((1 - x) * (1 + x)) and
# coefficients from the highest power on, each entry holds the upper limit of w,
# the center of the polynomial and whether it is a polynomial in sqrt(w).
_Pieces = tuple[tuple[float, float, bool, tuple[float, ...]], ...]
_ERF_INV32: Final[_Pieces] = (
    (
        5.0,
        2.5,
        False,
        (
            2.81022636e-08,
            3.43273939e-07,
            -3.5233877e-06,
            -4.39150654e-06,
            0.00021858087,
            -0.00125372503,
            -0.00417768164,
            0.246640727,
            1.50140941,
        ),
    ),
    (
        math.inf,
        3.0,
        True,
        (
            -0.000200214257,
            0.000100950558,
            0.00134934322,
            -0.00367342844,
            0.00573950773,
            -0.0076224613,
            0.00943887047,
            1.00167406,
            2.83297682,
        ),
    ),
)
_ERF_INV64: Final[_Pieces] = (
    (
        6.25,
        3.125,
        False,
        (
            -3.6444120640178196996e-21,
            -1.685059138182016589e-19,
            1.2858480715256400167e-18,
            1.115787767802518096e-17,
            -1.333171662854620906e-16,
            2.0972767875968561637e-17,
            6.6376381343583238325e-15,
            -4.0545662729752068639e-14,
            -8.1519341976054721522e-14,
            2.6335093153082322977e-12,
            -1.2975133253453532498e-11,
            -5.4154120542946279317e-11,
            1.051212273321532285e-09,
            -4.1126339803469836976e-09,
            -2.9070369957882005086e-08,
            4.2347877827932403518e-07,
            -1.3654692000834678645e-06,
            -1.3882523362786468719e-05,
            0.0001867342080340571352,
            -0.00074070253416626697512,
            -0.0060336708714301490533,
            0.24015818242558961693,
            1.6536545626831027356,
        ),
    ),
    (
        16.0,
        3.25,
        True,
        (
            2.2137376921775787049e-09,
            9.0756561938885390979e-08,
            -2.7517406297064545428e-07,
            1.8239629214389227755e-08,
            1.5027403968909827627e-06,
            -4.013867526981545969e-06,
            2.9234449089955446044e-06,
            1.2475304481671778723e-05,
            -4.7318229009055733981e-05,
            6.8284851459573175448e-05,
            2.4031110387097893999e-05,
            -0.0003550375203628474796,
            0.00095328937973738049703,
            -0.0016882755560235047313,
            0.0024914420961078508066,
            -0.0037512085075692412107,
            0.005370914553590063617,
            1.0052589676941592334,
            3.0838856104922207635,
        ),
    ),
    (
        math.inf,
        5.0,
        True,
        (
            -2.7109920616438573243e-11,
            -2.5556418169965252055e-10,
            1.5076572693500548083e-09,
            -3.7894654401267369937e-09,
            7.6157012080783393804e-09,
            -1.4960026627149240478e-08,
            2.9147953450901080826e-08,
            -6.7711997758452339498e-08,
            2.2900482228026654717e-07,
            -9.9298272942317002539e-07,
            4.5260625972231537039e-06,
            -1.9681778105531670567e-05,
            7.5995277030017761139e-05,
            -0.00021503011930044477347,
            -0.00013871931833623122026,
            1.0103004648645343977,
            4.8499064014085844221,
        ),
    ),
)


def _in_full_precision(
    function: Callable[..., jax.Array],
) -> Callable[..., jax.Array]:
    """Compute half precision in float32, as JAX does."""

    @functools.wraps(function)
    def wrapper(*operands: jax.Array) -> jax.Array:
        dtype = operands[0].dtype
        if dtype in (jnp.float32, jnp.float64):
            return function(*operands)
        wide = (lax.convert_element_type(x, jnp.float32) for x in operands)
        return lax.convert_element_type(function(*wide), dtype)

    return wrapper


def _exp_of_negative_square(x: jax.Array) -> jax.Array:
    """Return ``exp(-x**2)`` without amplifying the rounding error of ``x**2``."""
    # The square of a multiple of 1/16 is exact.
    near = lax.round(x * 16, lax.RoundingMethod.TO_NEAREST_EVEN) / 16
    return lax.exp(-near * near) * lax.exp((near - x) * (near + x))


def _polynomial(x: jax.Array, coefficients: Sequence[float]) -> jax.Array:
    value = x * coefficients[0] + coefficients[1]
    for coefficient in coefficients[2:]:
        value = value * x + coefficient
    return value


def atan(x: jax.Array) -> jax.Array:
    return lax.atan2(x, lax.full_like(x, 1))


def _other_leg(x: jax.Array) -> jax.Array:
    """Return ``sqrt(1 - x**2)`` without cancellation near ``|x| = 1``."""
    return lax.sqrt((1 - x) * (1 + x))


def asin(x: jax.Array) -> jax.Array:
    return lax.atan2(x, _other_leg(x))


def acos(x: jax.Array) -> jax.Array:
    return lax.atan2(_other_leg(x), x)


def asinh(x: jax.Array) -> jax.Array:
    magnitude = lax.abs(x)
    large = magnitude > 1 / math.sqrt(jnp.finfo(x.dtype).eps)
    # The square of a large value could overflow, and adds nothing.
    a = lax.select(large, lax.full_like(x, 1), magnitude)
    value = lax.select(
        large,
        lax.log(magnitude) + math.log(2),
        lax.log1p(a + a * a / (1 + lax.sqrt(a * a + 1))),
    )
    return lax.sign(x) * value


def acosh(x: jax.Array) -> jax.Array:
    large = x > 1 / math.sqrt(jnp.finfo(x.dtype).eps)
    excess = lax.select(large, lax.full_like(x, 1), x) - 1
    return lax.select(
        large,
        lax.log(x) + math.log(2),
        lax.log1p(excess + lax.sqrt(excess * (excess + 2))),
    )


def atanh(x: jax.Array) -> jax.Array:
    return (lax.log1p(x) - lax.log1p(-x)) / 2


def erf(x: jax.Array) -> jax.Array:
    """Compute the error function of float64 values."""
    square = x * x
    near_zero = x * _polynomial(square, _ERF64_T) / _polynomial(square, _ERF64_U)
    # The result rounds to one long before the approximation of erfc ends.
    a = lax.clamp(lax.full_like(x, 1), lax.abs(x), lax.full_like(x, 8))
    tail = _polynomial(a, _ERFC64_P) / _polynomial(a, _ERFC64_Q)
    tail = _exp_of_negative_square(a) * tail
    return lax.select(lax.abs(x) > 1, lax.sign(x) * (1 - tail), near_zero)


@_in_full_precision
def erfc(x: jax.Array) -> jax.Array:
    """Compute ``1 - erf(x)`` with a small relative error for large ``x``."""
    # The result underflows before the upper limit.
    a = lax.clamp(lax.full_like(x, 1), lax.abs(x), lax.full_like(x, 30))
    if x.dtype == jnp.float64:
        tail = lax.select(
            a < 8,
            _polynomial(a, _ERFC64_P) / _polynomial(a, _ERFC64_Q),
            _polynomial(a, _ERFC64_R) / _polynomial(a, _ERFC64_S),
        )
    else:
        inverse = 1 / a
        square = inverse * inverse
        tail = inverse * lax.select(
            a < 2, _polynomial(square, _ERFC32_P), _polynomial(square, _ERFC32_R)
        )
    tail = _exp_of_negative_square(a) * tail
    tail = lax.select(x < 0, 2 - tail, tail)
    return lax.select(lax.abs(x) < 1, 1 - lax.erf(x), tail)


@_in_full_precision
def erf_inv(x: jax.Array) -> jax.Array:
    w = -lax.log((1 - x) * (1 + x))
    pieces = _ERF_INV64 if x.dtype == jnp.float64 else _ERF_INV32
    value = lax.full_like(x, math.nan)
    for limit, center, of_root, coefficients in reversed(pieces):
        polynomial = _polynomial((lax.sqrt(w) if of_root else w) - center, coefficients)
        value = (
            polynomial
            if limit == math.inf
            else lax.select(w < limit, polynomial, value)
        )
    return lax.select(lax.abs(x) == 1, x * math.inf, value * x)


def log2(x: jax.Array) -> jax.Array:
    value = lax.log(x) / math.log(2)
    if not jnp.issubdtype(x.dtype, jnp.floating):
        return value
    # Powers of two have an exact logarithm, which floor(log2(x)) relies on.
    exponent = lax.round(value, lax.RoundingMethod.TO_NEAREST_EVEN)
    return lax.select(lax.pow(lax.full_like(x, 2), exponent) == x, exponent, value)


def log2p1(x: jax.Array) -> jax.Array:
    return lax.log1p(x) / math.log(2)


def exp2m1(x: jax.Array) -> jax.Array:
    # The product with log(2) is inexact, which matters for a large exponent.
    return lax.select(
        lax.abs(x) < 1,
        lax.expm1(x * math.log(2)),
        lax.pow(lax.full_like(x, 2), x) - 1,
    )


def _nearest_even_difference(x: jax.Array) -> jax.Array:
    """Return ``x`` minus the nearest even integer, a number in [-1, 1]."""
    return x - 2 * lax.round(x / 2, lax.RoundingMethod.TO_NEAREST_EVEN)


def sinpi(x: jax.Array) -> jax.Array:
    r = _nearest_even_difference(x)
    # sin(pi * r) = sin(pi * (1 - r)): integers give an exact zero.
    r = lax.select(lax.abs(r) > 0.5, lax.sign(r) - r, r)
    return lax.sin(math.pi * r)


def cospi(x: jax.Array) -> jax.Array:
    return lax.sin(math.pi * (0.5 - lax.abs(_nearest_even_difference(x))))


def tanpi(x: jax.Array) -> jax.Array:
    return sinpi(x) / cospi(x)


def asinpi(x: jax.Array) -> jax.Array:
    return lax.asin(x) / math.pi


def acospi(x: jax.Array) -> jax.Array:
    return lax.acos(x) / math.pi


def atanpi(x: jax.Array) -> jax.Array:
    return lax.atan(x) / math.pi


def atan2pi(y: jax.Array, x: jax.Array) -> jax.Array:
    return lax.atan2(y, x) / math.pi


def tan(x: jax.Array) -> jax.Array:
    return lax.sin(x) / lax.cos(x)


def _split(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Split a float64 into two numbers of at most 26 bits."""
    scaled = x * 134217729.0  # 2**27 + 1
    high = scaled - (scaled - x)
    return high, x - high


def fma(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
    """Compute ``a * b + c`` of float64 values with one rounding."""
    product = a * b
    (a_high, a_low), (b_high, b_low) = _split(a), _split(b)
    product_error = (
        (a_high * b_high - product) + a_high * b_low + a_low * b_high
    ) + a_low * b_low
    total = product + c
    addend = total - product
    total_error = (product - (total - addend)) + (c - addend)
    result = total + (total_error + product_error)
    # Splitting overflows for huge operands and has no meaning for infinities.
    return lax.select(lax.is_finite(result), result, total)


def accumulate(
    combine: Callable[[jax.Array, jax.Array], jax.Array],
    x: jax.Array,
    *,
    axis: int,
    start: float,
    reverse: bool = False,
) -> jax.Array:
    """Return the partial results of ``combine`` along an axis, using a loop."""
    order = (axis, *(i for i in range(x.ndim) if i != axis))
    entries = lax.transpose(x, order)

    def step(total: jax.Array, entry: jax.Array) -> tuple[jax.Array, jax.Array]:
        total = combine(total, entry)
        return total, total

    first = lax.full(entries.shape[1:], start, x.dtype)
    _, results = lax.scan(step, first, entries, reverse=reverse)
    return lax.transpose(results, tuple(order.index(i) for i in range(x.ndim)))


def integer_product(
    x: jax.Array, *, axes: Sequence[int], shape: tuple[int, ...], dtype: jnp.dtype
) -> jax.Array:
    """Multiply integers along ``axes`` so that they wrap around as in JAX.

    ONNX Runtime 1.32 computes ``ReduceProd`` of integers in float64, which is
    inexact beyond 2**53 and does not wrap.
    """
    x = lax.convert_element_type(x, dtype)
    for axis in sorted(axes, reverse=True):
        rest = (*x.shape[:axis], *x.shape[axis + 1 :])
        size = x.shape[axis]
        if not isinstance(size, int):
            first = lax.full(rest, 1, x.dtype)
            entries = lax.transpose(x, (axis, *(i for i in range(x.ndim) if i != axis)))
            x, _ = lax.scan(lambda total, entry: (total * entry, None), first, entries)
            continue
        if size == 0:
            x = lax.full(rest, 1, x.dtype)
            continue
        while size > 1:
            half = size // 2
            product = lax.slice_in_dim(x, 0, half, axis=axis) * lax.slice_in_dim(
                x, half, 2 * half, axis=axis
            )
            if size % 2:
                last = lax.slice_in_dim(x, size - 1, size, axis=axis)
                product = lax.concatenate([product, last], axis)
            x, size = product, half + size % 2
        x = lax.reshape(x, rest)
    return lax.reshape(x, shape)


# Lanczos approximation of the gamma function, with the coefficients that XLA
# uses as well.
_LANCZOS_G: Final[float] = 7.0
_LANCZOS_BASE: Final[float] = 0.99999999999980993227684700473478
_LANCZOS: Final[tuple[float, ...]] = (
    676.520368121885098567009190444019,
    -1259.13921672240287047156078755283,
    771.3234287776530788486528258894,
    -176.61502916214059906584551354,
    12.507343278686904814458936853,
    -0.13857109526572011689554707,
    9.984369578019570859563e-6,
    1.50563273514931155834e-7,
)


@_in_full_precision
def digamma(x: jax.Array) -> jax.Array:
    reflect = x < 0.5
    z = lax.select(reflect, -x, x - 1)
    terms = [(coefficient / (z + k), k) for k, coefficient in enumerate(_LANCZOS, 1)]
    numerator = -sum(term / (z + k) for term, k in terms)
    denominator = _LANCZOS_BASE + sum(term for term, _ in terms)
    shift = _LANCZOS_G + 0.5
    value = (
        math.log(shift)
        + lax.log1p(z / shift)
        + numerator / denominator
        - _LANCZOS_G / (z + shift)
    )
    # The cotangent has period one, and pi * x is inexact for a large x.
    r = math.pi * (x - lax.round(x, lax.RoundingMethod.TO_NEAREST_EVEN))
    reflection = value - math.pi * lax.cos(r) / lax.sin(r)
    value = lax.select(reflect, reflection, value)
    # The sign of zero decides on which side of the pole it lies.
    value = lax.select(x == 0, -1 / x, value)
    at_pole = (x < 0) & (x == lax.floor(x))
    return lax.select(at_pole, lax.full_like(x, math.nan), value)


@_in_full_precision
def polygamma(n: jax.Array, x: jax.Array) -> jax.Array:
    order = n + 1
    sign = 2 * lax.rem(n, lax.full_like(n, 2)) - 1
    derivative = sign * lax.exp(lax.lgamma(order)) * lax.zeta(order, x)
    value = lax.select(n == 0, digamma(x), derivative)
    is_natural = (n >= 0) & (n == lax.floor(n))
    return lax.select(is_natural, value, lax.full_like(x, math.nan))
