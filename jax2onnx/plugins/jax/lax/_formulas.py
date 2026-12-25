# jax2onnx/plugins/jax/lax/_formulas.py

"""Elementary functions expressed through more basic JAX operations.

ONNX has no operator for some functions of newer JAX versions, and ONNX Runtime
has no float64 kernel for the inverse and error functions. ``erfc`` as
``1 - Erf(x)`` would lose the digits of small results, and ``ReduceLogSumExp``
those of small probabilities. ``lower_decomposition`` exports the formulas below
instead.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import functools
import math
from typing import Any, Final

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
    def wrapper(*operands: jax.Array, **params: Any) -> jax.Array:
        # An axis of a primitive's operand can have the size 1 instead.
        operands = tuple(jnp.broadcast_arrays(*operands))
        dtype = operands[0].dtype
        if dtype in (jnp.float32, jnp.float64):
            return function(*operands, **params)
        wide = (lax.convert_element_type(x, jnp.float32) for x in operands)
        return lax.convert_element_type(function(*wide, **params), dtype)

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
        # The product of two negative numbers would hide that x < 1 has no result.
        lax.log1p(excess + lax.sqrt(excess) * lax.sqrt(excess + 2)),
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


# The sum is half of pi. The first two have 33 bits, so that their product with an
# integer below 2**20 is exact.
_HALF_PI: Final[tuple[float, float, float]] = (
    1.57079632673412561417e00,
    6.07710050630396597660e-11,
    2.02226624879595063154e-21,
)


def tan(x: jax.Array) -> jax.Array:
    """Reduce ``x`` by multiples of half of pi before the division.

    The sine of ONNX Runtime has a small absolute error, which is a large relative
    error near the poles and zeros of the tangent.
    """
    turns = jnp.round(x * (2 / math.pi))
    first, second, rest = _HALF_PI
    remainder = x - turns * first
    shift = turns * second
    angle = remainder - shift
    angle = angle - (turns * rest - ((remainder - angle) - shift))
    reduced = (turns != 0) & (jnp.abs(x) < 1e6)
    angle = jnp.where(reduced, angle, x)
    sin, cos = lax.sin(angle), lax.cos(angle)
    odd = reduced & (turns != 2 * jnp.floor(turns / 2))
    return jnp.where(odd, -cos, sin) / jnp.where(odd, sin, cos)


@_in_full_precision
def squareplus(x: jax.Array, b: jax.Array) -> jax.Array:
    """Return ``(x + sqrt(x**2 + b)) / 2`` without cancellation for ``x < 0``."""
    total = lax.abs(x) + lax.sqrt(x * x + b)
    return lax.select(x < 0, b / total, total) * 0.5


@_in_full_precision
def logsumexp(
    x: jax.Array, *, axes: tuple[int, ...] | None, keepdims: bool
) -> jax.Array:
    """Sum relative to the largest entry, so that no exponential leaves its range.

    ONNX does not require this of ``ReduceLogSumExp``. The kernel of ONNX Runtime
    leaves it out if the first entry is ``-inf``.
    """
    axes = tuple(range(x.ndim)) if axes is None else tuple(a % x.ndim for a in axes)
    limits = jnp.finfo(x.dtype)
    # A finite number: an infinite entry already gives an infinite sum.
    largest = lax.clamp(limits.min, lax.reduce_max(x, axes), limits.max)
    total = jnp.sum(lax.exp(x - lax.expand_dims(largest, axes)), axis=axes)
    result = lax.log(total) + largest
    return lax.expand_dims(result, axes) if keepdims else result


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
def lgamma(x: jax.Array) -> jax.Array:
    reflect = x < 0.5
    z = lax.select(reflect, -x, x - 1)
    series = _LANCZOS_BASE + sum(
        coefficient / (z + k) for k, coefficient in enumerate(_LANCZOS, 1)
    )
    shift = _LANCZOS_G + 0.5
    log_t = math.log(shift) + lax.log1p(z / shift)
    # The product of z and log_t alone could overflow.
    value = (z + 0.5 - (z + shift) / log_t) * log_t
    value = math.log(2 * math.pi) / 2 + value + lax.log(series)
    # The sine has period two, and pi * x is inexact for a large x.
    distance = lax.abs(x - lax.round(x, lax.RoundingMethod.TO_NEAREST_EVEN))
    log_sine = lax.log(lax.sin(math.pi * distance))
    # At a pole, the logarithm is infinite.
    reflection = lax.select(
        lax.is_finite(log_sine), math.log(math.pi) - log_sine - value, -log_sine
    )
    value = lax.select(reflect, reflection, value)
    return lax.select(lax.abs(x) == math.inf, lax.abs(x), value)


# Chebyshev coefficients of the Bessel function from the Cephes library, for
# arguments up to 8 and above.
_I1E_UP_TO_8: Final[tuple[float, ...]] = (
    2.77791411276104639959e-18,
    -2.11142121435816608115e-17,
    1.55363195773620046921e-16,
    -1.10559694773538630805e-15,
    7.60068429473540693410e-15,
    -5.04218550472791168711e-14,
    3.22379336594557470981e-13,
    -1.98397439776494371520e-12,
    1.17361862988909016308e-11,
    -6.66348972350202774223e-11,
    3.62559028155211703701e-10,
    -1.88724975172282928790e-9,
    9.38153738649577178388e-9,
    -4.44505912879632808065e-8,
    2.00329475355213526229e-7,
    -8.56872026469545474066e-7,
    3.47025130813767847674e-6,
    -1.32731636560394358279e-5,
    4.78156510755005422638e-5,
    -1.61760815825896745588e-4,
    5.12285956168575772895e-4,
    -1.51357245063125314899e-3,
    4.15642294431288815669e-3,
    -1.05640848946261981558e-2,
    2.47264490306265168283e-2,
    -5.29459812080949914269e-2,
    1.02643658689847095384e-1,
    -1.76416518357834055153e-1,
    2.52587186443633654823e-1,
)
_I1E_ABOVE_8: Final[tuple[float, ...]] = (
    7.51729631084210481353e-18,
    4.41434832307170791151e-18,
    -4.65030536848935832153e-17,
    -3.20952592199342395980e-17,
    2.96262899764595013876e-16,
    3.30820231092092828324e-16,
    -1.88035477551078244854e-15,
    -3.81440307243700780478e-15,
    1.04202769841288027642e-14,
    4.27244001671195135429e-14,
    -2.10154184277266431302e-14,
    -4.08355111109219731823e-13,
    -7.19855177624590851209e-13,
    2.03562854414708950722e-12,
    1.41258074366137813316e-11,
    3.25260358301548823856e-11,
    -1.89749581235054123450e-11,
    -5.58974346219658380687e-10,
    -3.83538038596423702205e-9,
    -2.63146884688951950684e-8,
    -2.51223623787020892529e-7,
    -3.88256480887769039346e-6,
    -1.10588938762623716291e-4,
    -9.76109749136146840777e-3,
    7.78576235018280120474e-1,
)


def _chebyshev(x: jax.Array, coefficients: Sequence[float]) -> jax.Array:
    """Evaluate a Chebyshev series in ``x / 2``, with the highest order first."""
    b0 = b1 = b2 = lax.full_like(x, 0)
    for coefficient in coefficients:
        b0, b1, b2 = x * b0 - b1 + coefficient, b0, b1
    return (b0 - b2) / 2


@_in_full_precision
def bessel_i1e(x: jax.Array) -> jax.Array:
    a = lax.abs(x)
    near = a * _chebyshev(a / 2 - 2, _I1E_UP_TO_8)
    # Keep the unused branch finite.
    far_a = lax.max(a, lax.full_like(x, 8))
    far = _chebyshev(32 / far_a - 2, _I1E_ABOVE_8) / lax.sqrt(far_a)
    return lax.sign(x) * lax.select(a <= 8, near, far)


# The numbers (2 * k)! / B(2 * k) of the Euler-Maclaurin formula, from k = 12 to 1.
_ZETA: Final[tuple[float, ...]] = (
    -7.1661652561756670113e18,
    1.8152105401943546773e17,
    -4.5979787224074726105e15,
    1.1646782814350067249e14,
    -2.950130727918164224e12,
    7.47242496e10,
    -1.8924375803183791606e9,
    47900160.0,
    -1209600.0,
    30240.0,
    -720.0,
    12.0,
)


@_in_full_precision
def zeta(x: jax.Array, q: jax.Array) -> jax.Array:
    """Compute the Hurwitz zeta function like XLA and the Cephes library."""
    terms = 10
    first = sum(lax.pow(q + k, -x) for k in range(terms))
    a = q + terms
    power = lax.pow(a, -x)
    inverse_square = 1 / (a * a)
    tail = lax.full_like(x, 0)
    for k, coefficient in enumerate(_ZETA[:-1]):
        order = 2 * (len(_ZETA) - k) - 1
        factor = (x + (order - 1)) * (x + (order - 2))
        tail = factor * (inverse_square * tail + 1 / coefficient)
    tail = x / a * (1 / _ZETA[-1] + inverse_square * tail)
    value = first + power * (a / (x - 1)) + power * (0.5 + tail)
    # Beyond this point the tail adds nothing. For an infinite q it is undefined.
    small = lax.abs(power) <= lax.abs(first) * float(jnp.finfo(x.dtype).eps)
    value = lax.select(small, first, value)
    infinity, undefined = (lax.full_like(value, c) for c in (math.inf, math.nan))
    # The powers of a negative number are real only for an integer x.
    is_integer = x == lax.floor(x)
    value = lax.select((q <= 0) & ~is_integer, undefined, value)
    is_even = is_integer & (lax.rem(x, lax.full_like(x, 2)) == 0)
    at_pole = (q <= 0) & (q == lax.floor(q))
    value = lax.select(at_pole, lax.select(is_even, infinity, undefined), value)
    return lax.select(x == 1, infinity, lax.select(x < 1, undefined, value))


@_in_full_precision
def polygamma(n: jax.Array, x: jax.Array) -> jax.Array:
    order = n + 1
    sign = 2 * lax.rem(n, lax.full_like(n, 2)) - 1
    derivative = sign * lax.exp(lax.lgamma(order)) * lax.zeta(order, x)
    value = lax.select(n == 0, digamma(x), derivative)
    is_natural = (n >= 0) & (n == lax.floor(n))
    return lax.select(is_natural, value, lax.full_like(x, math.nan))
