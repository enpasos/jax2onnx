# jax2onnx/plugins/jax/core/_known_calls.py

"""Shorter forms of the functions that JAX calls for ``%`` and ``//``.

JAX divides toward zero and then corrects the result in several steps, which are
right for every divisor. For a known divisor, a few ONNX operators give the same
numbers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn, trace_decomposition
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx.plugins.jax.lax._index_utils import _builder_op
from jax2onnx.plugins.jax.lax._positions import is_never_negative
from jax2onnx.plugins.jax.lax._slice_bounds import is_at_most


class _Division(NamedTuple):
    """Two operands of the type of the result. The divisor is never 0.

    An integer divisor is never -1 either: the quotient of the smallest integer and
    -1 does not fit the type.
    """

    ctx: LoweringContextProtocol
    x: ir.Value
    divisor: ir.Value
    dtype: np.dtype[Any]
    shape: tuple[Any, ...]
    is_positive: bool
    is_negative: bool

    def emit(
        self, op_type: str, *inputs: ir.Value, name: str, **attributes: Any
    ) -> ir.Value:
        compares = op_type in ("Less", "Greater")
        return _builder_op(
            self.ctx,
            op_type,
            inputs,
            name_hint=name,
            dtype=ir.DataType.BOOL if compares else self.x.dtype,
            shape=self.shape,
            attributes=attributes,
        )


def _remainder(division: _Division) -> ir.Value | None:
    """``x % divisor``, which has the sign of the divisor."""
    x, divisor, emit = division.x, division.divisor, division.emit
    if jnp.issubdtype(division.dtype, jnp.integer):
        return emit("Mod", x, divisor, name="remainder")
    # The sums of smaller types need rounding of their own.
    if division.dtype not in (np.float32, np.float64) or not division.is_positive:
        return None
    truncated = emit("Mod", x, divisor, name="truncated_remainder", fmod=1)
    zero = division.ctx.bind_const_for_var(object(), np.zeros((), division.dtype))
    is_negative = emit("Less", truncated, zero, name="is_negative")
    positive = emit("Add", truncated, divisor, name="positive_remainder")
    return emit("Where", is_negative, positive, truncated, name="remainder")


def _floor_divide(division: _Division) -> ir.Value | None:
    """``x // divisor``, which is rounded down."""
    x, divisor, emit = division.x, division.divisor, division.emit
    if not jnp.issubdtype(division.dtype, jnp.integer):
        return None
    if division.is_positive and is_never_negative(x):
        return emit("Div", x, divisor, name="quotient")
    if not (division.is_positive or division.is_negative):
        return None
    truncated = emit("Div", x, divisor, name="truncated_quotient")
    # Rounding toward zero went up by one if the product is beyond ``x``.
    product = emit("Mul", truncated, divisor, name="product")
    compare = "Less" if division.is_positive else "Greater"
    is_beyond = emit(compare, x, product, name="is_beyond")
    dtype = x.dtype
    assert dtype is not None
    excess = emit("Cast", is_beyond, name="excess", to=int(dtype))
    return emit("Sub", truncated, excess, name="quotient")


_FORMS: Final[
    dict[str, tuple[Callable[..., jax.Array], Callable[[_Division], ir.Value | None]]]
] = {
    "floor_divide": (jnp.floor_divide, _floor_divide),
    "remainder": (jnp.remainder, _remainder),
}


def _is_call_of(function: Callable[..., jax.Array], eqn: JaxprEqn, jaxpr: Any) -> bool:
    """Whether JAX records ``jaxpr`` for ``function``. Users can take the same name."""
    expected = trace_decomposition(function, [var.aval for var in eqn.invars], {})
    calls = expected.jaxpr.eqns
    return len(calls) == 1 and str(calls[0].params.get("jaxpr")) == str(jaxpr)


def _division(ctx: LoweringContextProtocol, eqn: JaxprEqn) -> _Division | None:
    x_var, divisor_var = eqn.invars
    out = eqn.outvars[0].aval
    if x_var.aval.dtype != out.dtype:
        return None
    # The full calculation shows what a constant or a symbolic size becomes.
    if ctx.try_evaluate_const(x_var) is not None:
        return None
    if ctx.known_integers(x_var) is not None:
        return None
    has_type = divisor_var.aval.dtype == out.dtype
    known = ctx.try_evaluate_const(divisor_var)
    if known is not None:
        known = known.astype(out.dtype)
        is_integer = jnp.issubdtype(out.dtype, jnp.integer)
        if (known == 0).any() or (is_integer and (known == -1).any()):
            return None
        is_positive, is_negative = bool((known > 0).all()), bool((known < 0).all())
        divisor = (
            ctx.require_value_for_var(divisor_var)
            if has_type
            else ctx.bind_const_for_var(object(), known)
        )
    else:
        sizes = ctx.known_integers(divisor_var)
        if sizes is None or not all(is_at_most(1, size) for size in sizes):
            return None
        # A size may not fit a smaller type.
        if out.dtype not in (np.int32, np.int64):
            return None
        is_positive, is_negative = True, False
        divisor = cast_value_to_dtype(
            ctx,
            ctx.require_value_for_var(divisor_var),
            ir.DataType.from_numpy(out.dtype),
            name_hint="divisor",
        )
    return _Division(
        ctx=ctx,
        x=ctx.require_value_for_var(x_var),
        divisor=divisor,
        dtype=out.dtype,
        shape=tuple(out.shape),
        is_positive=is_positive,
        is_negative=is_negative,
    )


def lower_known_call(ctx: LoweringContextProtocol, eqn: JaxprEqn, jaxpr: Any) -> bool:
    """Lower a call that has a shorter form. Return False if there is none."""
    name = eqn.params.get("name")
    if name not in _FORMS or len(eqn.invars) != 2:
        return False
    function, form = _FORMS[name]
    if not _is_call_of(function, eqn, jaxpr):
        return False
    division = _division(ctx, eqn)
    result = None if division is None else form(division)
    if result is None:
        return False
    ctx.bind_value_for_var(eqn.outvars[0], result)
    return True
