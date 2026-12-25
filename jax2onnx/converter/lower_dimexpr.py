# jax2onnx/converter/lower_dimexpr.py

"""Calculate sizes that depend on the unknown size of an axis."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, TypeAlias, cast

from jax import export
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import InconclusiveDimensionOperation
from jax2onnx.converter.typing_support import SymbolicDimOrigin
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins.jax.lax._index_utils import _const_i64
from jax2onnx.utils.shape_poly import (
    DimExprLike,
    DimFactorWithPower,
    DimTermLike,
    DimTermWithCoeff,
)

if TYPE_CHECKING:
    from jax2onnx.converter.ir_context import IRContext


OperandsTuple: TypeAlias = tuple[DimExprLike | int, ...]

# The operations of JAX that a size can contain, beside sums and products.
_OPERATORS: dict[str, str] = {
    "floordiv": "Div",
    "mod": "Mod",
    "max": "Max",
    "min": "Min",
}


def _is_never_negative(size: DimExprLike | int) -> bool:
    """Whether ``size`` is at least 0 for all values of the unknown sizes in it."""
    try:
        return bool(cast(Any, size) >= 0)
    except InconclusiveDimensionOperation:
        return False


def _names(size: str) -> set[str]:
    """The names of the unknown sizes in an expression such as ``4*H + mod(W, 2)``."""
    return set(re.findall(r"[^\W\d]\w*", size)) - _OPERATORS.keys()


class LowerDimExpr:
    """Emit the nodes that calculate a size, each result as an array of one INT64."""

    def __init__(self, ctx: "IRContext"):
        self.ctx = ctx
        # A key is the number, or the expression as JAX writes it: ``N^2``, ``2*N``.
        self.compute_cache: dict[str | int, ir.Value] = {}

    def _set_metadata(self, value: ir.Value, size: int = 1) -> None:
        _stamp_type_and_shape(value, (size,))
        value.type = ir.TensorType(ir.DataType.INT64)
        _ensure_value_metadata(self.ctx, value)

    def _emit(self, op_type: str, *operands: ir.Value) -> ir.Value:
        name = self.ctx.fresh_name(f"dimexpr_{op_type.lower()}")
        result: ir.Value = ir.Value(name=name)
        self.ctx.builder.op(op_type, list(operands), output=result)
        self._set_metadata(result)
        return result

    def _get_scalar(self, scalar: int) -> ir.Value:
        if scalar not in self.compute_cache:
            self.compute_cache[scalar] = _const_i64(
                self.ctx, np.asarray([scalar], dtype=np.int64), "dimexpr_scalar"
            )
        return self.compute_cache[scalar]

    def _read_size(self, origin: SymbolicDimOrigin) -> ir.Value:
        array, axis = origin.value, origin.axis
        name = self.ctx.fresh_name("dimexpr_shape")
        if int(getattr(self.ctx.builder, "opset", 21)) >= 15:
            size = self.ctx.builder.Shape(
                array, start=axis, end=axis + 1, _outputs=[name]
            )
        else:
            # Shape has no start and end attributes before opset 15.
            shape = self.ctx.builder.Shape(
                array, _outputs=[self.ctx.fresh_name("dimexpr_full_shape")]
            )
            self._set_metadata(shape, len(array.shape or ()))
            index = _const_i64(
                self.ctx, np.asarray([axis], dtype=np.int64), "dimexpr_axis"
            )
            size = self.ctx.builder.Gather(shape, index, axis=0, _outputs=[name])
        self._set_metadata(size)
        return cast(ir.Value, size)

    def _solve_for(self, name: str) -> ir.Value:
        """Calculate ``name`` from an axis with a size such as ``4*name + 1``."""
        for size, origin in self.ctx.symbolic_dim_origins().items():
            if name not in _names(size):
                continue
            (expression,) = export.symbolic_shape(size)
            others = {str(term[0]): term for term in expression._sorted_terms}
            own = others.pop(name, None)
            known = [
                self.ctx.get_symbolic_dim_origin(other) is not None
                for product in others
                for other in _names(product)
            ]
            if own is None or not all(known):
                continue
            value = self._read_size(origin)
            for term in others.values():
                value = self._emit("Sub", value, self._lower_term_with_mult(term))
            if own[1] != 1:
                value = self._emit("Div", value, self._get_scalar(own[1]))
            return value
        raise ValueError(
            f"The model needs the size '{name}', but no array has an axis of this size."
        )

    def _get_dim_value(self, name: str) -> ir.Value:
        if name not in self.compute_cache:
            origin = self.ctx.get_symbolic_dim_origin(name)
            self.compute_cache[name] = (
                self._solve_for(name) if origin is None else self._read_size(origin)
            )
        return self.compute_cache[name]

    def _lower_op(self, name: str, operands: OperandsTuple) -> ir.Value:
        if name not in _OPERATORS:
            raise RuntimeError(f"Unhandled operation in LowerDimExpr: {name}")
        values = [self._lower_expr(operand) for operand in operands]
        if name == "floordiv" and not all(map(_is_never_negative, operands)):
            # Div rounds towards zero and Python downwards, as in -(-n // 2). The
            # remainder of Mod has the sign of the divisor, as in Python.
            remainder = self._emit("Mod", *values)
            values[0] = self._emit("Sub", values[0], remainder)
        return self._emit(_OPERATORS[name], *values)

    def _lower_factor(self, factor: DimFactorWithPower) -> ir.Value:
        base, power = factor
        if power == 1 and base.operation is None:
            return self._get_dim_value(cast(str, base.var))
        key = str(base) if power == 1 else f"{base}^{power}"
        if key not in self.compute_cache:
            self.compute_cache[key] = (
                self._lower_op(cast(str, base.operation), tuple(base.operands))
                if power == 1
                else self._emit(
                    "Pow", self._lower_factor((base, 1)), self._get_scalar(power)
                )
            )
        return self.compute_cache[key]

    def _lower_term(self, term: DimTermLike) -> ir.Value:
        key = str(term)
        if key not in self.compute_cache:
            result = self._lower_factor(term._factors[0])
            for factor in term._factors[1:]:
                result = self._emit("Mul", result, self._lower_factor(factor))
            self.compute_cache[key] = result
        return self.compute_cache[key]

    def _lower_term_with_mult(self, term: DimTermWithCoeff) -> ir.Value:
        product, coefficient = term
        if product.is_constant:
            return self._get_scalar(coefficient)
        if coefficient == 1:
            return self._lower_term(product)
        key = f"{coefficient}*{product}"
        if key not in self.compute_cache:
            self.compute_cache[key] = self._emit(
                "Mul", self._lower_term(product), self._get_scalar(coefficient)
            )
        return self.compute_cache[key]

    def _lower_expr(self, expr: DimExprLike | int) -> ir.Value:
        if isinstance(expr, int):
            return self._get_scalar(expr)
        key = str(expr)
        if key not in self.compute_cache:
            origin = self.ctx.get_symbolic_dim_origin(expr)
            if origin is not None:
                result = self._read_size(origin)
            else:
                first, *others = expr._sorted_terms
                result = self._lower_term_with_mult(first)
                for term in others:
                    result = self._emit("Add", result, self._lower_term_with_mult(term))
            self.compute_cache[key] = result
        return self.compute_cache[key]

    def __call__(self, exprs: list[DimExprLike | int | ir.Value]) -> ir.Value:
        values = [
            expr if isinstance(expr, ir.Value) else self._lower_expr(expr)
            for expr in exprs
        ]
        if len(values) == 1:
            return values[0]
        result = self.ctx.builder.Concat(
            *values, axis=0, _outputs=[self.ctx.fresh_name("dimexpr_concat")]
        )
        self._set_metadata(result, len(values))
        return cast(ir.Value, result)
