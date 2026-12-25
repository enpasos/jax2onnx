# jax2onnx/plugins/jax/lax/elementary_functions.py

"""Elementary functions of newer JAX versions that ONNX has no operator for."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Final

import jax
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._precision_utils import require_default_accuracy
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax import _formulas
from jax2onnx.plugins.jax.lax._index_utils import _builder_op
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


class _FormulaPlugin(PrimitiveLeafPlugin):
    """Lower a primitive as the operations of its formula."""

    formula: ClassVar[Callable[..., jax.Array]]

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        require_default_accuracy(eqn)
        lower_decomposition(ctx, eqn, self.formula)


def _metadata(
    name: str,
    operators: Sequence[str],
    values: Sequence[Sequence[float]],
    path: str,
    formula: Callable[..., jax.Array],
) -> dict[str, Any]:
    def function(*operands: jax.Array) -> jax.Array:
        # Older JAX versions do not have the function.
        result: jax.Array = getattr(jax.lax, name, formula)(*operands)
        return result

    return {
        "jaxpr_primitive": name,
        "jax_doc": f"https://docs.jax.dev/en/latest/_autosummary/jax.lax.{name}.html",
        "onnx": [
            {
                "component": operator,
                "doc": f"https://onnx.ai/onnx/operators/onnx__{operator}.html",
            }
            for operator in operators
        ],
        "since": "0.22.0",
        "context": "primitives.lax",
        "component": name,
        "testcases": [
            {
                "testcase": name,
                "callable": function,
                "input_values": [np.array(v, dtype=np.float32) for v in values],
                "rtol_f32": 2e-6,
                "rtol_f64": 1e-13,
                "atol": 0.0,
                "post_check_onnx_graph": EG([path], mode="any", no_unused_inputs=True),
            }
        ],
    }


_TURNS: Final = (-2.0, -1.75, -0.5, 0.0, 0.25, 0.3, 1.0, 100.5, 1e6)
_RATIOS: Final = (-1.0, -0.6, -1e-4, 0.0, 0.3, 0.75, 1.0)


@register_native_primitive(
    **_metadata(
        "sinpi",
        ("Round", "Sin"),
        [_TURNS],
        "Where:9 -> Mul:9 -> Sin:9",
        _formulas.sinpi,
    )
)
class SinpiPlugin(_FormulaPlugin):
    formula = staticmethod(_formulas.sinpi)


@register_native_primitive(
    **_metadata(
        "cospi", ("Round", "Sin"), [_TURNS], "Sub:9 -> Mul:9 -> Sin:9", _formulas.cospi
    )
)
class CospiPlugin(_FormulaPlugin):
    formula = staticmethod(_formulas.cospi)


@register_native_primitive(
    **_metadata(
        "tanpi",
        ("Round", "Sin", "Div"),
        [(-2.0, -1.75, 0.0, 0.25, 0.3, 1.0, 1e6)],
        "Sin:7 -> Div:7",
        _formulas.tanpi,
    )
)
class TanpiPlugin(_FormulaPlugin):
    formula = staticmethod(_formulas.tanpi)


@register_native_primitive(
    **_metadata("asinpi", ("Asin", "Div"), [_RATIOS], "Div:7", _formulas.asinpi)
)
class AsinpiPlugin(_FormulaPlugin):
    formula = staticmethod(_formulas.asinpi)


@register_native_primitive(
    **_metadata("acospi", ("Acos", "Div"), [_RATIOS], "Div:7", _formulas.acospi)
)
class AcospiPlugin(_FormulaPlugin):
    formula = staticmethod(_formulas.acospi)


@register_native_primitive(
    **_metadata(
        "atanpi",
        ("Atan", "Div"),
        [(-1e8, -1.0, -1e-4, 0.0, 0.3, 2.5, np.inf)],
        "Div:7",
        _formulas.atanpi,
    )
)
class AtanpiPlugin(_FormulaPlugin):
    formula = staticmethod(_formulas.atanpi)


@register_native_primitive(
    **_metadata(
        "atan2pi",
        ("Atan", "Div"),
        [(-1.0, 0.0, 0.0, 2.0, 3.0), (-1.0, -1.0, 1.0, 0.0, 4.0)],
        "Div:5",
        _formulas.atan2pi,
    )
)
class Atan2piPlugin(_FormulaPlugin):
    formula = staticmethod(_formulas.atan2pi)


@register_native_primitive(
    **_metadata(
        "log2",
        ("Log", "Div", "Round", "Pow"),
        [(0.0, 1e-3, 0.125, 0.7, 1.0, 3.0, 8.0, 2.0**29, 1e30)],
        "Log:9 -> Div:9 -> Where:9",
        _formulas.log2,
    )
)
class Log2Plugin(_FormulaPlugin):
    """Lower ``lax.log2`` so that powers of two stay exact."""

    formula = staticmethod(_formulas.log2)


@register_native_primitive(
    **_metadata(
        "log2p1",
        ("Log", "Div"),
        [(-0.5, -1e-3, 0.0, 1e-6, 0.5, 3.0, 1e6)],
        "Div:7",
        _formulas.log2p1,
    )
)
class Log2p1Plugin(_FormulaPlugin):
    formula = staticmethod(_formulas.log2p1)


@register_native_primitive(
    **_metadata(
        "exp2m1",
        ("Exp", "Pow"),
        [(-20.0, -1.0, -1e-3, 0.0, 1e-6, 0.5, 3.0, 60.0)],
        "Pow:8 -> Sub:8 -> Where:8",
        _formulas.exp2m1,
    )
)
class Exp2m1Plugin(_FormulaPlugin):
    formula = staticmethod(_formulas.exp2m1)


def _fma(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
    if a.dtype == np.float64:
        return _formulas.fma(a, b, c)
    return a * b + c


@register_native_primitive(
    **_metadata(
        "fma",
        ("Mul", "Add"),
        # A rounded product would cancel to zero in the first column.
        [(1.0 + 2.0**-12, 2.0, -3.0), (1.0 + 2.0**-12, 0.5, 7.0), (-1.0, 4.0, 0.1)],
        "Mul:3 -> Add:3",
        _fma,
    )
)
class FmaPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.fma`` so that only the sum is rounded."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        (out_var,) = eqn.outvars
        if out_var.aval.dtype == np.float64:
            lower_decomposition(ctx, eqn, _formulas.fma)
            return
        # The product of two float32 numbers is exact in float64.
        wide = ir.DataType.DOUBLE
        a, b, c = (
            cast_value_to_dtype(
                ctx, ctx.require_value_for_var(var), wide, name_hint="fma_operand"
            )
            for var in eqn.invars
        )
        shape = out_var.aval.shape
        product = _builder_op(
            ctx, "Mul", [a, b], name_hint="fma_product", dtype=wide, shape=shape
        )
        total = _builder_op(
            ctx, "Add", [product, c], name_hint="fma_sum", dtype=wide, shape=shape
        )
        # JAX rounds narrower types from float32 as well.
        result = cast_value_to_dtype(ctx, total, ir.DataType.FLOAT, name_hint="fma")
        result = cast_value_to_dtype(
            ctx, result, numpy_dtype_to_ir(out_var.aval.dtype), name_hint="fma"
        )
        ctx.bind_value_for_var(out_var, result)
