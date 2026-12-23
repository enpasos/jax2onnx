# jax2onnx/plugins/jax/lax/bessel_i0e.py

from __future__ import annotations

from typing import Any, cast

import jax
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import lax_special_function
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_special_function
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _stamp_like(value: Any, ref: Any) -> None:
    if getattr(ref, "type", None) is not None:
        value.type = ref.type
    if getattr(ref, "shape", None) is not None:
        value.shape = ref.shape


@register_native_primitive(
    jaxpr_primitive=jax.lax.bessel_i0e_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.bessel_i0e.html",
    onnx=[
        {"component": "Abs", "doc": "https://onnx.ai/onnx/operators/onnx__Abs.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
        {"component": "Exp", "doc": "https://onnx.ai/onnx/operators/onnx__Exp.html"},
    ],
    since="0.12.1",
    context="primitives.lax",
    component="bessel_i0e",
    testcases=[
        {
            "testcase": "bessel_i0e_basic",
            "callable": lambda x: jax.lax.bessel_i0e(x),
            "input_values": [
                np.asarray([-10.0, -3.0, -1.0, 0.0, 1.0, 3.0, 10.0], dtype=np.float32)
            ],
            "post_check_onnx_graph": EG(["Abs", "Where"], no_unused_inputs=True),
        }
    ],
)
class BesselI0ePlugin(PrimitiveLeafPlugin):
    """Lower ``lax.bessel_i0e`` with classic Cephes-style piecewise approximations."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        if lax_special_function(eqn.primitive.name) is not None:
            lower_special_function(ctx, eqn)
            return
        # Older JAX versions have no public formula. This one has a relative
        # error of about 5e-7, in float64 as well.
        x_var = eqn.invars[0]
        out_var = eqn.outvars[0]

        x = ctx.get_value_for_var(x_var, name_hint=ctx.fresh_name("bessel_i0e_in"))
        out_spec = ctx.get_value_for_var(
            out_var, name_hint=ctx.fresh_name("bessel_i0e_out")
        )
        np_dtype: np.dtype[Any] = np.dtype(
            getattr(getattr(x_var, "aval", None), "dtype", np.float32)
        )

        ax = cast(
            ir.Value, ctx.builder.Abs(x, _outputs=[ctx.fresh_name("bessel_i0e_abs")])
        )
        _stamp_like(ax, x)

        c_3p75 = ctx.bind_const_for_var(object(), np.asarray(3.75, dtype=np_dtype))
        c_1 = ctx.bind_const_for_var(object(), np.asarray(1.0, dtype=np_dtype))

        t_small = cast(
            ir.Value,
            ctx.builder.Div(
                ax,
                c_3p75,
                _outputs=[ctx.fresh_name("bessel_i0e_t_small")],
            ),
        )
        _stamp_like(t_small, x)
        t2_small = cast(
            ir.Value,
            ctx.builder.Mul(
                t_small,
                t_small,
                _outputs=[ctx.fresh_name("bessel_i0e_t2_small")],
            ),
        )
        _stamp_like(t2_small, x)

        # Small branch: exp(-|x|) * poly(t^2), t = |x|/3.75
        p = ctx.bind_const_for_var(object(), np.asarray(0.0045813, dtype=np_dtype))
        for coef in [0.0360768, 0.2659732, 1.2067492, 3.0899424, 3.5156229]:
            p = cast(
                ir.Value,
                ctx.builder.Mul(
                    p,
                    t2_small,
                    _outputs=[ctx.fresh_name("bessel_i0e_small_poly_mul")],
                ),
            )
            _stamp_like(p, x)
            p = cast(
                ir.Value,
                ctx.builder.Add(
                    p,
                    ctx.bind_const_for_var(object(), np.asarray(coef, dtype=np_dtype)),
                    _outputs=[ctx.fresh_name("bessel_i0e_small_poly_add")],
                ),
            )
            _stamp_like(p, x)
        poly_small = cast(
            ir.Value,
            ctx.builder.Mul(
                p,
                t2_small,
                _outputs=[ctx.fresh_name("bessel_i0e_small_poly_final_mul")],
            ),
        )
        _stamp_like(poly_small, x)
        poly_small = cast(
            ir.Value,
            ctx.builder.Add(
                poly_small,
                c_1,
                _outputs=[ctx.fresh_name("bessel_i0e_small_poly")],
            ),
        )
        _stamp_like(poly_small, x)

        neg_ax = cast(
            ir.Value,
            ctx.builder.Neg(ax, _outputs=[ctx.fresh_name("bessel_i0e_neg_ax")]),
        )
        _stamp_like(neg_ax, x)
        exp_neg_ax = cast(
            ir.Value,
            ctx.builder.Exp(
                neg_ax,
                _outputs=[ctx.fresh_name("bessel_i0e_exp_neg_ax")],
            ),
        )
        _stamp_like(exp_neg_ax, x)
        small_out = cast(
            ir.Value,
            ctx.builder.Mul(
                exp_neg_ax,
                poly_small,
                _outputs=[ctx.fresh_name("bessel_i0e_small_out")],
            ),
        )
        _stamp_like(small_out, x)

        # Large branch: poly(3.75/|x|) / sqrt(|x|)
        t_large = cast(
            ir.Value,
            ctx.builder.Div(
                c_3p75,
                ax,
                _outputs=[ctx.fresh_name("bessel_i0e_t_large")],
            ),
        )
        _stamp_like(t_large, x)
        p_large = ctx.bind_const_for_var(
            object(), np.asarray(0.00392377, dtype=np_dtype)
        )
        for coef in [
            -0.01647633,
            0.02635537,
            -0.02057706,
            0.00916281,
            -0.00157565,
            0.00225319,
            0.01328592,
            0.39894228,
        ]:
            mul = cast(
                ir.Value,
                ctx.builder.Mul(
                    t_large,
                    p_large,
                    _outputs=[ctx.fresh_name("bessel_i0e_large_poly_mul")],
                ),
            )
            _stamp_like(mul, x)
            p_large = cast(
                ir.Value,
                ctx.builder.Add(
                    ctx.bind_const_for_var(object(), np.asarray(coef, dtype=np_dtype)),
                    mul,
                    _outputs=[ctx.fresh_name("bessel_i0e_large_poly_add")],
                ),
            )
            _stamp_like(p_large, x)

        sqrt_ax = cast(
            ir.Value,
            ctx.builder.Sqrt(ax, _outputs=[ctx.fresh_name("bessel_i0e_sqrt_ax")]),
        )
        _stamp_like(sqrt_ax, x)
        large_out = cast(
            ir.Value,
            ctx.builder.Div(
                p_large,
                sqrt_ax,
                _outputs=[ctx.fresh_name("bessel_i0e_large_out")],
            ),
        )
        _stamp_like(large_out, x)

        cond_small = cast(
            ir.Value,
            ctx.builder.Less(
                ax,
                c_3p75,
                _outputs=[ctx.fresh_name("bessel_i0e_cond_small")],
            ),
        )
        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name("bessel_i0e")
        result = cast(
            ir.Value,
            ctx.builder.Where(
                cond_small,
                small_out,
                large_out,
                _outputs=[desired_name],
            ),
        )
        _stamp_like(result, out_spec if getattr(out_spec, "type", None) else x)
        if getattr(out_spec, "shape", None) is not None:
            result.shape = out_spec.shape
        ctx.bind_value_for_var(out_var, result)
