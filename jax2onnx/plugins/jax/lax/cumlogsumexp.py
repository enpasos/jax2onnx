# jax2onnx/plugins/jax/lax/cumlogsumexp.py

"""Lower ``lax.cumlogsumexp`` as a loop that cannot overflow."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from jax2onnx._compat.jax import JaxprEqn, trace_decomposition
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core.jit import JitPlugin
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _cumlogsumexp_loop(x: jax.Array, *, axis: int, reverse: bool) -> jax.Array:
    """Carry the running maximum ``m`` and ``r = sum(exp(x - m)) - 1``.

    ``Log(CumSum(Exp(x)))`` overflows for large and underflows for small
    entries. Here every exponent is at most zero, ``m`` stays exact, and
    ``m + log1p(r)`` also keeps contributions far below one.
    """
    # Adding up in half precision would drop the small terms of a long axis.
    work_dtype = jnp.float64 if x.dtype == jnp.float64 else jnp.float32
    order = (axis, *(i for i in range(x.ndim) if i != axis))
    xs = lax.transpose(lax.convert_element_type(x, work_dtype), order)

    def step(
        carry: tuple[jax.Array, jax.Array], entry: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        m, r = carry
        zero, one = lax.full_like(m, 0), lax.full_like(m, 1)
        # Equal infinities must not reach the subtraction.
        gap = lax.neg(lax.abs(lax.sub(entry, m)))
        ratio = lax.exp(lax.select(lax.eq(entry, m), zero, gap))
        r = lax.select(
            lax.gt(entry, m), lax.mul(lax.add(r, one), ratio), lax.add(r, ratio)
        )
        m = lax.max(m, entry)
        return (m, r), lax.add(m, lax.log1p(r))

    start = lax.full(xs.shape[1:], -np.inf, work_dtype)
    rest = lax.full(xs.shape[1:], 0, work_dtype)
    _, ys = lax.scan(step, (start, rest), xs, reverse=reverse)
    inverse = tuple(order.index(i) for i in range(x.ndim))
    return lax.convert_element_type(lax.transpose(ys, inverse), x.dtype)


@register_native_primitive(
    jaxpr_primitive=jax.lax.cumlogsumexp_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.cumlogsumexp.html",
    onnx=[
        {"component": "Loop", "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html"},
        {"component": "Max", "doc": "https://onnx.ai/onnx/operators/onnx__Max.html"},
        {"component": "Exp", "doc": "https://onnx.ai/onnx/operators/onnx__Exp.html"},
        {"component": "Log", "doc": "https://onnx.ai/onnx/operators/onnx__Log.html"},
    ],
    since="0.12.1",
    context="primitives.lax",
    component="cumlogsumexp",
    testcases=[
        {
            "testcase": "cumlogsumexp_axis1",
            "callable": lambda x: jax.lax.cumlogsumexp(x, axis=1),
            "input_values": [
                np.asarray(
                    [[-2.0, -0.5, 0.0, 0.25], [0.1, -0.3, 0.7, -0.2]],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Loop"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "cumlogsumexp_reverse_last_axis",
            "callable": lambda x: jax.lax.cumlogsumexp(
                x, axis=x.ndim - 1, reverse=True
            ),
            "input_values": [
                np.asarray([[0.2, -0.1, 0.4, -0.2, 0.0]], dtype=np.float32)
            ],
            "post_check_onnx_graph": EG(
                ["Loop"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class CumLogSumExpPlugin(PrimitiveLeafPlugin):
    """Reuse the ``scan`` lowering for a numerically stable recurrence."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        operand = eqn.invars[0].aval
        if not jnp.issubdtype(operand.dtype, jnp.floating):
            raise NotImplementedError(
                f"cumlogsumexp of dtype {operand.dtype} is not supported"
            )
        closed = trace_decomposition(
            _cumlogsumexp_loop,
            [operand],
            {
                "axis": int(eqn.params["axis"]),
                "reverse": bool(eqn.params["reverse"]),
            },
        )
        JitPlugin().lower(ctx, eqn.replace(params={"jaxpr": closed}))
