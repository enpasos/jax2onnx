# jax2onnx/plugins/jax/lax/empty.py

from __future__ import annotations

from functools import partial
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


# JAX 0.11 lowers ``jnp.empty`` through a dedicated ``empty`` primitive instead
# of a zero ``broadcast_in_dim``. Its reference lowering materialises zeros, so
# the ONNX export folds it into a constant initializer.
_EMPTY_PRIM_NAME: Final[str] = getattr(
    getattr(jax.lax, "empty_p", None), "name", "empty"
)


@register_native_primitive(
    jaxpr_primitive=_EMPTY_PRIM_NAME,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.empty.html",
    onnx=[
        {
            "component": "Constant",
            "doc": "https://onnx.ai/onnx/operators/onnx__Constant.html",
        }
    ],
    since="0.15.0",
    context="primitives.lax",
    component="empty",
    testcases=[
        {
            "testcase": "empty_float32",
            "callable": lambda: jnp.empty((2, 3), dtype=jnp.float32),
            "input_shapes": [],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG([], no_unused_inputs=True),
        },
        {
            "testcase": "empty_int32",
            "callable": lambda: jnp.empty((4,), dtype=jnp.int32),
            "input_shapes": [],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG([], no_unused_inputs=True),
        },
        {
            "testcase": "empty_symbolic",
            "callable": lambda x: jnp.empty((x.shape[0], 2), dtype=x.dtype),
            "input_shapes": [("B", 3)],
        },
    ],
)
class EmptyPlugin(PrimitiveLeafPlugin):
    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        (out_var,) = eqn.outvars
        params = dict(getattr(eqn, "params", {}) or {})

        aval = getattr(out_var, "aval", None)
        shape = params.get("shape", getattr(aval, "shape", ()))
        dtype = np.dtype(params.get("dtype", getattr(aval, "dtype", np.float32)))
        if any(not isinstance(dim, (int, np.integer)) for dim in shape):
            lower_decomposition(ctx, eqn, partial(jnp.zeros, shape, dtype))
            return

        # ``lax.empty``'s reference lowering broadcasts a zero scalar, so the
        # uninitialised buffer is observable as zeros.
        ctx.bind_const_for_var(
            out_var, np.zeros(tuple(int(d) for d in shape), dtype=dtype)
        )


@register_native_primitive(
    jaxpr_primitive="empty2",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.cond.html",
    onnx=[
        {
            "component": "Constant",
            "doc": "https://onnx.ai/onnx/operators/onnx__Constant.html",
        }
    ],
    since="1.0.0",
    context="primitives.lax",
    component="empty2",
    testcases=[
        {
            "testcase": "gradient_of_cond",
            "callable": lambda x: jax.grad(
                lambda v: jax.lax.cond(
                    v[0] > 0, lambda u: u * jnp.exp(u), lambda u: u, v
                ).sum()
            )(x),
            "input_shapes": [(3,)],
            "post_check_onnx_graph": EG(["Greater -> If:3"], mode="any"),
        },
        {
            "testcase": "gradient_of_switch",
            "callable": lambda index, x: jax.grad(
                lambda v: jax.lax.switch(
                    index, [jnp.sin, lambda u: u**3, lambda u: u * jnp.tanh(u)], v
                ).sum()
            )(x),
            "input_values": [np.int32(1), np.array([1.0, -2.0, 3.0], np.float32)],
        },
    ],
)
class Empty2Plugin(PrimitiveLeafPlugin):
    """The placeholder for values that only another branch of ``cond`` computes.

    Reverse-mode differentiation returns them from every branch. JAX defines the
    placeholder as zero.
    """

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        (out_var,) = eqn.outvars
        ctx.bind_const_for_var(out_var, np.zeros((), dtype=out_var.aval.dtype))
