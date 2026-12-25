# jax2onnx/plugins/jax/lax/nextafter.py

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def neighbour(x: jax.Array, direction: jax.Array) -> jax.Array:
    """Return the next floating-point number after a finite ``x``.

    ``direction`` is 1 for the next larger number, -1 for the next smaller one,
    and 0 for ``x`` itself. Adding slightly more than half a unit in the last
    place moves a number by exactly one unit, because the sum is rounded to the
    nearest number (Rump, Zimmermann, Boldo and Melquiond: Computing predecessor
    and successor in rounding to nearest, 2009). Small numbers are scaled first,
    so that this step does not vanish among the subnormal numbers.
    """
    info = jnp.finfo(x.dtype)
    digits = info.nmant + 1
    unit = 2.0**-digits
    smallest = float(info.smallest_subnormal)
    # ONNX Runtime does not round between operations on 16-bit numbers. The
    # conversion at the end rounds the sum, so calculate in float32 until then.
    dtype = jnp.float32 if info.bits == 16 else x.dtype

    def constant(value: float) -> jax.Array:
        return jnp.asarray(value, dtype)

    value = x.astype(dtype)
    small = jnp.abs(value) < constant(smallest * 2.0 ** (2 * digits + 1))
    scale = jnp.where(small, constant(2.0**digits), constant(1))
    scaled = value * scale
    step = jnp.maximum(
        jnp.abs(scaled) * constant(unit * (1 + 2 * unit)),
        constant(smallest * 2.0**digits),
    )
    return ((scaled + direction.astype(dtype) * step) / scale).astype(x.dtype)


def _nextafter(x: jax.Array, y: jax.Array) -> jax.Array:
    largest = jnp.asarray(jnp.finfo(x.dtype).max, x.dtype)
    infinite = jnp.abs(x) == jnp.asarray(np.inf, x.dtype)
    moved = neighbour(x, jnp.sign(y - x))
    moved = jnp.where(infinite, jnp.clip(x, -largest, largest), moved)
    return jnp.where((x == y) | jnp.isnan(y), y, moved)


@register_native_primitive(
    jaxpr_primitive=jax.lax.nextafter_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.nextafter.html",
    onnx=[
        {"component": "Abs", "doc": "https://onnx.ai/onnx/operators/onnx__Abs.html"},
        {"component": "Max", "doc": "https://onnx.ai/onnx/operators/onnx__Max.html"},
        {"component": "Sign", "doc": "https://onnx.ai/onnx/operators/onnx__Sign.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
        {
            "component": "Equal",
            "doc": "https://onnx.ai/onnx/operators/onnx__Equal.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="nextafter",
    testcases=[
        {
            "testcase": "nextafter_vector",
            "callable": lambda x, y: jax.lax.nextafter(x, y),
            "input_values": [
                np.asarray([0.0, 1.0, -1.0, 10.0, -10.0], dtype=np.float32),
                np.asarray([1.0, 0.0, 0.0, -20.0, 20.0], dtype=np.float32),
            ],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Max:5", "Sign:5", "Where:5"],
                must_absent=["Log", "Pow"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "nextafter_special_values",
            "callable": lambda x, y: jax.lax.nextafter(x, y),
            "input_values": [
                np.asarray(
                    [
                        np.inf,
                        -np.inf,
                        0.0,
                        -0.0,
                        np.finfo(np.float32).tiny,
                        -np.finfo(np.float32).tiny,
                    ],
                    dtype=np.float32,
                ),
                np.asarray([0.0, 0.0, -1.0, 1.0, 0.0, 0.0], dtype=np.float32),
            ],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Abs:6 -> Equal:6 -> Where:6 -> Where:6"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "nextafter_broadcast",
            "callable": lambda x, y: jnp.nextafter(x, y),
            "input_values": [
                np.asarray([0.5, 1.0, -8.0, 0.0], dtype=np.float32),
                np.arange(-6, 6, dtype=np.float32).reshape(3, 4),
            ],
            "run_only_f32_variant": True,
        },
    ],
)
class NextAfterPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.nextafter`` with arithmetic instead of bit operations."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, _nextafter)
