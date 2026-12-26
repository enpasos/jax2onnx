# jax2onnx/plugins/jax/lax/rng_bit_generator.py

from __future__ import annotations

from typing import Any, cast

import jax
import numpy as np
import onnx_ir as ir

from jax2onnx.converter.faithfulness import UnfaithfulExportError
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.random._onnx_random import uniform_bits
from jax2onnx.plugins.jax.random._prng_mode import (
    NATIVE_RANDOM_CHOICE,
    threefry_enabled,
)
from jax2onnx.plugins.jax.random._threefry import normalized_shape
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.rng_bit_generator_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.rng_bit_generator.html",
    onnx=[
        {
            "component": "Identity",
            "doc": "https://onnx.ai/onnx/operators/onnx__Identity.html",
        },
        {
            "component": "RandomUniform",
            "doc": "https://onnx.ai/onnx/operators/onnx__RandomUniform.html",
        },
        {"component": "Cast", "doc": "https://onnx.ai/onnx/operators/onnx__Cast.html"},
        {
            "component": "MatMul",
            "doc": "https://onnx.ai/onnx/operators/onnx__MatMul.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="rng_bit_generator",
    testcases=[
        {
            "testcase": "rng_bit_generator_u32",
            "callable": lambda key: jax.lax.rng_bit_generator(
                key, shape=(2, 3), dtype=np.uint32
            ),
            "input_values": [np.asarray([0, 1], dtype=np.uint32)],
            "prng_mode": "onnx",
            "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(
                ["Identity", "RandomUniform:2x3x2 -> Mul -> Cast -> MatMul:2x3"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
    ],
)
class RngBitGeneratorPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.rng_bit_generator`` to random integers that ignore the key."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        if threefry_enabled():
            raise UnfaithfulExportError(
                "jax.lax.rng_bit_generator",
                "XLA generates these bits with an algorithm that depends on the "
                "backend, so the exported model cannot reproduce them.",
                [
                    "use jax.random with a key of the default 'threefry2x32' "
                    "generator, which exports exactly",
                    NATIVE_RANDOM_CHOICE,
                ],
            )
        key_var = eqn.invars[0]
        out_key_var, out_bits_var = eqn.outvars

        key_val = ctx.get_value_for_var(
            key_var, name_hint=ctx.fresh_name("rngbg_key_in")
        )
        out_key_spec = ctx.get_value_for_var(
            out_key_var, name_hint=ctx.fresh_name("rngbg_key_out")
        )

        key_name = getattr(out_key_spec, "name", None) or ctx.fresh_name("rngbg_key")
        key_out = cast(ir.Value, ctx.builder.Identity(key_val, _outputs=[key_name]))
        if getattr(out_key_spec, "type", None) is not None:
            key_out.type = out_key_spec.type
        if getattr(out_key_spec, "shape", None) is not None:
            key_out.shape = out_key_spec.shape
        _ensure_value_metadata(ctx, key_out)

        bits = uniform_bits(
            ctx,
            normalized_shape(out_bits_var.aval.shape),
            np.dtype(out_bits_var.aval.dtype),
        )
        ctx.bind_value_for_var(out_key_var, key_out)
        ctx.bind_value_for_var(out_bits_var, bits)
