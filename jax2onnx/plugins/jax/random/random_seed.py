# jax2onnx/plugins/jax/random/random_seed.py

"""Lowering for JAX PRNG seed primitives."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import onnx_ir as ir

import jax

from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import DimInput
from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.plugins.jax.random._prng_mode import threefry_enabled
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _shape_dims(shape: ir.Shape | tuple[int, ...] | None) -> tuple[DimInput, ...]:
    if shape is None:
        return ()
    dims = getattr(shape, "dims", None)
    if dims is None:
        try:
            shape_dims: tuple[DimInput, ...] = tuple(shape)
            return shape_dims
        except TypeError:
            return ()
    shape_dims = tuple(dims)
    return shape_dims


def _const_array(
    ctx: LoweringContextProtocol,
    arr: np.ndarray[Any, np.dtype[Any]],
    *,
    name_hint: str,
) -> ir.Value:
    """Emit a constant through the builder so function-mode and dedup policies apply."""
    result: ir.Value = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name(name_hint), array=arr
    )
    return result


def _unsqueeze(ctx: LoweringContextProtocol, value: ir.Value, axis: int) -> ir.Value:
    axes = _const_array(
        ctx, np.asarray([axis], dtype=np.int64), name_hint="unsqueeze_axes"
    )
    base_dims = _shape_dims(value.shape)
    squeezed_shape: tuple[DimInput, ...] = (1,) + tuple(
        int(d) if isinstance(d, (int, np.integer)) else d for d in base_dims
    )
    squeezed = cast(
        ir.Value,
        ctx.builder.Unsqueeze(value, axes, _outputs=[ctx.fresh_name("unsqueeze")]),
    )
    squeezed.type = value.type
    squeezed.shape = ir.Shape(squeezed_shape)
    return squeezed


def _high_word(ctx: LoweringContextProtocol, seed: ir.Value) -> ir.Value:
    as_u64 = cast(
        ir.Value,
        ctx.builder.Cast(
            seed,
            _outputs=[ctx.fresh_name("seed_u64")],
            to=int(ir.DataType.UINT64.value),
        ),
    )
    as_u64.type = ir.TensorType(ir.DataType.UINT64)
    as_u64.shape = seed.shape
    amount = _const_array(ctx, np.asarray(32, dtype=np.uint64), name_hint="seed_shift")
    shifted = cast(
        ir.Value,
        ctx.builder.BitShift(
            as_u64,
            amount,
            direction="RIGHT",
            _outputs=[ctx.fresh_name("seed_hi64")],
        ),
    )
    shifted.type = ir.TensorType(ir.DataType.UINT64)
    shifted.shape = seed.shape
    high = cast(
        ir.Value,
        ctx.builder.Cast(
            shifted,
            _outputs=[ctx.fresh_name("seed_hi")],
            to=int(ir.DataType.UINT32.value),
        ),
    )
    high.type = ir.TensorType(ir.DataType.UINT32)
    high.shape = seed.shape
    return high


@register_native_primitive(
    jaxpr_primitive="random_seed",
    jax_doc="https://jax.readthedocs.io/en/latest/_autosummary/jax.random.PRNGKey.html",
    onnx=[
        {
            "component": "Concat",
            "doc": "https://onnx.ai/onnx/operators/onnx__Concat.html",
        },
        {
            "component": "Cast",
            "doc": "https://onnx.ai/onnx/operators/onnx__Cast.html",
        },
    ],
    since="0.2.0",
    context="primitives.random",
    component="random_seed",
    testcases=[
        {
            "testcase": "random_seed_basic",
            "callable": lambda seed: jax.random.PRNGKey(seed),
            "input_shapes": [()],
            "input_dtypes": [np.int32],
            "expected_output_shapes": [(2,)],
            "expected_output_dtypes": [np.dtype(np.uint32)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "Cast -> Unsqueeze:1 -> Concat:2",
                        "inputs": {0: {"const": 0.0}},
                    }
                ],
                no_unused_inputs=True,
            ),
        }
    ],
)
class RandomSeedPlugin(PrimitiveLeafPlugin):
    """Lower ``random_seed`` to a deterministic uint32 key pair [0, seed]."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        seed_var = eqn.invars[0]
        out_var = eqn.outvars[0]

        seed_value = ctx.get_value_for_var(seed_var, name_hint=ctx.fresh_name("seed"))

        cast_target = cast(
            ir.Value,
            ctx.builder.Cast(
                seed_value,
                _outputs=[ctx.fresh_name("seed_u32")],
                to=int(ir.DataType.UINT32.value),
            ),
        )
        cast_target.type = ir.TensorType(ir.DataType.UINT32)
        cast_target.shape = seed_value.shape

        seed_vector = _unsqueeze(ctx, cast_target, axis=0)

        seed_dtype = np.dtype(seed_var.aval.dtype)
        if threefry_enabled() and seed_dtype.itemsize == 8:
            # JAX keeps the high word of a 64-bit seed: key = [seed >> 32, seed].
            zero_vector = _unsqueeze(ctx, _high_word(ctx, seed_value), axis=0)
        else:
            zero_vector = _const_array(
                ctx, np.asarray([0], dtype=np.uint32), name_hint="prng_zero"
            )

        key_value = cast(
            ir.Value,
            ctx.builder.Concat(
                zero_vector,
                seed_vector,
                axis=0,
                _outputs=[ctx.fresh_name("prng_key")],
            ),
        )
        key_value.type = ir.TensorType(ir.DataType.UINT32)
        key_value.shape = ir.Shape((2,))

        ctx.bind_value_for_var(out_var, key_value)


@register_native_primitive(
    jaxpr_primitive="random_unwrap",
    jax_doc="https://jax.readthedocs.io/en/latest/_autosummary/jax.random.key.html",
    onnx=[
        {
            "component": "Identity",
            "doc": "https://onnx.ai/onnx/operators/onnx__Identity.html",
        }
    ],
    since="0.2.0",
    context="primitives.random",
    component="random_unwrap",
    testcases=[],
)
class RandomUnwrapPlugin(PrimitiveLeafPlugin):
    """Forward the uint32 key produced by ``random_seed``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        key_var = eqn.invars[0]
        out_var = eqn.outvars[0]
        key_value = ctx.get_value_for_var(key_var, name_hint=ctx.fresh_name("prng"))
        ctx.bind_value_for_var(out_var, key_value)


@register_native_primitive(
    jaxpr_primitive="random_wrap",
    jax_doc="https://jax.readthedocs.io/en/latest/_autosummary/jax.random.wrap_key.html",
    onnx=[
        {
            "component": "Identity",
            "doc": "https://onnx.ai/onnx/operators/onnx__Identity.html",
        }
    ],
    since="0.7.2",
    context="primitives.random",
    component="random_wrap",
    testcases=[],
)
class RandomWrapPlugin(PrimitiveLeafPlugin):
    """No-op wrapper around PRNG keys."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        key_var = eqn.invars[0]
        out_var = eqn.outvars[0]
        key_value = ctx.get_value_for_var(key_var, name_hint=ctx.fresh_name("prng"))
        ctx.bind_value_for_var(out_var, key_value)
