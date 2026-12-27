# jax2onnx/plugins/lignax/export_ops.py

"""Lower the primitives of ``lignax.export_ops`` to ONNX Q/DQ nodes.

lignax binds these primitives itself under ``lowering_context(mode="qdq")`` and
owns their abstract evaluation and batching rules, so the plugins need neither
tracing patches nor lignax at import time.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib.util import find_spec
from typing import Any, Final

import jax
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import NativeLoweringContext
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._qdq_utils import (
    dequantize_linear,
    quantize_linear,
    zero_point_like,
)
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)

# Testcases import lignax when they run, so that other exports never load it.
_LIGNAX_INSTALLED: Final[bool] = find_spec("lignax") is not None
_DOC_URL: Final[str] = (
    "https://github.com/RhizomeResearch/lignax/blob/main/docs/storage-and-export.md"
)
_QUANTIZE_LINEAR: Final[dict[str, str]] = {
    "component": "QuantizeLinear",
    "doc": "https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html",
}
_DEQUANTIZE_LINEAR: Final[dict[str, str]] = {
    "component": "DequantizeLinear",
    "doc": "https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html",
}


def _qdq(function: str, *operands: Any, **params: Any) -> Callable[..., jax.Array]:
    """Call a lignax boundary function on the test input in Q/DQ mode."""

    def call(x: jax.Array) -> jax.Array:
        from lignax import export_ops

        with export_ops.lowering_context(mode="qdq"):
            result: jax.Array = getattr(export_ops, function)(x, *operands, **params)
        return result

    return call


def _operands(
    ctx: NativeLoweringContext, eqn: JaxprEqn, code_dtype: ir.DataType
) -> tuple[ir.Value, ir.Value, ir.Value]:
    """Return the data, scale and zero point; lignax omits a zero point of 0."""
    data, scale, *zero_point = map(ctx.require_value_for_var, eqn.invars)
    if zero_point:
        return data, scale, zero_point[0]
    return data, scale, zero_point_like(ctx, eqn.invars[1].aval.shape, code_dtype)


@register_native_primitive(
    jaxpr_primitive="lignax.dequantize_linear",
    jax_doc=_DOC_URL,
    onnx=[_DEQUANTIZE_LINEAR],
    since="0.21.0",
    context="primitives.lignax",
    component="dequantize_linear",
    testcases=(
        []
        if not _LIGNAX_INSTALLED
        else [
            {
                "testcase": "dequantize_linear_per_tensor",
                "callable": _qdq(
                    "dequantize_linear",
                    np.float32(0.25),
                    np.uint8(128),
                    axis=None,
                    block_size=None,
                    out_dtype="float32",
                ),
                "input_values": [np.array([[0, 128, 255], [1, 2, 3]], np.uint8)],
                "run_only_f32_variant": True,
                "post_check_onnx_graph": EG(
                    ["DequantizeLinear:2x3"],
                    must_absent=["Cast", "Mul", "Sub"],
                    no_unused_inputs=True,
                ),
            },
            {
                "testcase": "dequantize_linear_per_channel",
                "callable": _qdq(
                    "dequantize_linear",
                    np.array([0.5, 1.0, 2.0], np.float32),
                    None,
                    axis=1,
                    block_size=None,
                    out_dtype="float32",
                ),
                "input_values": [np.array([[-128, 0, 127], [1, 2, 3]], np.int8)],
                "run_only_f32_variant": True,
                "post_check_onnx_graph": EG(
                    [
                        (
                            "DequantizeLinear:2x3",
                            {"attrs": {"DequantizeLinear": {"axis": 1}}},
                        )
                    ],
                    must_absent=["Cast", "Mul"],
                    no_unused_inputs=True,
                ),
            },
            {
                "testcase": "dequantize_linear_per_block",
                "callable": _qdq(
                    "dequantize_linear",
                    np.array([[0.5, 1.0], [2.0, 4.0]], np.float32),
                    None,
                    axis=1,
                    block_size=2,
                    out_dtype="float32",
                ),
                "input_values": [np.array([[-128, 0, 1, 127], [1, 2, 3, 4]], np.int8)],
                "run_only_f32_variant": True,
                "post_check_onnx_graph": EG(
                    [
                        (
                            "DequantizeLinear:2x4",
                            {
                                "attrs": {
                                    "DequantizeLinear": {"axis": 1, "block_size": 2}
                                }
                            },
                        )
                    ],
                    no_unused_inputs=True,
                ),
            },
            {
                "testcase": "dequantize_linear_to_float16",
                "callable": _qdq(
                    "dequantize_linear",
                    np.float32(0.1),
                    None,
                    axis=None,
                    block_size=None,
                    out_dtype="float16",
                ),
                "input_values": [np.array([-128, -1, 0, 127], np.int8)],
                "expected_output_dtypes": [np.float16],
                "run_only_f32_variant": True,
                "post_check_onnx_graph": EG(
                    ["DequantizeLinear:4 -> Cast:4"], no_unused_inputs=True
                ),
            },
        ]
    ),
)
class DequantizeLinearPlugin(PrimitiveLeafPlugin):
    """Lower stored integer or low-precision codes to ``DequantizeLinear``."""

    def lower(self, ctx: NativeLoweringContext, eqn: JaxprEqn) -> None:
        code_dtype = numpy_dtype_to_ir(eqn.invars[0].aval.dtype)
        codes, scale, zero_point = _operands(ctx, eqn, code_dtype)
        (out_var,) = eqn.outvars
        result = dequantize_linear(
            ctx,
            codes,
            scale,
            zero_point,
            axis=eqn.params["axis"],
            block_size=eqn.params["block_size"],
            output=ctx.allocate_value_for_var(
                out_var, name_hint=ctx.fresh_name("dequantized")
            ),
        )
        ctx.bind_value_for_var(out_var, result)


@register_native_primitive(
    jaxpr_primitive="lignax.quantize_dequantize_linear",
    jax_doc=_DOC_URL,
    onnx=[_QUANTIZE_LINEAR, _DEQUANTIZE_LINEAR],
    since="0.21.0",
    context="primitives.lignax",
    component="quantize_dequantize_linear",
    testcases=(
        []
        if not _LIGNAX_INSTALLED
        else [
            {
                # From opset 21, ONNX Runtime cannot always optimize a Transpose
                # or Reshape behind an int8 pair (see the dependency guide).
                "testcase": "quantize_dequantize_linear_symmetric",
                "opset_version": 20,
                "callable": _qdq(
                    "quantize_dequantize_linear",
                    np.float32(0.5),
                    None,
                    qmin=-128,
                    qmax=127,
                    code_dtype="int8",
                    axis=None,
                    block_size=None,
                ),
                # Rounding ties, then values that saturate at either end.
                "input_values": [
                    np.array([[0.25, 0.75, -0.25], [-70.0, 70.0, 3.0]], np.float32)
                ],
                "run_only_f32_variant": True,
                "post_check_onnx_graph": EG(
                    [
                        (
                            "QuantizeLinear:2x3 -> DequantizeLinear:2x3",
                            {"inputs": {2: {"const": 0}}},
                        )
                    ],
                    must_absent=["Cast", "Clip", "Round"],
                    no_unused_inputs=True,
                ),
            },
            {
                "testcase": "quantize_dequantize_linear_asymmetric",
                "callable": _qdq(
                    "quantize_dequantize_linear",
                    np.float32(0.25),
                    np.uint8(10),
                    qmin=0,
                    qmax=255,
                    code_dtype="uint8",
                    axis=None,
                    block_size=None,
                ),
                "input_values": [
                    np.array([0.125, 0.375, -2.5, -9.0, 61.25, 80.0], np.float32)
                ],
                "run_only_f32_variant": True,
                "post_check_onnx_graph": EG(
                    [
                        (
                            "QuantizeLinear:6 -> DequantizeLinear:6",
                            {"inputs": {2: {"const": 10}}},
                        )
                    ],
                    no_unused_inputs=True,
                ),
            },
            {
                "testcase": "quantize_dequantize_linear_per_channel",
                "callable": _qdq(
                    "quantize_dequantize_linear",
                    np.array([0.25, 0.5, 1.0], np.float32),
                    None,
                    qmin=-128,
                    qmax=127,
                    code_dtype="int8",
                    axis=1,
                    block_size=None,
                ),
                "input_shapes": [("B", 3)],
                "run_only_f32_variant": True,
                "post_check_onnx_graph": EG(
                    [
                        (
                            "QuantizeLinear:Bx3 -> DequantizeLinear:Bx3",
                            {
                                "attrs": {
                                    "QuantizeLinear": {"axis": 1},
                                    "DequantizeLinear": {"axis": 1},
                                }
                            },
                        )
                    ],
                    symbols={"B": None},
                    no_unused_inputs=True,
                ),
            },
        ]
    ),
)
class QuantizeDequantizeLinearPlugin(PrimitiveLeafPlugin):
    """Lower a statically quantized activation to a Q/DQ pair."""

    def lower(self, ctx: NativeLoweringContext, eqn: JaxprEqn) -> None:
        params = eqn.params
        code_dtype = numpy_dtype_to_ir(params["code_dtype"])
        if (params["qmin"], params["qmax"]) != (code_dtype.min, code_dtype.max):
            raise ValueError(
                f"QuantizeLinear saturates to the full {code_dtype} range "
                f"[{code_dtype.min}, {code_dtype.max}]; got "
                f"[{params['qmin']}, {params['qmax']}]"
            )
        x, scale, zero_point = _operands(ctx, eqn, code_dtype)
        (out_var,) = eqn.outvars
        axis, block_size = params["axis"], params["block_size"]
        codes = quantize_linear(
            ctx, x, scale, zero_point, axis=axis, block_size=block_size
        )
        result = dequantize_linear(
            ctx,
            codes,
            scale,
            zero_point,
            axis=axis,
            block_size=block_size,
            output=ctx.allocate_value_for_var(
                out_var, name_hint=ctx.fresh_name("dequantized")
            ),
        )
        ctx.bind_value_for_var(out_var, result)
