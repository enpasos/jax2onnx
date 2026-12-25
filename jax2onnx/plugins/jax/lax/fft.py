# jax2onnx/plugins/jax/lax/fft.py

from __future__ import annotations

import math
from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._complex_utils import ensure_packed_real_pair
from jax2onnx.plugins._ir_shapes import _stamp_type_and_shape
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _transform_back(x: jax.Array, *, length: Any) -> jax.Array:
    """Compute an inverse transform with a forward one.

    ONNX Runtime scales an inverse ``DFT`` with a float32 number, which loses
    precision unless the length is a power of two.
    """
    result = lax.fft(lax.conj(x), lax.FftType.FFT, (length,))
    return lax.complex(lax.real(result) / length, -lax.imag(result) / length)


def _transform_to_real(x: jax.Array, *, length: Any) -> jax.Array:
    """Compute ``IRFFT``, whose input leaves out the mirrored half of a spectrum."""
    arrays: Any = np if isinstance(length, int) else jnp
    positions = arrays.arange(length)
    is_mirrored = 2 * positions > length
    positions = arrays.where(is_mirrored, length - positions, positions)
    spectrum = jnp.take(x, positions, axis=-1, mode="clip")
    sign = arrays.where(is_mirrored, -1, 1)
    spectrum = lax.complex(lax.real(spectrum), sign * lax.imag(spectrum))
    return lax.real(lax.fft(spectrum, lax.FftType.IFFT, (length,)))


def _transform_each_axis(
    x: jax.Array, *, kind: str, lengths: tuple[Any, ...]
) -> jax.Array:
    """Transform one axis after the other, because ``DFT`` transforms a single one."""

    def transform(value: jax.Array, position: int, step: str) -> jax.Array:
        axis = value.ndim - len(lengths) + position
        moved = jnp.moveaxis(value, axis, -1)
        result = lax.fft(moved, lax.FftType[step], (lengths[position],))
        return jnp.moveaxis(result, -1, axis)

    last = len(lengths) - 1
    if kind == "RFFT":
        x, kind, positions = transform(x, last, kind), "FFT", range(last)
    elif kind == "IRFFT":
        for position in range(last):
            x = transform(x, position, "IFFT")
        return transform(x, last, kind)
    else:
        positions = range(last + 1)
    for position in positions:
        x = transform(x, position, kind)
    return x


@register_native_primitive(
    jaxpr_primitive=lax.fft_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.fft.html",
    onnx=[{"component": "DFT", "doc": "https://onnx.ai/onnx/operators/onnx__DFT.html"}],
    since="0.10.1",
    context="primitives.lax",
    component="fft",
    testcases=[
        {
            "testcase": "fft_complex64_1d",
            "callable": lambda x: lax.fft(x, "FFT", (4,)),
            "input_values": [
                np.array(
                    [1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j],
                    dtype=np.complex64,
                )
            ],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                [
                    {"path": "DFT", "counts": {"DFT": 1}},
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "fft_complex64_len8",
            "callable": lambda x: lax.fft(x, "FFT", (8,)),
            "input_values": [
                np.array(
                    [
                        0.0 + 0.0j,
                        1.0 + 1.0j,
                        2.0 + 0.0j,
                        0.0 - 3.0j,
                        -1.0 + 0.5j,
                        0.25 - 0.75j,
                        0.5 + 0.0j,
                        -0.125 + 0.25j,
                    ],
                    dtype=np.complex64,
                )
            ],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                [
                    {"path": "DFT", "counts": {"DFT": 1}},
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "fft_complex64_batch",
            "callable": lambda x: lax.fft(x, "FFT", (4,)),
            "input_values": [
                np.array(
                    [
                        [0.5 + 0.0j, -1.0 + 2.0j, 0.25 - 0.75j, 3.0 + 0.0j],
                        [1.0 - 1.5j, 0.0 + 0.5j, -2.5 + 1.25j, 0.75 - 0.25j],
                    ],
                    dtype=np.complex64,
                )
            ],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                [
                    {"path": "DFT", "counts": {"DFT": 1}},
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "fft_complex128_1d",
            "callable": lambda x: lax.fft(x, "FFT", (4,)),
            "input_values": [
                np.array(
                    [1.0 + 0.0j, -2.0 + 2.0j, 0.5 - 1.5j, 3.0 + 0.25j],
                    dtype=np.complex128,
                )
            ],
            "expected_output_dtypes": [np.float64],
            "post_check_onnx_graph": EG(
                [
                    {"path": "DFT", "counts": {"DFT": 1}},
                ],
                no_unused_inputs=True,
            ),
            "run_only_f64_variant": True,
        },
        {
            "testcase": "fft_complex128_len8",
            "callable": lambda x: lax.fft(x, "FFT", (8,)),
            "input_values": [
                np.array(
                    [
                        0.0 + 0.0j,
                        1.5 - 0.5j,
                        -2.0 + 3.0j,
                        0.25 + 1.0j,
                        -0.75 - 0.75j,
                        2.0 + 0.0j,
                        -1.0 + 0.5j,
                        0.5 - 1.25j,
                    ],
                    dtype=np.complex128,
                )
            ],
            "expected_output_dtypes": [np.float64],
            "post_check_onnx_graph": EG(
                [
                    {"path": "DFT", "counts": {"DFT": 1}},
                ],
                no_unused_inputs=True,
            ),
            "run_only_f64_variant": True,
        },
        {
            "testcase": "ifft_complex64_1d",
            "callable": lambda x: lax.fft(x, "IFFT", (4,)),
            "input_values": [
                np.array(
                    [1.0 + 0.0j, -2.0 + 2.0j, 0.5 - 1.5j, 3.0 + 0.25j],
                    dtype=np.complex64,
                )
            ],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                [
                    {"path": "DFT", "counts": {"DFT": 1}},
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "ifft_complex64_len8",
            "callable": lambda x: lax.fft(x, "IFFT", (8,)),
            "input_values": [
                np.array(
                    [
                        0.0 + 0.0j,
                        -1.5 + 1.0j,
                        2.0 - 0.5j,
                        -0.25 + 0.75j,
                        1.25 - 1.5j,
                        -2.0 + 0.25j,
                        0.5 + 0.5j,
                        -1.0 - 2.0j,
                    ],
                    dtype=np.complex64,
                )
            ],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                [
                    {"path": "DFT", "counts": {"DFT": 1}},
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "ifft_complex128_batch",
            "callable": lambda x: lax.fft(x, "IFFT", (4,)),
            "input_values": [
                np.array(
                    [
                        [0.5 + 0.0j, -1.0 + 2.0j, 0.25 - 0.75j, 3.0 + 0.0j],
                        [1.0 - 1.5j, 0.0 + 0.5j, -2.5 + 1.25j, 0.75 - 0.25j],
                    ],
                    dtype=np.complex128,
                )
            ],
            "expected_output_dtypes": [np.float64],
            "post_check_onnx_graph": EG(
                [
                    {"path": "DFT", "counts": {"DFT": 1}},
                ],
                no_unused_inputs=True,
            ),
            "run_only_f64_variant": True,
        },
        {
            "testcase": "rfft_real32_1d",
            "callable": lambda x: lax.fft(x, "RFFT", (4,)),
            "input_values": [
                np.array([0.0, 1.0, -2.0, 3.0], dtype=np.float32),
            ],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                [
                    {"path": "DFT", "counts": {"DFT": 1}},
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "rfft_real64_len8",
            "callable": lambda x: lax.fft(x, "RFFT", (8,)),
            "input_values": [
                np.array(
                    [0.5, -1.0, 2.0, -3.5, 4.0, -0.25, 1.5, -2.5],
                    dtype=np.float64,
                ),
            ],
            "expected_output_dtypes": [np.float64],
            "post_check_onnx_graph": EG(
                [
                    {"path": "DFT", "counts": {"DFT": 1}},
                ],
                no_unused_inputs=True,
            ),
            "run_only_f64_variant": True,
        },
        {
            "testcase": "irfft_complex64_1d",
            "callable": lambda x: lax.fft(x, "IRFFT", (8,)),
            "input_values": [
                np.array(
                    [
                        1.0 + 0.0j,
                        -2.0 + 1.5j,
                        0.5 - 0.25j,
                        3.0 + 0.75j,
                        -1.0 + 0.0j,
                    ],
                    dtype=np.complex64,
                ),
            ],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                [
                    "Unsqueeze:1x8x2 -> DFT:1x8x2 -> Squeeze:8x2 -> Gather:8",
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "irfft_complex128_len8",
            "callable": lambda x: lax.fft(x, "IRFFT", (8,)),
            "input_values": [
                np.array(
                    [
                        0.25 + 0.0j,
                        -1.5 + 0.5j,
                        2.0 - 1.25j,
                        -0.75 + 0.75j,
                        0.5 + 0.0j,
                    ],
                    dtype=np.complex128,
                ),
            ],
            "expected_output_dtypes": [np.float64],
            "post_check_onnx_graph": EG(
                [
                    "Unsqueeze:1x8x2 -> DFT:1x8x2 -> Squeeze:8x2 -> Gather:8",
                ],
                no_unused_inputs=True,
            ),
            "run_only_f64_variant": True,
        },
    ],
)
class FFTPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.fft`` to ``DFT``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        kind = lax.FftType(eqn.params["fft_type"]).name
        lengths = tuple(eqn.params["fft_lengths"])
        if not lengths:
            lower_decomposition(ctx, eqn, lambda x: x)
            return
        if len(lengths) > 1:
            lower_decomposition(
                ctx, eqn, _transform_each_axis, kind=kind, lengths=lengths
            )
            return
        (length,) = lengths
        if kind == "IRFFT":
            lower_decomposition(ctx, eqn, _transform_to_real, length=length)
            return
        (x_var,), (out_var,) = eqn.invars, eqn.outvars
        is_power_of_two = isinstance(length, int) and math.log2(length).is_integer()
        if (
            kind == "IFFT"
            and x_var.aval.dtype == jnp.complex128
            and not is_power_of_two
        ):
            lower_decomposition(ctx, eqn, _transform_back, length=length)
            return

        x = ctx.require_value_for_var(x_var)
        batch, size = x_var.aval.shape[:-1], x_var.aval.shape[-1]
        # DFT needs at least one axis before the transformed one.
        added = () if batch else (0,)
        leading = batch or (1,)
        if kind == "RFFT":
            channels = 1
            added = (*added, len(leading) + 1)
        else:
            channels = 2
            x, _ = ensure_packed_real_pair(ctx, x, name_hint="fft")
        dtype = x.dtype
        assert dtype is not None

        def allocate(shape: tuple[Any, ...]) -> ir.Value:
            output = ir.Value(name=ctx.fresh_name("fft"), type=ir.TensorType(dtype))
            _stamp_type_and_shape(output, shape)
            return output

        def constant(value: Any) -> ir.Value:
            return ctx.bind_const_for_var(object(), np.asarray(value, dtype=np.int64))

        if added:
            output = allocate((*leading, size, channels))
            x = ctx.builder.op("Unsqueeze", [x, constant(added)], output=output)
        shape = (*leading, out_var.aval.shape[-1], 2)
        # The length of the transform is that of the axis.
        inputs: list[ir.Value | None] = [x]
        attributes = {"inverse": int(kind == "IFFT"), "onesided": int(kind == "RFFT")}
        if ctx.builder.opset < 20:
            attributes["axis"] = len(leading)
        else:
            inputs += [None, constant(len(leading))]
        result = ctx.builder.op("DFT", inputs, attributes, output=allocate(shape))
        if not batch:
            output = allocate(shape[1:])
            result = ctx.builder.op("Squeeze", [result, constant((0,))], output=output)
        ctx.bind_value_for_var(out_var, result)
