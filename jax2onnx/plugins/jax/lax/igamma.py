# jax2onnx/plugins/jax/lax/igamma.py

"""Incomplete gamma functions, computed with the series and fractions of JAX."""

from __future__ import annotations

import jax
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_special_function
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive="igamma",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.igamma.html",
    onnx=[
        {"component": "Loop", "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html"},
        {"component": "Exp", "doc": "https://onnx.ai/onnx/operators/onnx__Exp.html"},
        {"component": "Log", "doc": "https://onnx.ai/onnx/operators/onnx__Log.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="igamma",
    testcases=[
        {
            "testcase": "igamma_basic",
            "callable": lambda *args: jax.lax.igamma(*args),
            "input_values": [
                np.asarray([1.0, 2.5, 5.0, 10.0, 0.12, 0.15, 30.0], dtype=np.float32),
                np.asarray([0.5, 3.0, 4.0, 12.0, 12.2, 1e-3, 80.0], dtype=np.float32),
            ],
            "rtol_f32": 2e-6,
            "atol_f32": 1e-7,
            "rtol_f64": 1e-13,
            "atol_f64": 1e-15,
            "post_check_onnx_graph": EG(["Loop"], mode="any", no_unused_inputs=True),
        },
        {
            "testcase": "igamma_limits",
            "callable": lambda *args: jax.lax.igamma(*args),
            "input_values": [
                np.asarray([0.5, 1.5, 3.0, 0.0, -1.0, 2.0], dtype=np.float32),
                np.asarray([0.0, 0.0, np.inf, 2.0, 1.0, np.nan], dtype=np.float32),
            ],
            "rtol_f32": 2e-6,
            "atol_f32": 0.0,
            "rtol_f64": 1e-13,
            "atol_f64": 0.0,
            "post_check_onnx_graph": EG(["Loop"], mode="any", no_unused_inputs=True),
        },
    ],
)
class IGammaPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.igamma``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_special_function(ctx, eqn)


@register_native_primitive(
    jaxpr_primitive="igammac",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.igammac.html",
    onnx=[
        {"component": "Loop", "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html"},
        {"component": "Exp", "doc": "https://onnx.ai/onnx/operators/onnx__Exp.html"},
        {"component": "Log", "doc": "https://onnx.ai/onnx/operators/onnx__Log.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="igammac",
    testcases=[
        {
            "testcase": "igammac_basic",
            "callable": lambda *args: jax.lax.igammac(*args),
            "input_values": [
                np.asarray([1.0, 2.5, 5.0, 10.0, 0.12, 0.15, 30.0], dtype=np.float32),
                np.asarray([0.5, 3.0, 4.0, 12.0, 12.2, 1e-3, 80.0], dtype=np.float32),
            ],
            "rtol_f32": 2e-5,
            "atol_f32": 1e-30,
            "rtol_f64": 1e-12,
            "atol_f64": 1e-30,
            "post_check_onnx_graph": EG(["Loop"], mode="any", no_unused_inputs=True),
        },
        {
            "testcase": "igammac_limits",
            "callable": lambda *args: jax.lax.igammac(*args),
            "input_values": [
                np.asarray([0.5, 1.5, 3.0, 0.0, -1.0, 2.0], dtype=np.float32),
                np.asarray([0.0, 0.0, np.inf, 2.0, 1.0, np.nan], dtype=np.float32),
            ],
            "rtol_f32": 2e-6,
            "atol_f32": 0.0,
            "rtol_f64": 1e-13,
            "atol_f64": 0.0,
            "post_check_onnx_graph": EG(["Loop"], mode="any", no_unused_inputs=True),
        },
    ],
)
class IGammaCPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.igammac``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_special_function(ctx, eqn)


@register_native_primitive(
    jaxpr_primitive="igamma_grad_a",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.igamma_grad_a.html",
    onnx=[
        {"component": "Loop", "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html"},
        {"component": "Exp", "doc": "https://onnx.ai/onnx/operators/onnx__Exp.html"},
        {"component": "Log", "doc": "https://onnx.ai/onnx/operators/onnx__Log.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="igamma_grad_a",
    testcases=[
        {
            "testcase": "igamma_grad_a_basic",
            "callable": lambda *args: jax.lax.igamma_grad_a(*args),
            "input_values": [
                np.asarray([1.0, 2.5, 5.0, 10.0, 0.12, 0.15, 30.0], dtype=np.float32),
                np.asarray([0.5, 3.0, 4.0, 12.0, 12.2, 1e-3, 80.0], dtype=np.float32),
            ],
            "rtol_f32": 1e-4,
            "atol_f32": 1e-6,
            "rtol_f64": 1e-11,
            "atol_f64": 1e-14,
            "post_check_onnx_graph": EG(["Loop"], mode="any", no_unused_inputs=True),
        },
    ],
)
class IGammaGradAPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.igamma_grad_a``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_special_function(ctx, eqn)


@register_native_primitive(
    jaxpr_primitive="random_gamma_grad",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.random_gamma_grad.html",
    onnx=[
        {"component": "Loop", "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html"},
        {"component": "Exp", "doc": "https://onnx.ai/onnx/operators/onnx__Exp.html"},
        {"component": "Log", "doc": "https://onnx.ai/onnx/operators/onnx__Log.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.22.0",
    context="primitives.lax",
    component="random_gamma_grad",
    testcases=[
        {
            "testcase": "random_gamma_grad_basic",
            "callable": lambda *args: jax.lax.random_gamma_grad(*args),
            "input_values": [
                np.asarray([1.0, 2.5, 5.0, 10.0, 0.12, 0.15, 30.0], dtype=np.float32),
                np.asarray([0.5, 3.0, 4.0, 12.0, 12.2, 1e-3, 80.0], dtype=np.float32),
            ],
            "rtol_f32": 1e-4,
            "atol_f32": 1e-6,
            "rtol_f64": 1e-11,
            "atol_f64": 1e-14,
            "post_check_onnx_graph": EG(["Loop"], mode="any", no_unused_inputs=True),
        },
    ],
)
class RandomGammaGradPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.random_gamma_grad``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_special_function(ctx, eqn)
