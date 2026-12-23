# jax2onnx/plugins/jax/lax/reduce_window.py

from __future__ import annotations

from typing import Any, cast

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax._window_layout import lower_window_extreme
from jax2onnx.plugins.jax.lax.reduce_window_sum import ReduceWindowSumPlugin
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _canonical_reducer_name(name: str | None) -> str | None:
    if name is None:
        return None

    base = name.split(".")[-1]
    alias_map = {
        "maximum": "max",
        "minimum": "min",
        "logical_and": "and",
        "logical_or": "or",
        "logical_xor": "xor",
    }
    return alias_map.get(base, base)


def _extract_reducer_primitive_name(jaxpr_obj: Any) -> str | None:
    jaxpr = getattr(jaxpr_obj, "jaxpr", jaxpr_obj)
    eqns = tuple(getattr(jaxpr, "eqns", ()) or ())
    outvars = tuple(getattr(jaxpr, "outvars", ()) or ())
    if len(eqns) != 1 or len(outvars) != 1:
        return None
    inner_eqn = eqns[0]
    inner_outvars = tuple(getattr(inner_eqn, "outvars", ()) or ())
    if len(inner_outvars) != 1 or inner_outvars[0] != outvars[0]:
        return None
    primitive = getattr(inner_eqn, "primitive", None)
    return _canonical_reducer_name(getattr(primitive, "name", None))


def _extract_scalar_literal(invar: Any) -> np.ndarray | None:
    if hasattr(invar, "val"):
        value = np.asarray(getattr(invar, "val"))
        if value.ndim == 0:
            return cast(np.ndarray, value)
    return None


def _is_identity_init(
    reducer: str, init_arr: np.ndarray[Any, np.dtype[Any]], dtype: np.dtype[Any]
) -> bool:
    val: Any = init_arr.item()
    if reducer == "add":
        return bool(np.asarray(val == 0))
    # NumPy does not rank the bfloat16 extension type under np.floating.
    if reducer == "max":
        if jnp.issubdtype(dtype, jnp.floating):
            return bool(np.isneginf(val))
        if np.issubdtype(dtype, np.integer):
            return int(val) == np.iinfo(dtype).min
        return dtype == np.bool_ and not val
    if reducer == "min":
        if jnp.issubdtype(dtype, jnp.floating):
            return bool(np.isposinf(val))
        if np.issubdtype(dtype, np.integer):
            return int(val) == np.iinfo(dtype).max
        return dtype == np.bool_ and bool(val)
    return False


@register_native_primitive(
    jaxpr_primitive=lax.reduce_window_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.reduce_window.html",
    onnx=[
        {
            "component": "Conv",
            "doc": "https://onnx.ai/onnx/operators/onnx__Conv.html",
        },
        {
            "component": "MaxPool",
            "doc": "https://onnx.ai/onnx/operators/onnx__MaxPool.html",
        },
        {"component": "Neg", "doc": "https://onnx.ai/onnx/operators/onnx__Neg.html"},
    ],
    since="0.12.1",
    context="primitives.lax",
    component="reduce_window",
    testcases=[
        {
            "testcase": "reduce_window_add_lambda",
            "callable": lambda x: jax.lax.reduce_window(
                x,
                0.0,
                lambda a, b: a + b,
                window_dimensions=(2, 2),
                window_strides=(1, 1),
                padding=((0, 1), (0, 1)),
            ),
            "input_shapes": [(3, 3)],
            "post_check_onnx_graph": EG(
                ["Unsqueeze -> Unsqueeze -> Conv -> Squeeze"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "reduce_window_max_lambda",
            "callable": lambda x: jax.lax.reduce_window(
                x,
                -jnp.inf,
                lambda a, b: jnp.maximum(a, b),
                window_dimensions=(2, 2),
                window_strides=(1, 1),
                padding=((0, 1), (0, 1)),
            ),
            "input_values": [
                np.asarray(
                    [[1.0, -2.0, 3.0], [0.5, 4.0, -1.0], [-3.0, 2.0, 0.0]],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Unsqueeze -> Unsqueeze -> MaxPool -> Squeeze"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "reduce_window_min_lambda_stride",
            "callable": lambda x: jax.lax.reduce_window(
                x,
                jnp.inf,
                lambda a, b: jnp.minimum(a, b),
                window_dimensions=(2, 2),
                window_strides=(2, 1),
                padding=((0, 1), (1, 0)),
            ),
            "input_values": [
                np.asarray(
                    [[1.0, -2.0, 3.0], [0.5, 4.0, -1.0], [-3.0, 2.0, 0.0]],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Unsqueeze -> Unsqueeze -> Neg -> MaxPool -> Neg -> Squeeze"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
    ],
)
class ReduceWindowPlugin(PrimitiveLeafPlugin):
    """Lower `lax.reduce_window` for `add`, `max`, and `min` reducers."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        params = getattr(eqn, "params", {})
        reducer_name = _extract_reducer_primitive_name(params.get("jaxpr"))
        if eqn.invars[0].aval.dtype == np.bool_:
            reducer_name = {"or": "max", "and": "min"}.get(
                str(reducer_name), reducer_name
            )
        if reducer_name not in {"add", "max", "min"}:
            raise NotImplementedError(
                "reduce_window currently supports reducer jaxpr primitives: add/max/min"
            )

        consts = tuple(params.get("consts", ()) or ())
        if consts:
            raise NotImplementedError(
                "reduce_window with captured reducer constants is not yet supported"
            )

        if len(eqn.invars) < 2:
            raise ValueError("reduce_window expects operand and init value inputs")
        init_lit = _extract_scalar_literal(eqn.invars[1])
        if init_lit is None:
            raise NotImplementedError(
                "reduce_window currently requires a scalar literal init value"
            )

        operand_var = eqn.invars[0]
        aval_dtype = getattr(getattr(operand_var, "aval", None), "dtype", None)
        if aval_dtype is None:
            raise TypeError("reduce_window operand dtype is unknown")
        np_dtype = np.dtype(aval_dtype)

        if not _is_identity_init(reducer_name, init_lit, np_dtype):
            raise NotImplementedError(
                f"reduce_window with reducer='{reducer_name}' currently requires its identity init value"
            )

        if reducer_name == "add":
            # Reuse the already-featured Conv/LpPool reduce_window_sum lowering.
            ReduceWindowSumPlugin().lower(ctx, eqn)
            return

        lower_window_extreme(
            ctx, eqn, minimum=reducer_name == "min", name="reduce_window"
        )
