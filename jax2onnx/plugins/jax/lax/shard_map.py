# jax2onnx/plugins/jax/lax/shard_map.py

from __future__ import annotations

from typing import Any, Iterable, Tuple, cast

import numpy as np
import jax
from jax.sharding import Mesh, PartitionSpec as P

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax._control_flow_utils import lower_jaxpr_eqns
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
    with_requested_dtype,
)


def _extract_inner_jaxpr(params: dict[str, Any]) -> Tuple[Any, Iterable[Any]]:
    inner = params.get("call_jaxpr") or params.get("jaxpr")
    if inner is None:
        raise ValueError("shard_map parameters missing inner jaxpr")
    if hasattr(inner, "jaxpr") and hasattr(inner, "consts"):
        return inner.jaxpr, getattr(inner, "consts")
    return inner, params.get("consts", ())


def _shard_map_inline_add(x: np.ndarray) -> np.ndarray:
    mesh = Mesh(jax.devices(), ("d",))

    @jax.shard_map(mesh=mesh, in_specs=(P(),), out_specs=P())
    def inner(val: np.ndarray) -> np.ndarray:
        return val + 1

    return cast(np.ndarray, inner(x))


def _shard_map_split_axis(x: np.ndarray) -> np.ndarray:
    mesh = Mesh(jax.devices()[:1], ("d",))

    @jax.shard_map(mesh=mesh, in_specs=P("d"), out_specs=P("d"))
    def inner(val: np.ndarray) -> np.ndarray:
        return val * 2

    return cast(np.ndarray, inner(x))


@register_native_primitive(
    jaxpr_primitive="shard_map",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.shard_map.html",
    onnx=[],
    since="0.10.2",
    context="primitives.lax",
    component="shard_map",
    testcases=[
        {
            "testcase": "shard_map_inline_add",
            "callable": _shard_map_inline_add,
            "input_values": [np.array([2.0], dtype=np.float32)],
            "expected_output_shapes": [(1,)],
            "expected_output_dtypes": [with_requested_dtype()],
            "post_check_onnx_graph": EG(["Add:1"], no_unused_inputs=True),
        }
    ],
)
class ShardMapPlugin(PrimitiveLeafPlugin):
    """Inline the body of a ``shard_map`` call directly into the current IR context."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        inner_jaxpr, consts = _extract_inner_jaxpr(eqn.params)

        ctx.bind_captured_arrays(inner_jaxpr.constvars, consts)

        for outer_var, inner_var in zip(eqn.invars, inner_jaxpr.invars):
            if outer_var.aval.shape != inner_var.aval.shape:
                raise NotImplementedError(
                    "The function in jax.shard_map takes a part of the array "
                    f"{outer_var.aval}. Export it with a mesh of one device."
                )
            ctx.bind_value_for_var(inner_var, ctx.get_value_for_var(outer_var))

        lower_jaxpr_eqns(ctx, inner_jaxpr, source="shard_map")

        for outer_var, inner_var in zip(eqn.outvars, inner_jaxpr.outvars):
            ctx.bind_value_for_var(outer_var, ctx.get_value_for_var(inner_var))


@register_native_primitive(
    jaxpr_primitive="pvary",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.pvary.html",
    onnx=[],
    since="0.22.0",
    context="primitives.lax",
    component="pvary",
    testcases=[
        {
            "testcase": "shard_map_split_axis",
            "callable": _shard_map_split_axis,
            "input_values": [np.array([[2.0, 3.0]], dtype=np.float32)],
            "expected_output_shapes": [(1, 2)],
            "expected_output_dtypes": [with_requested_dtype()],
            "post_check_onnx_graph": EG(["Mul:1x2"], no_unused_inputs=True),
        }
    ],
)
class PVaryPlugin(PrimitiveLeafPlugin):
    """The values stay the same. JAX notes that they can differ between devices."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        for operand, result in zip(eqn.invars, eqn.outvars, strict=True):
            ctx.bind_value_for_var(result, ctx.get_value_for_var(operand))
