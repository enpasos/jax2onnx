# jax2onnx/plugins/jax/lax/collectives.py

"""Collective reductions over an axis that ``jax.vmap`` has turned into data.

Under ``vmap(..., axis_name="batch")`` JAX rewrites ``psum(x, "batch")`` to the
``psum`` primitive with a positional axis, which is an ordinary reduction.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any, Final

import jax
import jax.numpy as jnp

from jax2onnx._compat.jax import JaxprEqn, named_axis_size
from jax2onnx.converter.faithfulness import UnfaithfulExportError
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax._reduce_utils import lower_reduction
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)
from jax2onnx.utils.shape_poly import is_dim_expr

_REDUCTIONS: Final[dict[str, str]] = {
    "psum": "ReduceSum",
    "pmax": "ReduceMax",
    "pmin": "ReduceMin",
}


def _pmean_with_symbolic_axes(original: Callable[..., Any]) -> Callable[..., Any]:
    """Let ``pmean`` divide by the size of a symbolic batch.

    JAX divides by the size as a Python number, which a symbolic one is not.
    """

    def pmean(x: Any, axis_name: Any) -> Any:
        names = axis_name if isinstance(axis_name, (tuple, list)) else (axis_name,)
        if any(isinstance(name, int) for name in names):
            return original(x, axis_name)
        sizes = [named_axis_size(name) for name in names]
        if not any(is_dim_expr(size) for size in sizes):
            return original(x, axis_name)
        count = jnp.asarray(math.prod(sizes))
        return jax.tree.map(
            lambda total: total / count, jax.lax.psum(x, axis_name=axis_name)
        )

    return pmean


def _lower_collective(ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
    name = eqn.primitive.name
    axes = tuple(eqn.params["axes"])
    named = [axis for axis in axes if not isinstance(axis, int)]
    if named:
        raise UnfaithfulExportError(
            f"jax.lax.{name} over the mesh axis {', '.join(map(repr, named))}",
            "it combines values of several devices, and an ONNX model runs on one.",
            ["export the function that computes the whole batch on one device"],
        )
    if eqn.params.get("axis_index_groups") is not None:
        raise NotImplementedError(f"jax.lax.{name} with axis_index_groups")
    lower_reduction(ctx, eqn, op_type=_REDUCTIONS[name], allow_dtype_param=False)


@register_native_primitive(
    jaxpr_primitive="psum",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.psum.html",
    onnx=[
        {
            "component": "ReduceSum",
            "doc": "https://onnx.ai/onnx/operators/onnx__ReduceSum.html",
        }
    ],
    since="0.22.0",
    context="primitives.lax",
    component="psum",
    testcases=[
        {
            "testcase": "psum_vmap_axis",
            "callable": lambda x: jax.vmap(
                lambda row: row - jax.lax.psum(row, "batch"), axis_name="batch"
            )(x),
            "input_shapes": [(3, 4)],
            "post_check_onnx_graph": EG(["ReduceSum"], search_functions=False),
        },
        {
            "testcase": "pmean_vmap_axis",
            "callable": lambda x: jax.vmap(
                lambda row: row - jax.lax.pmean(row, "batch"), axis_name="batch"
            )(x),
            "input_shapes": [("B", 4)],
        },
    ],
)
class PSumPlugin(PrimitiveLeafPlugin):
    """Lower ``psum`` over positional axes to ``ReduceSum``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        _lower_collective(ctx, eqn)

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return [
            MonkeyPatchSpec(
                target="jax.lax",
                attr="pmean",
                make_value=_pmean_with_symbolic_axes,
                delete_if_missing=False,
            )
        ]


@register_native_primitive(
    jaxpr_primitive="pmax",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.pmax.html",
    onnx=[
        {
            "component": "ReduceMax",
            "doc": "https://onnx.ai/onnx/operators/onnx__ReduceMax.html",
        }
    ],
    since="0.22.0",
    context="primitives.lax",
    component="pmax",
    testcases=[
        {
            "testcase": "pmax_vmap_axis",
            "callable": lambda x: jax.vmap(
                lambda row: row - jax.lax.pmax(row, "batch"), axis_name="batch"
            )(x),
            "input_shapes": [(3, 4)],
        },
    ],
)
class PMaxPlugin(PrimitiveLeafPlugin):
    """Lower ``pmax`` over positional axes to ``ReduceMax``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        _lower_collective(ctx, eqn)


@register_native_primitive(
    jaxpr_primitive="pmin",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.pmin.html",
    onnx=[
        {
            "component": "ReduceMin",
            "doc": "https://onnx.ai/onnx/operators/onnx__ReduceMin.html",
        }
    ],
    since="0.22.0",
    context="primitives.lax",
    component="pmin",
    testcases=[
        {
            "testcase": "pmin_vmap_axis",
            "callable": lambda x: jax.vmap(
                lambda row: row - jax.lax.pmin(row, "batch"), axis_name="batch"
            )(x),
            "input_shapes": [(3, 4)],
        },
    ],
)
class PMinPlugin(PrimitiveLeafPlugin):
    """Lower ``pmin`` over positional axes to ``ReduceMin``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        _lower_collective(ctx, eqn)
