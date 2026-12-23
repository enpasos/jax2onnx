# jax2onnx/plugins/jax/lax/platform_index.py

"""The branch that an export takes from ``jax.lax.platform_dependent``."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def exported_platform(platforms: Sequence[Sequence[str] | None]) -> int:
    """Index of the branch to export: the one for CPUs, or else the default.

    The choice does not depend on the machine that exports the model.
    """
    for index, names in enumerate(platforms):
        if names is not None and "cpu" in names:
            return index
    if None in platforms:
        return list(platforms).index(None)
    raise NotImplementedError(
        "jax.lax.platform_dependent has no code for this export: pass a `cpu` or a "
        "`default` branch"
    )


@register_native_primitive(
    jaxpr_primitive="platform_index",
    jax_doc=(
        "https://docs.jax.dev/en/latest/_autosummary/jax.lax.platform_dependent.html"
    ),
    onnx=[],
    since="0.21.1",
    context="primitives.lax",
    component="platform_index",
    testcases=[
        {
            "testcase": "platform_dependent_cpu",
            "callable": lambda x: jax.lax.platform_dependent(
                x, cpu=lambda v: v + 1.0, default=lambda v: v * 2.0
            ),
            "input_shapes": [(3,)],
            "post_check_onnx_graph": EG(["Add:3"], no_unused_inputs=True),
        },
        {
            "testcase": "platform_dependent_default",
            "callable": lambda x: jax.lax.platform_dependent(
                x, tpu=lambda v: v + 1.0, default=lambda v: v * 2.0
            ),
            "input_shapes": [("B", 3)],
            "post_check_onnx_graph": EG(["Mul:Bx3"], no_unused_inputs=True),
        },
    ],
)
class PlatformIndexPlugin(PrimitiveLeafPlugin):
    """Bind the index as a constant; ``cond`` inlines the branch itself."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        index = exported_platform(eqn.params["platforms"])
        ctx.bind_const_for_var(eqn.outvars[0], np.asarray(index, dtype=np.int32))
