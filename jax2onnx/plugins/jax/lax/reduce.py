# jax2onnx/plugins/jax/lax/reduce.py

from __future__ import annotations

from collections.abc import Callable, Sequence
import math

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._reducers import (
    MONOIDS,
    array_reducer,
    fold,
    identity,
    monoid_name,
    starts_with_identity,
)
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.reduce_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.reduce.html",
    onnx=[
        {
            "component": "ReduceMax",
            "doc": "https://onnx.ai/onnx/operators/onnx__ReduceMax.html",
        },
        {
            "component": "ReduceMin",
            "doc": "https://onnx.ai/onnx/operators/onnx__ReduceMin.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="reduce",
    testcases=[
        {
            "testcase": "reduce_max_lambda",
            "callable": lambda x: jax.lax.reduce(
                x,
                -np.inf,
                lambda a, b: jnp.maximum(a, b),
                (1,),
            ),
            "input_values": [
                np.asarray(
                    [[1.0, -2.0, 3.0, 0.5], [0.0, 5.0, 2.0, -1.0]], dtype=np.float32
                )
            ],
            "post_check_onnx_graph": EG(
                ["ReduceMax"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reduce_min_lambda",
            "callable": lambda x: jax.lax.reduce(
                x,
                np.inf,
                lambda a, b: jnp.minimum(a, b),
                (0,),
            ),
            "input_values": [
                np.asarray(
                    [[1.0, -2.0, 3.0], [0.0, 5.0, 2.0], [-1.0, 4.0, 9.0]],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["ReduceMin"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reduce_with_start_value",
            "callable": lambda x: jax.lax.reduce(x, 2.0, jax.lax.add, (1,)),
            "input_shapes": [("B", 4, 3)],
            "post_check_onnx_graph": EG(
                ["ReduceSum:Bx3 -> Add:Bx3"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reduce_with_own_function",
            "callable": lambda x: jax.lax.reduce(x, -np.inf, jnp.logaddexp, (1,)),
            "input_shapes": [("B", 4, 3)],
            "post_check_onnx_graph": EG(["Loop"], symbols={"B": None}),
        },
    ],
)
class ReducePlugin(PrimitiveLeafPlugin):
    """Lower ``lax.reduce`` to an ONNX reduction or to a loop over the elements."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        dimensions = tuple(eqn.params["dimensions"])
        name = monoid_name(eqn)
        if name is None:
            lower_decomposition(
                ctx, eqn, _fold_axes, reducer=array_reducer(eqn), dimensions=dimensions
            )
            return
        lower_decomposition(
            ctx,
            eqn,
            _reduce_monoid,
            name=name,
            dimensions=dimensions,
            use_start=not starts_with_identity(name, eqn),
        )


def _reduce_monoid(
    x: jax.Array,
    start: jax.Array,
    *,
    name: str,
    dimensions: tuple[int, ...],
    use_start: bool,
) -> jax.Array:
    # JAX has a primitive for this reduction when it starts with the identity.
    result = lax.reduce(x, identity(name, x.dtype), MONOIDS[name], dimensions)
    return MONOIDS[name](result, start) if use_start else result


def _fold_axes(
    *values: jax.Array,
    reducer: Callable[..., Sequence[jax.Array]],
    dimensions: tuple[int, ...],
) -> tuple[jax.Array, ...]:
    operands, starts = values[: len(values) // 2], values[len(values) // 2 :]
    kept = [axis for axis in range(operands[0].ndim) if axis not in dimensions]
    shape = operands[0].shape
    folded = (
        math.prod(shape[axis] for axis in dimensions),
        *(shape[axis] for axis in kept),
    )
    arrays = [
        jnp.reshape(jnp.transpose(x, (*dimensions, *kept)), folded) for x in operands
    ]
    return fold(arrays, starts, reducer)
