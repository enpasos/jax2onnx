# jax2onnx/plugins/jax/numpy/cumsum.py

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, Final

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike
from numpy.typing import ArrayLike

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    ShapedArray,
    batching,
)
from jax2onnx.plugins.jax._autodiff_utils import register_jvp_via_jax_jvp
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.numpy._common import make_jnp_primitive
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_CUMSUM_PRIM: Final = make_jnp_primitive("jax.numpy.cumsum")


@register_native_primitive(
    jaxpr_primitive=_CUMSUM_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.cumsum.html",
    onnx=[
        {
            "component": "CumSum",
            "doc": "https://onnx.ai/onnx/operators/onnx__CumSum.html",
        }
    ],
    since="0.8.0",
    context="primitives.jnp",
    component="cumsum",
    testcases=[
        {
            "testcase": "jnp_cumsum_axis1",
            "callable": lambda x: jnp.cumsum(x, axis=1),
            "input_shapes": [(2, 3, 4)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {1: {"const": 1.0}},
                        "path": "CumSum:2x3x4",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_cumsum_dtype",
            "callable": lambda x: jnp.cumsum(x, axis=-1, dtype=jnp.float64),
            "input_shapes": [(1, 5)],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {1: {"const": 1.0}},
                        "path": "CumSum:1x5",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "cumsum_axis2_i32",
            "callable": lambda x: jnp.cumsum(x, axis=2),
            "input_shapes": [(2, 3, 4)],
            "input_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {1: {"const": 2.0}},
                        "path": "CumSum:2x3x4",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "cumsum_vmap_batching",
            "callable": lambda x: jax.vmap(lambda y: jnp.cumsum(y, axis=0))(x),
            "input_shapes": [(3, 5)],
        },
    ],
)
class JnpCumSumPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _CUMSUM_PRIM
    _FUNC_NAME: ClassVar[str] = "cumsum"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        x: AbstractValue, *, axis: int, dtype: np.dtype[Any]
    ) -> ShapedArray:
        return ShapedArray(x.shape, dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        def cumsum(x: jax.Array, *, axis: int, dtype: np.dtype[Any]) -> jax.Array:
            return jax.lax.cumsum(jax.lax.convert_element_type(x, dtype), axis=axis)

        lower_decomposition(ctx, eqn, cumsum, **eqn.params)

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        def make_value(
            original: Callable[..., jax.Array],
        ) -> Callable[..., jax.Array]:
            def cumsum(
                a: ArrayLike,
                axis: int | None = None,
                dtype: DTypeLike | None = None,
                out: None = None,
            ) -> jax.Array:
                operand = jnp.asarray(a)
                if axis is None or out is not None:
                    raise NotImplementedError("jnp.cumsum reshapes its operand")
                if dtype is None and operand.dtype == jnp.bool_:
                    raise NotImplementedError("jnp.cumsum counts booleans")
                result: jax.Array = cls._PRIM.bind(
                    operand,
                    axis=int(axis) % operand.ndim,
                    dtype=operand.dtype if dtype is None else jnp.dtype(dtype),
                )
                return result

            return cumsum

        return [
            AssignSpec(
                "jax.numpy", f"{cls._FUNC_NAME}_p", cls._PRIM, delete_if_missing=True
            ),
            MonkeyPatchSpec("jax.numpy", cls._FUNC_NAME, make_value),
        ]


@JnpCumSumPlugin._PRIM.def_impl
def _cumsum_impl(x: jax.Array, *, axis: int, dtype: np.dtype[Any]) -> jax.Array:
    return jax.lax.cumsum(x.astype(dtype), axis=axis)


register_jvp_via_jax_jvp(JnpCumSumPlugin._PRIM, _cumsum_impl)


def _cumsum_batch_rule(
    operands: tuple[jax.Array],
    batch_axes: tuple[int],
    *,
    axis: int,
    dtype: np.dtype[Any],
) -> tuple[jax.Array, int]:
    batched = jnp.moveaxis(operands[0], batch_axes[0], 0)
    return JnpCumSumPlugin._PRIM.bind(batched, axis=axis + 1, dtype=dtype), 0


batching.primitive_batchers[JnpCumSumPlugin._PRIM] = _cumsum_batch_rule
