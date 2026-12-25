# jax2onnx/plugins/jax/nn/logsumexp.py

from __future__ import annotations

from typing import Callable, ClassVar, Final

import jax
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    Primitive,
    ShapedArray,
    batching,
)
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._formulas import logsumexp
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_LOGSUMEXP_PRIM: Final[Primitive] = Primitive("jax.nn.logsumexp")
_LOGSUMEXP_PRIM.multiple_results = False
_JAX_LOGSUMEXP_ORIG: Final = jax.nn.logsumexp


@register_native_primitive(
    jaxpr_primitive=_LOGSUMEXP_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.nn.logsumexp.html",
    onnx=[
        {
            "component": "ReduceMax",
            "doc": "https://onnx.ai/onnx/operators/onnx__ReduceMax.html",
        },
        {"component": "Exp", "doc": "https://onnx.ai/onnx/operators/onnx__Exp.html"},
        {
            "component": "ReduceSum",
            "doc": "https://onnx.ai/onnx/operators/onnx__ReduceSum.html",
        },
        {"component": "Log", "doc": "https://onnx.ai/onnx/operators/onnx__Log.html"},
    ],
    since="0.12.1",
    context="primitives.nn",
    component="logsumexp",
    testcases=[
        {
            "testcase": "jaxnn_logsumexp_axis1",
            "callable": lambda x: jax.nn.logsumexp(x, axis=1),
            "input_shapes": [(2, 3)],
            "post_check_onnx_graph": EG(
                ["ReduceMax:2 -> Max:2 -> Min:2", "Sub:2x3 -> Exp:2x3"],
                must_absent=["ReduceLogSumExp"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jaxnn_logsumexp_axis12_keepdims",
            "callable": lambda x: jax.nn.logsumexp(x, axis=(1, 2), keepdims=True),
            "input_shapes": [(2, 3, 4)],
            "expected_output_shapes": [(2, 1, 1)],
            "post_check_onnx_graph": EG(
                ["Sub:2x3x4 -> Exp:2x3x4 -> ReduceLogSum:2 -> Add:2"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jaxscipy_logsumexp_axis_last",
            "callable": lambda x: jax.scipy.special.logsumexp(x, axis=-1),
            "input_shapes": [("B", 5)],
            "expected_output_shapes": [("B",)],
            "post_check_onnx_graph": EG(
                ["Sub:Bx5 -> Exp:Bx5 -> ReduceLogSum:B -> Add:B"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            # log(0) marks an impossible entry. The kernel of ReduceLogSumExp
            # returns -inf for the first row.
            "testcase": "logsumexp_of_masked_log_probabilities",
            "callable": lambda x: jax.nn.logsumexp(x, axis=1),
            "input_values": [
                np.array(
                    [
                        [-np.inf, -200.0, -201.0],
                        [-1000.0, -np.inf, -np.inf],
                        [-np.inf, -np.inf, -np.inf],
                        [1000.0, 1001.0, -np.inf],
                    ],
                    dtype=np.float32,
                )
            ],
        },
        {
            "testcase": "logsumexp_grad_issue_batch_diff_rules",
            "callable": lambda x: jax.grad(
                lambda y: jnp.sum(jax.nn.logsumexp(y, axis=1) ** 2)
            )(x),
            "input_shapes": [(2, 3)],
            "run_only_f32_variant": True,
        },
    ],
)
class LogSumExpPlugin(PrimitiveLeafPlugin):
    """Lower ``jax.nn.logsumexp`` / ``jax.scipy.special.logsumexp``."""

    _PRIM: ClassVar[Primitive] = _LOGSUMEXP_PRIM
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def _axis_arg(axes: tuple[int, ...] | None) -> int | tuple[int, ...] | None:
        if axes is None:
            return None
        if len(axes) == 1:
            return int(axes[0])
        return tuple(int(ax) for ax in axes)

    @staticmethod
    def abstract_eval(
        x: AbstractValue,
        *,
        axes: tuple[int, ...] | None,
        keepdims: bool,
    ) -> ShapedArray:
        spec = jax.ShapeDtypeStruct(x.shape, x.dtype)
        axis_arg = LogSumExpPlugin._axis_arg(axes)
        out = jax.eval_shape(
            lambda arr: _JAX_LOGSUMEXP_ORIG(
                arr,
                axis=axis_arg,
                b=None,
                keepdims=keepdims,
                return_sign=False,
                where=None,
            ),
            spec,
        )
        return ShapedArray(out.shape, out.dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        dtype = eqn.outvars[0].aval.dtype
        lower_decomposition(
            ctx,
            eqn,
            lambda x, **params: logsumexp(x.astype(dtype), **params),
            **eqn.params,
        )

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if not cls._ABSTRACT_EVAL_BOUND:
            cls._PRIM.def_abstract_eval(cls.abstract_eval)
            cls._ABSTRACT_EVAL_BOUND = True

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        def _make_value(
            orig: Callable[..., ArrayLike] | None,
        ) -> Callable[..., ArrayLike]:
            if orig is None:
                raise RuntimeError("Original logsumexp not found")

            def _patched(
                a: ArrayLike,
                axis: int | tuple[int, ...] | list[int] | None = None,
                b: ArrayLike | None = None,
                keepdims: bool = False,
                return_sign: bool = False,
                where: ArrayLike | None = None,
            ) -> ArrayLike:
                if b is not None or where is not None or bool(return_sign):
                    return orig(
                        a,
                        axis=axis,
                        b=b,
                        keepdims=keepdims,
                        return_sign=return_sign,
                        where=where,
                    )

                axes: tuple[int, ...] | None
                if axis is None:
                    axes = None
                elif isinstance(axis, (tuple, list)):
                    if len(axis) == 0:
                        return orig(
                            a,
                            axis=axis,
                            b=None,
                            keepdims=keepdims,
                            return_sign=False,
                            where=None,
                        )
                    axes = tuple(int(ax) for ax in axis)
                else:
                    axes = (int(axis),)

                rank = getattr(a, "ndim", None)
                if isinstance(rank, int) and axes is not None:
                    normalized: list[int] = []
                    for ax in axes:
                        axis_i = int(ax)
                        if axis_i < 0:
                            axis_i += rank
                        if axis_i < 0 or axis_i >= rank:
                            return orig(
                                a,
                                axis=axis,
                                b=None,
                                keepdims=keepdims,
                                return_sign=False,
                                where=None,
                            )
                        normalized.append(axis_i)
                    if len(set(normalized)) != len(normalized):
                        return orig(
                            a,
                            axis=axis,
                            b=None,
                            keepdims=keepdims,
                            return_sign=False,
                            where=None,
                        )
                    axes = tuple(normalized)

                return cls._PRIM.bind(
                    jnp.asarray(a),
                    axes=axes,
                    keepdims=bool(keepdims),
                )

            return _patched

        return [
            MonkeyPatchSpec(
                target="jax.nn",
                attr="logsumexp",
                make_value=_make_value,
                delete_if_missing=False,
            ),
            MonkeyPatchSpec(
                target="jax.scipy.special",
                attr="logsumexp",
                make_value=_make_value,
                delete_if_missing=False,
            ),
        ]


@LogSumExpPlugin._PRIM.def_impl
def _logsumexp_impl(
    a: ArrayLike,
    *,
    axes: tuple[int, ...] | None,
    keepdims: bool,
) -> ArrayLike:
    axis_arg = LogSumExpPlugin._axis_arg(axes)
    return _JAX_LOGSUMEXP_ORIG(
        a,
        axis=axis_arg,
        b=None,
        keepdims=keepdims,
        return_sign=False,
        where=None,
    )


def _logsumexp_batch_rule(
    batched_args: tuple[jax.Array, ...],
    batch_dims: tuple[int, ...],
    *,
    axes: tuple[int, ...] | None,
    keepdims: bool,
) -> tuple[jax.Array, int]:
    (x,), (batch_axis,) = batched_args, batch_dims
    x = batching.bdim_at_front(x, batch_axis, x.shape[batch_axis])
    # The axes count from the front, see the patched function.
    shifted = range(1, x.ndim) if axes is None else (axis + 1 for axis in axes)
    result = LogSumExpPlugin._PRIM.bind(x, axes=tuple(shifted), keepdims=keepdims)
    return result, 0


batching.primitive_batchers[LogSumExpPlugin._PRIM] = _logsumexp_batch_rule
