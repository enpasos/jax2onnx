# jax2onnx/plugins/flax/_pooling.py

"""The pooling functions of Flax, exported as one ONNX pool."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import inspect
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from jax2onnx._compat.jax import JaxprEqn, Primitive, ShapedArray
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._paddings import Pads, padding_attributes, pool_supports
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._pooling import lower_pool
from jax2onnx.plugins.plugin_system import PrimitiveLeafPlugin


class FlaxPoolPlugin(PrimitiveLeafPlugin):
    """A pooling function of Flax that one ONNX operator computes.

    The operators take one batch axis, one channel axis and floating-point data. Every
    other call is traced from Flax's own implementation with ``lax.reduce_window``.
    """

    _PRIM: ClassVar[Primitive]
    _FUNCTION: ClassVar[str]
    _MODULES: ClassVar[tuple[str, ...]]
    _ORIG_CALL: ClassVar[Callable[..., Any] | None] = None
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    # ---------------- the call of Flax ----------------
    @classmethod
    def _original_options(cls, **options: Any) -> dict[str, Any]:
        """The arguments of Flax for the parameters that a subclass added."""
        return options

    @classmethod
    def _parameters(cls, inputs: Any, **arguments: Any) -> dict[str, Any] | None:
        """The hashable arguments of the primitive, or ``None`` to use Flax itself."""
        window = tuple(int(size) for size in arguments["window_shape"])
        steps = tuple(int(step) for step in arguments["strides"] or (1,) * len(window))
        padding: str | Pads = arguments["padding"]
        if (
            inputs.ndim != len(window) + 2
            # ONNX Runtime pools at most three axes.
            or not 1 <= len(window) <= 3
            or len(steps) != len(window)
            or not jnp.issubdtype(inputs.dtype, jnp.floating)
        ):
            return None
        if isinstance(padding, str):
            padding = lax.padtype_to_pads(inputs.shape[1:-1], window, steps, padding)
        if len(padding) != len(window) or any(len(pair) != 2 for pair in padding):
            return None
        pads = tuple(tuple(pair) for pair in padding)
        return dict(window_shape=window, strides=steps, padding=pads)

    @classmethod
    def call_original(
        cls,
        x: Any,
        *,
        window_shape: Sequence[int],
        strides: Sequence[int],
        padding: Any,
        **options: Any,
    ) -> Any:
        if cls._ORIG_CALL is None:
            raise RuntimeError("The original Flax pooling function was not captured")
        return cls._ORIG_CALL(
            x,
            window_shape=window_shape,
            strides=strides,
            padding=padding,
            **cls._original_options(**options),
        )

    @classmethod
    def abstract_eval(cls, x: Any, **params: Any) -> ShapedArray:
        """Ask Flax for the output type; this also covers symbolic dimensions."""
        out = jax.eval_shape(
            lambda value: cls.call_original(value, **params),
            jax.ShapeDtypeStruct(x.shape, x.dtype),
        )
        return ShapedArray(out.shape, out.dtype)

    @classmethod
    def _make_patch(cls, orig: Callable[..., Any]) -> Callable[..., Any]:
        cls._ORIG_CALL = orig
        signature = inspect.signature(orig)

        def patched(*args: Any, **kwargs: Any) -> Any:
            call = signature.bind(*args, **kwargs)
            call.apply_defaults()
            params = cls._parameters(**call.arguments)
            if params is None:
                return orig(*args, **kwargs)
            return cls._PRIM.bind(call.arguments["inputs"], **params)

        return patched

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return [
            MonkeyPatchSpec(
                target=module,
                attr=cls._FUNCTION,
                make_value=cls._make_patch,
                delete_if_missing=False,
            )
            for module in cls._MODULES
        ]

    # ---------------- lowering ----------------
    def _lower_pool(
        self,
        ctx: LoweringContextProtocol,
        eqn: JaxprEqn,
        operator: str,
        **options: Any,
    ) -> None:
        """Call ``lower_pool`` for the axes between the batch and the channels."""
        lower_pool(
            ctx,
            eqn,
            operator,
            name=self._FUNCTION,
            spatial_axes=range(1, len(eqn.invars[0].aval.shape) - 1),
            window=eqn.params["window_shape"],
            strides=eqn.params["strides"],
            padding=eqn.params["padding"],
            **options,
        )


class FlaxMaxPoolPlugin(FlaxPoolPlugin):
    """``max_pool``, which Linen and NNX share."""

    _FUNCTION: ClassVar[str] = "max_pool"

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        # ONNX Runtime has no float64 kernel for GlobalMaxPool.
        is_float64 = eqn.invars[0].aval.dtype == np.float64
        self._lower_pool(
            ctx,
            eqn,
            "MaxPool",
            global_operator=None if is_float64 else "GlobalMaxPool",
        )


class FlaxAveragePoolPlugin(FlaxPoolPlugin):
    """``avg_pool``, which Linen and NNX share."""

    _FUNCTION: ClassVar[str] = "avg_pool"

    @classmethod
    def _parameters(cls, inputs: Any, **arguments: Any) -> dict[str, Any] | None:
        params = super()._parameters(inputs, **arguments)
        if params is None or inputs.dtype == jnp.float64:
            return None
        count_include_pad = bool(arguments["count_include_pad"])
        if not count_include_pad:
            pads = padding_attributes(
                params["padding"],
                sizes=inputs.shape[1:-1],
                window=params["window_shape"],
                strides=params["strides"],
                dilations=(1,) * len(params["strides"]),
                supports=pool_supports,
            )
            # The operator must know which elements are padding. Flax divides by an array
            # in the default type of JAX. With x64 enabled, the result of a float32 pool
            # is then float64, for which ONNX Runtime has no kernel.
            if not isinstance(pads, dict) or jnp.result_type(float) == jnp.float64:
                return None
        return {**params, "count_include_pad": count_include_pad}

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        self._lower_pool(
            ctx,
            eqn,
            "AveragePool",
            global_operator="GlobalAveragePool",
            count_include_pad=eqn.params["count_include_pad"],
        )
