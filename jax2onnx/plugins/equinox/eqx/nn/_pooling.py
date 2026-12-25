# jax2onnx/plugins/equinox/eqx/nn/_pooling.py

"""The sliding-window layers of Equinox, exported as one ONNX pool."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.interpreters import batching

from jax2onnx._compat.jax import JaxprEqn, Primitive, ShapedArray
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._paddings import Pads, is_known
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._pooling import lower_pool
from jax2onnx.plugins.plugin_system import PrimitiveLeafPlugin


def _padding(layer: eqx.nn.Pool, sizes: tuple[Any, ...]) -> Pads | None:
    """The padding of ``layer`` for an input, or ``None`` if Equinox rejects it."""
    pads = []
    for size, (low, high), window, stride in zip(
        sizes, layer.padding, layer.kernel_size, layer.stride, strict=True
    ):
        # With ``use_ceil``, the last window reads this many elements beyond the end.
        # Equinox adds a whole stride instead, which no further window reaches.
        missing = (window - size - low - high) % stride if layer.use_ceil else 0
        added = stride if is_known(missing) and missing else 0
        if max(low, high + added) > window:
            return None
        pads.append((low, high + missing))
    return tuple(pads)


class EquinoxPoolPlugin(PrimitiveLeafPlugin):
    """A layer that slides a window over the last axes of a floating-point array.

    The primitive takes any number of axes in front, so ``jax.vmap`` keeps one pool. Every
    other call is traced from Equinox itself.
    """

    _PRIM: ClassVar[Primitive]
    _LAYERS: ClassVar[tuple[str, ...]]
    _AVERAGES: ClassVar[bool] = False
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @classmethod
    def _accepts(cls, layer: eqx.nn.Pool, x: Any) -> bool:
        # ONNX Runtime pools at most three axes and has no float64 kernel for averages.
        return (
            x.ndim == layer.num_spatial_dims + 1
            and layer.num_spatial_dims <= 3
            and jnp.issubdtype(x.dtype, jnp.floating)
            and not (cls._AVERAGES and x.dtype == jnp.float64)
        )

    @classmethod
    def compute(
        cls, x: Any, *, window: tuple[int, ...], strides: tuple[int, ...], padding: Pads
    ) -> Any:
        """What Equinox computes, with any number of axes in front."""
        front = x.ndim - len(window)
        y = lax.reduce_window(
            x,
            np.asarray(0 if cls._AVERAGES else -np.inf, x.dtype),
            lax.add if cls._AVERAGES else lax.max,
            (1,) * front + window,
            (1,) * front + strides,
            ((0, 0),) * front + tuple(padding),
        )
        return y / math.prod(window) if cls._AVERAGES else y

    @classmethod
    def abstract_eval(cls, x: Any, **params: Any) -> ShapedArray:
        out = jax.eval_shape(
            lambda value: cls.compute(value, **params),
            jax.ShapeDtypeStruct(x.shape, x.dtype),
        )
        return ShapedArray(out.shape, out.dtype)

    @classmethod
    def _make_patch(cls, orig: Callable[..., Any]) -> Callable[..., Any]:
        def patched(self: eqx.nn.Pool, x: Any, *, key: Any = None) -> Any:
            padding = _padding(self, x.shape[1:]) if cls._accepts(self, x) else None
            if padding is None:
                return orig(self, x, key=key)
            return cls._PRIM.bind(
                x, window=self.kernel_size, strides=self.stride, padding=padding
            )

        return patched

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return [
            MonkeyPatchSpec(
                target=f"equinox.nn.{layer}",
                attr="__call__",
                make_value=cls._make_patch,
                delete_if_missing=False,
            )
            for layer in cls._LAYERS
        ]

    @classmethod
    def define_rules(cls) -> None:
        """Define the evaluation and the batching of the primitive."""

        def batch(args: Any, axes: Any, **params: Any) -> tuple[Any, int]:
            x = args[0] if axes[0] == 0 else jnp.moveaxis(args[0], axes[0], 0)
            return cls._PRIM.bind(x, **params), 0

        cls._PRIM.def_impl(cls.compute)
        batching.primitive_batchers[cls._PRIM] = batch

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        rank = len(eqn.invars[0].aval.shape)
        name = self._PRIM.name.rsplit(".")[-1]
        lower_pool(
            ctx,
            eqn,
            "AveragePool" if self._AVERAGES else "MaxPool",
            name=name,
            output_name=f"{name.replace('_', '')}_out",
            spatial_axes=range(rank - len(eqn.params["window"]), rank),
            **eqn.params,
        )
