# jax2onnx/plugins/jax/numpy/windows.py

"""Window functions such as ``jnp.hanning``.

The length is known at export, so the model stores the numbers that JAX computes.
The ONNX operators for windows return NaN for the length 1 and reject 0, and ONNX
Runtime calculates them with float32 coefficients.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, ClassVar, Final

import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn, Primitive, ShapedArray
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.numpy._common import get_orig_impl, make_jnp_primitive
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_HANNING_PRIM: Final = make_jnp_primitive("jax.numpy.hanning")
_HAMMING_PRIM: Final = make_jnp_primitive("jax.numpy.hamming")
_BLACKMAN_PRIM: Final = make_jnp_primitive("jax.numpy.blackman")
_BARTLETT_PRIM: Final = make_jnp_primitive("jax.numpy.bartlett")

_CONSTANT: Final[list[dict[str, str]]] = [
    {
        "component": "Constant",
        "doc": "https://onnx.ai/onnx/operators/onnx__Constant.html",
    }
]


def _call(name: str, size: int) -> Callable[[], jax.Array]:
    """Return a call that looks up the function when the export traces it."""
    return lambda: getattr(jnp, name)(size)


def _testcases(name: str) -> list[dict[str, Any]]:
    """Windows of an ordinary length, of one entry and without entries."""
    return [
        {
            "testcase": f"jnp_{name}_{label}",
            "callable": _call(name, size),
            "input_values": [],
            "expected_output_shapes": [(size,)],
            "post_check_onnx_graph": EG([], no_unused_inputs=True),
        }
        for label, size in (("basic", 5), ("one_entry", 1), ("empty", 0))
    ]


class _WindowPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar[Primitive]
    _FUNC_NAME: ClassVar[str]

    @staticmethod
    def abstract_eval(*, n: int, dtype: np.dtype[Any]) -> ShapedArray:
        return ShapedArray((n,), dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        with jax.ensure_compile_time_eval():
            window = get_orig_impl(self._PRIM, self._FUNC_NAME)(eqn.params["n"])
        ctx.bind_const_for_var(
            eqn.outvars[0], np.asarray(window, dtype=eqn.params["dtype"])
        )

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        def _make_value(
            orig: Callable[..., jax.Array] | None,
        ) -> Callable[..., jax.Array]:
            if orig is None:
                raise RuntimeError(f"Original jnp.{cls._FUNC_NAME} not found")
            setattr(cls._PRIM, f"__orig_impl__{cls._FUNC_NAME}", orig)

            def _patched(M: int) -> jax.Array:
                size = int(M)
                if size < 0:
                    return orig(M)
                dtype = np.dtype(jax.eval_shape(lambda: orig(1)).dtype)
                return cls._PRIM.bind(n=size, dtype=dtype)

            return _patched

        return [
            AssignSpec(
                "jax.numpy", f"{cls._FUNC_NAME}_p", cls._PRIM, delete_if_missing=True
            ),
            MonkeyPatchSpec(
                target="jax.numpy",
                attr=cls._FUNC_NAME,
                make_value=_make_value,
                delete_if_missing=False,
            ),
        ]


@register_native_primitive(
    jaxpr_primitive=_HANNING_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.hanning.html",
    onnx=_CONSTANT,
    since="0.12.1",
    context="primitives.jnp",
    component="hanning",
    testcases=_testcases("hanning"),
)
class JnpHanningPlugin(_WindowPlugin):
    _PRIM: ClassVar = _HANNING_PRIM
    _FUNC_NAME: ClassVar[str] = "hanning"


@register_native_primitive(
    jaxpr_primitive=_HAMMING_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.hamming.html",
    onnx=_CONSTANT,
    since="0.12.1",
    context="primitives.jnp",
    component="hamming",
    testcases=_testcases("hamming"),
)
class JnpHammingPlugin(_WindowPlugin):
    _PRIM: ClassVar = _HAMMING_PRIM
    _FUNC_NAME: ClassVar[str] = "hamming"


@register_native_primitive(
    jaxpr_primitive=_BLACKMAN_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.blackman.html",
    onnx=_CONSTANT,
    since="0.12.1",
    context="primitives.jnp",
    component="blackman",
    testcases=_testcases("blackman"),
)
class JnpBlackmanPlugin(_WindowPlugin):
    _PRIM: ClassVar = _BLACKMAN_PRIM
    _FUNC_NAME: ClassVar[str] = "blackman"


@register_native_primitive(
    jaxpr_primitive=_BARTLETT_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.bartlett.html",
    onnx=_CONSTANT,
    since="0.12.1",
    context="primitives.jnp",
    component="bartlett",
    testcases=_testcases("bartlett"),
)
class JnpBartlettPlugin(_WindowPlugin):
    _PRIM: ClassVar = _BARTLETT_PRIM
    _FUNC_NAME: ClassVar[str] = "bartlett"


def _window(prim: Primitive, name: str, *, n: int, dtype: np.dtype[Any]) -> jax.Array:
    return jnp.asarray(get_orig_impl(prim, name)(n), dtype=dtype)


for _plugin in (
    JnpHanningPlugin,
    JnpHammingPlugin,
    JnpBlackmanPlugin,
    JnpBartlettPlugin,
):
    _plugin._PRIM.def_impl(partial(_window, _plugin._PRIM, _plugin._FUNC_NAME))
    _plugin._PRIM.def_abstract_eval(_plugin.abstract_eval)
