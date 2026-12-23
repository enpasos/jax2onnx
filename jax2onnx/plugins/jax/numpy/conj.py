# jax2onnx/plugins/jax/numpy/conj.py

from __future__ import annotations

from typing import Any, Callable, ClassVar, Final

from jax2onnx._compat.jax import (
    JaxprEqn,
    ShapedArray,
    batching,
)
import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax._autodiff_utils import register_jvp_via_jax_jvp
from jax2onnx.plugins.jax.numpy._common import get_orig_impl, make_jnp_primitive
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_CONJ_PRIM: Final = make_jnp_primitive("jax.numpy.conj")


@register_native_primitive(
    jaxpr_primitive=_CONJ_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.conj.html",
    onnx=[
        {
            "component": "Identity",
            "doc": "https://onnx.ai/onnx/operators/onnx__Identity.html",
        }
    ],
    since="0.10.1",
    context="primitives.jnp",
    component="conj",
    testcases=[
        {
            "testcase": "jnp_conj_real",
            "callable": lambda x: jnp.conj(x),
            "input_shapes": [(4,)],
            "post_check_onnx_graph": EG(["Identity:4"], no_unused_inputs=True),
        },
        {
            "testcase": "jnp_conj_complex64",
            "callable": lambda x: jnp.conj(x),
            "input_values": [np.array([1.0 + 2.0j, -0.75 + 0.5j], dtype=np.complex64)],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                [
                    {"path": "Neg", "counts": {"Neg": 1}},
                    {"path": "Concat", "counts": {"Concat": 1}},
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conj_vmap_batching",
            "callable": lambda x: jax.vmap(jnp.conj)(x),
            "input_shapes": [(3, 4)],
        },
        {
            "testcase": "conj_grad_issue_batch_diff_rules",
            "callable": lambda x: jax.grad(lambda y: jnp.sum(jnp.conj(y)))(x),
            "input_shapes": [(2, 3)],
            "run_only_f32_variant": True,
        },
    ],
)
class JnpConjPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _CONJ_PRIM
    _FUNC_NAME: ClassVar[str] = "conj"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        # Complex calls trace lax.conj. A real array is its own conjugate.
        ctx.bind_value_for_var(eqn.outvars[0], ctx.require_value_for_var(eqn.invars[0]))

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        storage_slot = f"__orig_impl__{cls._FUNC_NAME}"

        def _make_value(
            orig: Callable[..., ArrayLike] | None,
        ) -> Callable[..., ArrayLike]:
            if orig is None:
                raise RuntimeError("Original jnp.conj not found")
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(x: ArrayLike) -> ArrayLike:
                return cls._PRIM.bind(x)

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


@JnpConjPlugin._PRIM.def_impl
def _conj_impl(x: ArrayLike) -> ArrayLike:
    orig = get_orig_impl(JnpConjPlugin._PRIM, JnpConjPlugin._FUNC_NAME)
    return orig(x)


register_jvp_via_jax_jvp(JnpConjPlugin._PRIM, _conj_impl)


JnpConjPlugin._PRIM.def_abstract_eval(
    lambda x: ShapedArray(getattr(x, "shape", ()), getattr(x, "dtype", None))
)


def _conj_batch_rule(
    args: tuple[Any, ...], dims: tuple[Any, ...], **params: Any
) -> tuple[Any, Any]:
    (x,), (bdim,) = args, dims
    out = JnpConjPlugin._PRIM.bind(x, **params)
    return out, bdim


batching.primitive_batchers[JnpConjPlugin._PRIM] = _conj_batch_rule
