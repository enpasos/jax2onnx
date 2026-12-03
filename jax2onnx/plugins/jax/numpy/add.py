# jax2onnx/plugins/jax/numpy/add.py

from __future__ import annotations

from typing import Any, ClassVar, Final

from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    ShapedArray,
    batching,
)

import jax
import jax.numpy as jnp
from jax2onnx.plugins.jax.lax.add import lower_add

from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax._autodiff_utils import (
    register_allowlisted_original_rule_forwarding,
)
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins.jax.numpy._common import (
    abstract_eval_via_jax,
    get_orig_impl,
    jnp_binding_specs,
    make_jnp_primitive,
)
from jax2onnx.plugins.jax._batching_utils import broadcast_batcher_compat
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_ADD_PRIM: Final = make_jnp_primitive("jax.numpy.add")


@register_native_primitive(
    jaxpr_primitive=_ADD_PRIM.name,
    jax_doc="https://jax.readthedocs.io/en/latest/_autosummary/jax.numpy.add.html",
    onnx=[{"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"}],
    since="0.8.0",
    context="primitives.jnp",
    component="add",
    testcases=[
        {
            "testcase": "add",
            "callable": lambda x, y: jnp.add(x, y),
            "input_shapes": [(3,), (3,)],
            "post_check_onnx_graph": EG(
                ["Add:3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_add_vector",
            "callable": lambda x, y: jnp.add(x, y),
            "input_shapes": [(3,), (3,)],
            "post_check_onnx_graph": EG(
                ["Add:3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_add_broadcast",
            "callable": lambda x: jnp.add(x, 1.0),
            "input_shapes": [(2, 3)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {1: {"const": 1.0}},
                        "path": "Add:2x3",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "add_vmap_batching",
            "callable": lambda x: jax.vmap(lambda y: jnp.add(y, 1.0))(x),
            "input_shapes": [(3, 4)],
        },
        {
            "testcase": "add_vmap_lower_rank_operand",
            "callable": lambda a, b: jax.vmap(lambda x, y: jnp.add(x, y))(a, b),
            "input_shapes": [(3, 3), (3, 3, 3)],
            "post_check_onnx_graph": EG(
                ["Reshape:3x1x3 -> Expand:3x1x3 -> Add:3x3x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "add_lower_rank_operand_after_expand_dims",
            "callable": lambda a, b: jnp.add(a[:, None, :], b),
            "input_shapes": [(3, 4), (2, 4)],
            "post_check_onnx_graph": EG(
                ["Reshape:3x1x4 -> Expand:3x1x4 -> Add:3x2x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "add_grad_issue_batch_diff_rules",
            "callable": lambda x: jax.grad(lambda y: jnp.sum(jnp.add(y, 1.0)))(x),
            "input_shapes": [(2, 3)],
            "run_only_f32_variant": True,
        },
    ],
)
class JnpAddPlugin(PrimitiveLeafPlugin):
    """IR-only lowering for ``jax.numpy.add``."""

    _PRIM: ClassVar = _ADD_PRIM
    _FUNC_NAME: ClassVar[str] = "add"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(x: AbstractValue, y: AbstractValue) -> ShapedArray:
        original = get_orig_impl(JnpAddPlugin._PRIM, JnpAddPlugin._FUNC_NAME)
        return abstract_eval_via_jax(original, x, y)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_add(ctx, eqn)

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        specs: list[AssignSpec | MonkeyPatchSpec] = jnp_binding_specs(
            cls._PRIM, cls._FUNC_NAME
        )
        return specs


@JnpAddPlugin._PRIM.def_impl
def _add_impl(*args: object, **kwargs: object) -> object:
    orig = get_orig_impl(JnpAddPlugin._PRIM, JnpAddPlugin._FUNC_NAME)
    return orig(*args, **kwargs)


register_allowlisted_original_rule_forwarding(
    orig_prim=jax.lax.add_p,
    new_prim=JnpAddPlugin._PRIM,
    forward_batching=False,
)


def _add_batch_rule(args: tuple[Any, ...], dims: tuple[Any, ...], **params: Any) -> Any:
    return broadcast_batcher_compat(JnpAddPlugin._PRIM, args, dims, **params)


batching.primitive_batchers[JnpAddPlugin._PRIM] = _add_batch_rule
