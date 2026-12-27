# jax2onnx/plugins/jax/random/bernoulli.py

from __future__ import annotations

from typing import Any, Callable, ClassVar, Final

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir
from numpy.typing import ArrayLike

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    Primitive,
    ShapedArray,
)
from jax2onnx.plugins.jax.lax._index_utils import _builder_op
from jax2onnx.plugins.jax.random._onnx_random import uniform_numbers
from jax2onnx.plugins.jax.random._prng_mode import (
    announce_random_numbers,
    threefry_enabled,
)
from jax2onnx.plugins.jax.random._threefry import normalized_shape
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_BERNOULLI_PRIM: Final[Primitive] = Primitive("jax.random.bernoulli")
_BERNOULLI_PRIM.multiple_results = False


@register_native_primitive(
    jaxpr_primitive=_BERNOULLI_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.random.bernoulli.html",
    onnx=[
        {
            "component": "RandomUniform",
            "doc": "https://onnx.ai/onnx/operators/onnx__RandomUniform.html",
        },
        {
            "component": "RandomUniformLike",
            "doc": "https://onnx.ai/onnx/operators/onnx__RandomUniformLike.html",
        },
    ],
    since="0.12.1",
    context="primitives.random",
    component="bernoulli",
    testcases=[
        {
            "testcase": "bernoulli_scalar_prob_shape",
            "callable": lambda p: jax.random.bernoulli(
                jax.random.PRNGKey(0), p, shape=(2, 3)
            ),
            "input_values": [np.asarray(0.0, dtype=np.float32)],
            "expected_output_shapes": [(2, 3)],
            "opset_version": 21,
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["RandomUniform:3x3 -> Slice:2x3 -> Less:2x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "bernoulli_tensor_prob",
            "callable": lambda p: jax.random.bernoulli(jax.random.PRNGKey(0), p),
            "input_values": [
                np.asarray(
                    [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]],
                    dtype=np.float32,
                )
            ],
            "expected_output_shapes": [(2, 3)],
            "opset_version": 21,
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["RandomUniform:3x3 -> Slice:2x3 -> Less:2x3"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class RandomBernoulliPlugin(PrimitiveLeafPlugin):
    """Lower ``jax.random.bernoulli`` to a comparison with random numbers."""

    _PRIM: ClassVar[Primitive] = _BERNOULLI_PRIM
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        key: AbstractValue,
        p: AbstractValue,
        *,
        shape: tuple[Any, ...] | None = None,
    ) -> ShapedArray:
        del key
        return ShapedArray(p.shape if shape is None else shape, np.dtype(np.bool_))

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        announce_random_numbers()
        (_, p_var), (out_var,) = eqn.invars, eqn.outvars
        dtype = (
            ir.DataType.DOUBLE if p_var.aval.dtype == np.float64 else ir.DataType.FLOAT
        )
        probability = cast_value_to_dtype(
            ctx, ctx.get_value_for_var(p_var), dtype, name_hint="bernoulli_p"
        )
        shape = normalized_shape(out_var.aval.shape)
        # The text of the ONNX Bernoulli operator gives 1 with probability p, but
        # its function definition, which ONNX Runtime executes, gives 1 with
        # probability 1 - p. The comparison JAX uses has one meaning everywhere.
        numbers = uniform_numbers(ctx, shape, dtype)
        result = _builder_op(
            ctx,
            "Less",
            [numbers, probability],
            name_hint="bernoulli_out",
            dtype=ir.DataType.BOOL,
            shape=shape,
        )
        ctx.bind_value_for_var(out_var, result)

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if not cls._ABSTRACT_EVAL_BOUND:
            cls._PRIM.def_abstract_eval(cls.abstract_eval)
            cls._ABSTRACT_EVAL_BOUND = True

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        storage_slot = "__orig_impl__bernoulli"

        def _make_value(
            orig: Callable[..., ArrayLike] | None,
        ) -> Callable[..., ArrayLike]:
            if orig is None:
                raise RuntimeError("Original jax.random.bernoulli not found")
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(
                key: ArrayLike,
                p: ArrayLike = 0.5,
                shape: tuple[Any, ...] | list[Any] | None = None,
            ) -> ArrayLike:
                if threefry_enabled():
                    # Trace JAX's own sampler so the key is honoured.
                    return orig(key, p, shape)
                sizes = None if shape is None else normalized_shape(shape)
                return cls._PRIM.bind(key, jnp.asarray(p), shape=sizes)

            return _patched

        return [
            AssignSpec(
                "jax.random",
                "bernoulli_p",
                cls._PRIM,
                delete_if_missing=True,
            ),
            MonkeyPatchSpec(
                target="jax.random",
                attr="bernoulli",
                make_value=_make_value,
                delete_if_missing=False,
            ),
        ]


@RandomBernoulliPlugin._PRIM.def_impl
def _bernoulli_impl(
    key: ArrayLike,
    p: ArrayLike = 0.5,
    *,
    shape: tuple[int, ...] | None = None,
) -> ArrayLike:
    orig = getattr(
        RandomBernoulliPlugin._PRIM,
        "__orig_impl__bernoulli",
        jax.random.bernoulli,
    )
    return orig(key, p=p, shape=shape)
