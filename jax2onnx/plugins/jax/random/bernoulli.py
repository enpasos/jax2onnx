# jax2onnx/plugins/jax/random/bernoulli.py

from __future__ import annotations

from typing import Callable, ClassVar, Final

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir
from numpy.typing import ArrayLike

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    Primitive,
    ShapedArray,
)
from jax2onnx.plugins.jax.random._prng_mode import threefry_enabled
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
            "component": "RandomUniformLike",
            "doc": "https://onnx.ai/onnx/operators/onnx__RandomUniformLike.html",
        }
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
            "prng_mode": "onnx",
            "post_check_onnx_graph": EG(
                ["RandomUniformLike:2x3 -> Less:2x3"],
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
            "prng_mode": "onnx",
            "post_check_onnx_graph": EG(
                ["RandomUniformLike:2x3 -> Less:2x3"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class RandomBernoulliPlugin(PrimitiveLeafPlugin):
    """Lower ``jax.random.bernoulli`` to ONNX ``Bernoulli``."""

    _PRIM: ClassVar[Primitive] = _BERNOULLI_PRIM
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        key: AbstractValue,
        p: AbstractValue,
        *,
        shape: tuple[int, ...] | None = None,
    ) -> ShapedArray:
        del key
        if shape is None:
            out_shape = tuple(getattr(p, "shape", ()))
        else:
            out_shape = tuple(int(d) for d in shape)
        return ShapedArray(out_shape, np.dtype(np.bool_))

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        key_var, p_var = eqn.invars
        (out_var,) = eqn.outvars
        shape_param = eqn.params.get("shape", None)

        # Materialize key so upstream RNG-related nodes are kept alive.
        ctx.get_value_for_var(key_var, name_hint=ctx.fresh_name("bernoulli_key"))

        p_val = ctx.get_value_for_var(p_var, name_hint=ctx.fresh_name("bernoulli_p"))
        out_spec = ctx.get_value_for_var(
            out_var, name_hint=ctx.fresh_name("bernoulli_out")
        )

        p_dtype = getattr(getattr(p_val, "type", None), "dtype", None)
        p_input = p_val
        if p_dtype not in {
            ir.DataType.FLOAT16,
            ir.DataType.BFLOAT16,
            ir.DataType.FLOAT,
            ir.DataType.DOUBLE,
        }:
            p_input = ctx.builder.Cast(
                p_val,
                _outputs=[ctx.fresh_name("bernoulli_prob_f32")],
                to=int(numpy_dtype_to_ir(np.dtype(np.float32)).value),
            )
            if getattr(p_val, "shape", None) is not None:
                p_input.shape = p_val.shape
            p_input.type = ir.TensorType(ir.DataType.FLOAT)

        if shape_param is not None:
            target_shape = tuple(int(dim) for dim in shape_param)
            shape_const = ctx.bind_const_for_var(
                object(), np.asarray(target_shape, dtype=np.int64)
            )
            expanded = ctx.builder.Expand(
                p_input,
                shape_const,
                _outputs=[ctx.fresh_name("bernoulli_prob_expand")],
            )
            expanded.type = p_input.type
            expanded.shape = ir.Shape(target_shape)
            p_input = expanded

        # The text of the ONNX Bernoulli operator gives 1 with probability p, but
        # its function definition, which ONNX Runtime executes, gives 1 with
        # probability 1 - p. The comparison JAX uses has one meaning everywhere.
        uniform = ctx.builder.RandomUniformLike(
            p_input,
            low=0.0,
            high=1.0,
            _outputs=[ctx.fresh_name("bernoulli_uniform")],
        )
        uniform.type = p_input.type
        if getattr(p_input, "shape", None) is not None:
            uniform.shape = p_input.shape

        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name(
            "bernoulli_out"
        )
        producer = getattr(out_spec, "producer", None)
        if callable(producer) and producer() is not None:
            desired_name = ctx.fresh_name("bernoulli_out")

        result = ctx.builder.Less(uniform, p_input, _outputs=[desired_name])

        if getattr(out_spec, "type", None) is not None:
            result.type = out_spec.type
        else:
            result.type = ir.TensorType(ir.DataType.BOOL)

        if getattr(out_spec, "shape", None) is not None:
            result.shape = out_spec.shape
        elif getattr(p_input, "shape", None) is not None:
            result.shape = p_input.shape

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
                shape: tuple[int, ...] | list[int] | None = None,
            ) -> ArrayLike:
                if threefry_enabled():
                    # Trace JAX's own sampler so the key is honoured.
                    return orig(key, p, shape)
                if shape is None:
                    shape_param: tuple[int, ...] | None = None
                else:
                    shape_param = tuple(int(dim) for dim in shape)
                return cls._PRIM.bind(key, jnp.asarray(p), shape=shape_param)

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
