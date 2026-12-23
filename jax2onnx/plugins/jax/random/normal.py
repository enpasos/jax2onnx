# jax2onnx/plugins/jax/random/normal.py

from __future__ import annotations

from typing import Any, Callable, ClassVar, Final

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir
from jax.typing import DTypeLike
from numpy.typing import ArrayLike

from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.converter.typing_support import LoweringContextProtocol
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


_RANDOM_NORMAL_PRIM: Final[Primitive] = Primitive("jax.random.normal")
_RANDOM_NORMAL_PRIM.multiple_results = False


@register_native_primitive(
    jaxpr_primitive=_RANDOM_NORMAL_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.random.normal.html",
    onnx=[
        {
            "component": "RandomNormal",
            "doc": "https://onnx.ai/onnx/operators/onnx__RandomNormal.html",
        },
        {
            "component": "RandomNormalLike",
            "doc": "https://onnx.ai/onnx/operators/onnx__RandomNormalLike.html",
        },
    ],
    since="0.12.1",
    context="primitives.random",
    component="random_normal",
    testcases=[
        {
            "testcase": "random_normal_f32_2x3",
            "prng_mode": "onnx",
            "callable": lambda: jax.random.normal(
                jax.random.PRNGKey(0), (2, 3), dtype=jnp.float32
            ),
            "input_shapes": [],
            "expected_output_shapes": [(2, 3)],
            "expected_output_dtypes": [np.dtype(np.float32)],
            "run_only_f32_variant": True,
            "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(
                ["RandomNormal:2x3 -> RandomNormalLike:2x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "random_normal_threefry_f32",
            "callable": lambda key: jax.random.normal(
                jax.random.wrap_key_data(key), (2, 3), dtype=jnp.float32
            ),
            "input_values": [np.array([0, 42], dtype=np.uint32)],
            "prng_mode": "threefry",
            "opset_version": 26,
            "expected_output_shapes": [(2, 3)],
            "expected_output_dtypes": [np.dtype(np.float32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["BitCast:2x3"], must_absent=["RandomNormal", "RandomNormalLike"]
            ),
        },
    ],
)
class RandomNormalPlugin(PrimitiveLeafPlugin):
    """Lower ``jax.random.normal`` to ONNX ``RandomNormalLike``."""

    _PRIM: ClassVar[Primitive] = _RANDOM_NORMAL_PRIM
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        key: AbstractValue,
        *,
        shape: tuple[int, ...] = (),
        dtype: np.dtype = np.dtype(np.float32),
    ) -> ShapedArray:
        del key
        out_shape = tuple(int(dim) for dim in shape)
        return ShapedArray(out_shape, np.dtype(dtype))

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        (key_var,) = eqn.invars
        (out_var,) = eqn.outvars

        shape_param = tuple(int(dim) for dim in eqn.params.get("shape", ()))
        out_dtype: np.dtype[Any] = np.dtype(out_var.aval.dtype)
        dtype_enum = numpy_dtype_to_ir(out_dtype)

        # Materialize key so RNG plumbing remains explicit in the graph build.
        ctx.get_value_for_var(key_var, name_hint=ctx.fresh_name("random_normal_key"))
        out_spec = ctx.get_value_for_var(
            out_var, name_hint=ctx.fresh_name("random_normal_out")
        )

        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name(
            "random_normal_out"
        )
        producer = getattr(out_spec, "producer", None)
        if callable(producer) and producer() is not None:
            desired_name = ctx.fresh_name("random_normal_out")

        template = ctx.builder.RandomNormal(
            _outputs=[ctx.fresh_name("random_normal_template")],
            dtype=int(dtype_enum.value),
            shape=shape_param,
            seed=0.0,
        )
        template.type = ir.TensorType(dtype_enum)
        if getattr(out_spec, "shape", None) is not None:
            template.shape = out_spec.shape
        else:
            template.shape = ir.Shape(shape_param)

        result = ctx.builder.RandomNormalLike(
            template,
            _outputs=[desired_name],
            dtype=int(dtype_enum.value),
            mean=0.0,
            scale=1.0,
            seed=0.0,
        )
        if getattr(out_spec, "type", None) is not None:
            result.type = out_spec.type
        else:
            result.type = template.type
        if getattr(out_spec, "shape", None) is not None:
            result.shape = out_spec.shape
        else:
            result.shape = template.shape
        ctx.bind_value_for_var(out_var, result)

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if not cls._ABSTRACT_EVAL_BOUND:
            cls._PRIM.def_abstract_eval(cls.abstract_eval)
            cls._ABSTRACT_EVAL_BOUND = True

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        storage_slot = "__orig_impl__random_normal"

        def _make_value(
            orig: Callable[..., ArrayLike] | None,
        ) -> Callable[..., ArrayLike]:
            if orig is None:
                raise RuntimeError("Original jax.random.normal not found")
            if threefry_enabled():
                # Let JAX choose the default dtype under the caller's x64 setting.
                return orig
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(
                key: ArrayLike,
                shape: tuple[int, ...] | list[int] = (),
                dtype: DTypeLike = jnp.float32,
            ) -> ArrayLike:
                shape_tuple = tuple(int(dim) for dim in shape)
                return cls._PRIM.bind(
                    key,
                    shape=shape_tuple,
                    dtype=np.dtype(dtype),
                )

            return _patched

        return [
            AssignSpec(
                "jax.random",
                "normal_p",
                cls._PRIM,
                delete_if_missing=True,
            ),
            MonkeyPatchSpec(
                target="jax.random",
                attr="normal",
                make_value=_make_value,
                delete_if_missing=False,
            ),
        ]


@RandomNormalPlugin._PRIM.def_impl
def _random_normal_impl(
    key: ArrayLike,
    *,
    shape: tuple[int, ...] = (),
    dtype: np.dtype = np.dtype(np.float32),
) -> ArrayLike:
    orig = getattr(
        RandomNormalPlugin._PRIM,
        "__orig_impl__random_normal",
        jax.random.normal,
    )
    return orig(key, shape=shape, dtype=dtype)
