# jax2onnx/plugins/jax/numpy/dot.py

from __future__ import annotations

from typing import Any, Callable, ClassVar, Final

import jax
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    ShapedArray,
    batching,
    canonicalize_precision,
)
import jax.numpy as jnp
import onnx_ir as ir
import numpy as np
from numpy.typing import ArrayLike

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx.plugins.jax._autodiff_utils import register_jvp_via_jax_jvp
from jax2onnx.plugins.jax.numpy._common import (
    get_orig_impl,
    make_jnp_primitive,
    promote_for_matmul,
)
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_DOT_PRIM: Final = make_jnp_primitive("jax.numpy.dot")


def _dot_shape(
    a_shape: tuple[Any, ...],
    b_shape: tuple[Any, ...],
    a_dtype: Any,
    *,
    precision: Any = None,
    preferred_element_type: Any = None,
    out_sharding: Any = None,
) -> tuple[tuple[Any, ...], Any]:
    spec_a = jax.ShapeDtypeStruct(a_shape, a_dtype)
    spec_b = jax.ShapeDtypeStruct(b_shape, a_dtype)
    orig = getattr(_DOT_PRIM, "__orig_impl__dot", jnp.dot)
    result = jax.eval_shape(
        lambda x, y: orig(
            x,
            y,
            precision=precision,
            preferred_element_type=preferred_element_type,
            out_sharding=out_sharding,
        ),
        spec_a,
        spec_b,
    )
    return result.shape, result.dtype


@register_native_primitive(
    jaxpr_primitive=_DOT_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.dot.html",
    onnx=[
        {
            "component": "MatMul",
            "doc": "https://onnx.ai/onnx/operators/onnx__MatMul.html",
        }
    ],
    since="0.12.2",
    context="primitives.jnp",
    component="dot",
    testcases=[
        {
            "testcase": "dot_vmap_vector_equal_batch",
            "callable": lambda a, b: jax.vmap(lambda row: jnp.dot(a, row))(b),
            "input_values": [
                np.array([1.0, 10.0], dtype=np.float32),
                np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            ],
            "expected_output_shapes": [(2,)],
        },
        {
            "testcase": "dot_vmap_vector_unequal_batch",
            "callable": lambda a, b: jax.vmap(lambda row: jnp.dot(a, row))(b),
            "input_shapes": [(2,), (3, 2)],
            "expected_output_shapes": [(3,)],
        },
        {
            "testcase": "dot_vmap_vector_dynamic_batch",
            "callable": lambda a, b: jax.vmap(lambda row: jnp.dot(a, row))(b),
            "input_shapes": [(2,), ("B", 2)],
            "expected_output_shapes": [("B",)],
        },
        {
            "testcase": "jnp_dot_vector_vector",
            "callable": lambda a, b: jnp.dot(a, b),
            "input_shapes": [(4,), (4,)],
            "post_check_onnx_graph": EG(["MatMul"], no_unused_inputs=True),
        },
        {
            "testcase": "jnp_dot_matrix_vector",
            "callable": lambda a, b: jnp.dot(a, b),
            "input_shapes": [(3, 4), (4,)],
            "post_check_onnx_graph": EG(["MatMul:3"], no_unused_inputs=True),
        },
        {
            "testcase": "jnp_dot_matrix_matrix",
            "callable": lambda a, b: jnp.dot(a, b),
            "input_shapes": [(3, 4), (4, 5)],
            "post_check_onnx_graph": EG(["MatMul:3x5"], no_unused_inputs=True),
        },
        {
            "testcase": "jnp_dot_scalar_vector",
            "callable": lambda a, b: jnp.dot(a, b),
            "input_shapes": [(), (4,)],
            "post_check_onnx_graph": EG(
                ["Einsum:4"], must_absent=["MatMul"], no_unused_inputs=True
            ),
        },
        {
            "testcase": "jnp_dot_matrix_scalar",
            "callable": lambda a, b: jnp.dot(a, b),
            "input_shapes": [(3, 4), ()],
            "post_check_onnx_graph": EG(
                ["Einsum:3x4"], must_absent=["MatMul"], no_unused_inputs=True
            ),
        },
    ],
)
class JnpDotPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar = _DOT_PRIM
    _FUNC_NAME: ClassVar[str] = "dot"
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        a: AbstractValue,
        b: AbstractValue,
        *,
        precision: Any = None,
        preferred_element_type: Any = None,
        out_sharding: Any = None,
    ) -> ShapedArray:
        shape, dtype = _dot_shape(
            a.shape,
            b.shape,
            a.dtype,
            precision=precision,
            preferred_element_type=preferred_element_type,
            out_sharding=out_sharding,
        )
        return ShapedArray(shape, dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        a_var, b_var = eqn.invars
        out_var = eqn.outvars[0]

        a_val = ctx.get_value_for_var(a_var, name_hint=ctx.fresh_name("dot_a"))
        b_val = ctx.get_value_for_var(b_var, name_hint=ctx.fresh_name("dot_b"))
        out_spec = ctx.get_value_for_var(out_var, name_hint=ctx.fresh_name("dot_out"))

        builder = getattr(ctx, "builder", None)
        if builder is None:
            raise AttributeError("IR build context missing builder for dot lowering")

        target_dtype = numpy_dtype_to_ir(out_var.aval.dtype)
        if eqn.params.get("preferred_element_type") is not None:
            work_dtype = target_dtype
            if (
                a_val.dtype == b_val.dtype
                and a_val.dtype is not None
                and a_val.dtype.is_floating_point()
                and target_dtype.is_floating_point()
                and a_val.dtype.bitwidth > target_dtype.bitwidth
            ):
                work_dtype = a_val.dtype
            a_val = cast_value_to_dtype(
                ctx, a_val, work_dtype, name_hint="matmul_a_cast"
            )
            b_val = cast_value_to_dtype(
                ctx, b_val, work_dtype, name_hint="matmul_b_cast"
            )

        out_name = getattr(out_spec, "name", None) or ctx.fresh_name("MatMul")
        result = builder.MatMul(
            a_val,
            b_val,
            _outputs=[out_name],
        )

        # MatMul preserves the computation operands' dtype.
        a_dtype = a_val.dtype
        if a_dtype is not None:
            result.type = ir.TensorType(a_dtype)
        elif out_spec.type is not None:
            result.type = out_spec.type

        out_shape = tuple(getattr(getattr(out_var, "aval", None), "shape", ()))
        _stamp_type_and_shape(result, out_shape)
        _ensure_value_metadata(ctx, result)
        result = cast_value_to_dtype(
            ctx, result, target_dtype, name_hint="dot_result_cast"
        )
        ctx.bind_value_for_var(out_var, result)

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        storage_slot = f"__orig_impl__{cls._FUNC_NAME}"

        def _make_value(
            orig: Callable[..., ArrayLike] | None,
        ) -> Callable[..., ArrayLike]:
            if orig is None:
                raise RuntimeError("Original jnp.dot not found")
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(
                a: ArrayLike,
                b: ArrayLike,
                *,
                precision: Any = None,
                preferred_element_type: Any = None,
                out_sharding: Any = None,
            ) -> ArrayLike:
                precision = canonicalize_precision(precision)
                if (
                    isinstance(
                        precision, (jax.lax.DotAlgorithm, jax.lax.DotAlgorithmPreset)
                    )
                    and precision != jax.lax.DotAlgorithmPreset.DEFAULT
                ):
                    return orig(
                        a,
                        b,
                        precision=precision,
                        preferred_element_type=preferred_element_type,
                        out_sharding=out_sharding,
                    )
                a_arr = jnp.asarray(a)
                b_arr = jnp.asarray(b)

                # MatMul takes vectors and matrices. A scalar operand makes
                # the product an ordinary multiplication, which JAX emits.
                if not (1 <= a_arr.ndim <= 2 and 1 <= b_arr.ndim <= 2):
                    return orig(
                        a_arr,
                        b_arr,
                        precision=precision,
                        preferred_element_type=preferred_element_type,
                        out_sharding=out_sharding,
                    )

                a_arr, b_arr = promote_for_matmul(a_arr, b_arr)
                params: dict[str, Any] = {}
                if precision is not None:
                    params["precision"] = precision
                if preferred_element_type is not None:
                    params["preferred_element_type"] = preferred_element_type
                if out_sharding is not None:
                    try:
                        hash(out_sharding)
                    except TypeError:
                        out_sharding = None
                    if out_sharding is not None:
                        params["out_sharding"] = out_sharding

                return cls._PRIM.bind(a_arr, b_arr, **params)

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


@JnpDotPlugin._PRIM.def_impl
def _dot_impl(
    a: ArrayLike,
    b: ArrayLike,
    *,
    precision: Any = None,
    preferred_element_type: Any = None,
    out_sharding: Any = None,
) -> ArrayLike:
    orig = get_orig_impl(JnpDotPlugin._PRIM, JnpDotPlugin._FUNC_NAME)
    return orig(
        a,
        b,
        precision=precision,
        preferred_element_type=preferred_element_type,
        out_sharding=out_sharding,
    )


register_jvp_via_jax_jvp(JnpDotPlugin._PRIM, _dot_impl)

JnpDotPlugin._PRIM.def_abstract_eval(JnpDotPlugin.abstract_eval)


def _dot_batch_rule(
    args: tuple[Any, ...],
    dims: tuple[Any, ...],
    **params: Any,
) -> Any:
    # Batch the original contraction, not the custom primitive: a mapped axis
    # must remain separate from the per-sample contracting dimensions.
    result = jax.vmap(lambda *xs: _dot_impl(*xs, **params), in_axes=dims)(*args)
    return result, 0


batching.primitive_batchers[JnpDotPlugin._PRIM] = _dot_batch_rule
