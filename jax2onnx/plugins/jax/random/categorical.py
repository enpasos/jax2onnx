# jax2onnx/plugins/jax/random/categorical.py

from __future__ import annotations

from typing import Any, Callable, ClassVar, Final

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir
from numpy.typing import ArrayLike

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    Primitive,
    ShapedArray,
)
from jax2onnx.plugins.jax.random._onnx_random import uniform_numbers
from jax2onnx.plugins.jax.random._prng_mode import threefry_enabled
from jax2onnx.plugins.jax.random._threefry import Shape, normalized_shape
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)
from jax2onnx.plugins.jax.lax._index_utils import (
    _builder_op,
    _const_i64,
    _lower_i64_vector,
)


_CATEGORICAL_PRIM: Final[Primitive] = Primitive("jax.random.categorical")
_CATEGORICAL_PRIM.multiple_results = False


def _draw_multinomial(
    ctx: LoweringContextProtocol, logits: ir.Value, shape: Shape
) -> ir.Value:
    """Draw one class for each row of logits with ``Multinomial``."""
    batch, count = shape[:-1], shape[-1]
    if len(batch) != 1:
        rows = _const_i64(ctx, [-1, count], "categorical_rows")
        logits = _builder_op(
            ctx,
            "Reshape",
            [logits, rows],
            name_hint="categorical_logits_2d",
            dtype=ir.DataType.FLOAT,
            shape=(None, count),
        )
    # The operator expects logits, not probabilities.
    drawn = _builder_op(
        ctx,
        "Multinomial",
        [logits],
        name_hint="categorical_sampled",
        dtype=ir.DataType.INT64,
        shape=(batch[0] if len(batch) == 1 else None, 1),
        attributes={"sample_size": 1, "dtype": int(ir.DataType.INT64.value)},
    )
    return _builder_op(
        ctx,
        "Reshape",
        [drawn, _lower_i64_vector(ctx, batch, "categorical_shape")],
        name_hint="categorical_classes",
        dtype=ir.DataType.INT64,
        shape=batch,
    )


def _draw_largest(
    ctx: LoweringContextProtocol, logits: ir.Value, shape: Shape
) -> ir.Value:
    """Draw one class for each row with the largest sum of logit and Gumbel noise."""

    def emit(op_type: str, *inputs: ir.Value) -> ir.Value:
        return _builder_op(
            ctx,
            op_type,
            inputs,
            name_hint=f"categorical_{op_type.lower()}",
            dtype=ir.DataType.FLOAT,
            shape=shape,
        )

    noise = uniform_numbers(ctx, shape, ir.DataType.FLOAT)
    for op_type in ("Log", "Neg", "Log", "Neg"):
        noise = emit(op_type, noise)
    return _builder_op(
        ctx,
        "ArgMax",
        [emit("Add", logits, noise)],
        name_hint="categorical_classes",
        dtype=ir.DataType.INT64,
        shape=shape[:-1],
        attributes={"axis": -1, "keepdims": 0},
    )


@register_native_primitive(
    jaxpr_primitive=_CATEGORICAL_PRIM.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.random.categorical.html",
    onnx=[
        {
            "component": "Multinomial",
            "doc": "https://onnx.ai/onnx/operators/onnx__Multinomial.html",
        }
    ],
    since="0.12.1",
    context="primitives.random",
    component="random_categorical",
    testcases=[
        {
            "testcase": "random_categorical_logits_batch",
            "prng_mode": "onnx",
            "callable": lambda logits: jax.random.categorical(
                jax.random.PRNGKey(0), logits
            ),
            "input_values": [
                np.asarray(
                    [[0.1, 0.2, 0.7], [0.2, 0.7, 0.1]],
                    dtype=np.float32,
                )
            ],
            "expected_output_shapes": [(2,)],
            "expected_output_dtypes": [np.dtype(np.int32)],
            "run_only_f32_variant": True,
            "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(
                ["Multinomial:2x1 -> Reshape:2 -> Cast:2"],
                must_absent=["Softmax"],
                no_unused_inputs=True,
            ),
            "opset_version": 21,
        },
        {
            "testcase": "random_categorical_logits_batch_opset23",
            "prng_mode": "onnx",
            "callable": lambda logits: jax.random.categorical(
                jax.random.PRNGKey(0), logits
            ),
            "input_values": [
                np.asarray(
                    [[0.1, 0.2, 0.7], [0.2, 0.7, 0.1]],
                    dtype=np.float32,
                )
            ],
            "expected_output_shapes": [(2,)],
            "expected_output_dtypes": [np.dtype(np.int32)],
            "run_only_f32_variant": True,
            "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(
                ["RandomUniform -> Slice -> Log -> Neg -> Log -> Neg -> Add -> ArgMax"],
                no_unused_inputs=True,
            ),
            "opset_version": 23,
        },
        {
            "testcase": "random_categorical_logits_rank3",
            "prng_mode": "onnx",
            "callable": lambda logits: jax.random.categorical(
                jax.random.PRNGKey(0), logits
            ),
            "input_values": [
                np.asarray(
                    [
                        [
                            [0.1, 0.2, 0.7],
                            [0.2, 0.7, 0.1],
                            [0.6, 0.2, 0.2],
                            [0.3, 0.3, 0.4],
                        ],
                        [
                            [0.7, 0.2, 0.1],
                            [0.1, 0.3, 0.6],
                            [0.4, 0.5, 0.1],
                            [0.2, 0.2, 0.6],
                        ],
                    ],
                    dtype=np.float32,
                )
            ],
            "expected_output_shapes": [(2, 4)],
            "expected_output_dtypes": [np.dtype(np.int32)],
            "run_only_f32_variant": True,
            "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(
                ["Reshape:?x3 -> Multinomial:?x1 -> Reshape:2x4 -> Cast:2x4"],
                no_unused_inputs=True,
            ),
            "opset_version": 21,
        },
        {
            "testcase": "random_categorical_logits_rank3_opset23",
            "prng_mode": "onnx",
            "callable": lambda logits: jax.random.categorical(
                jax.random.PRNGKey(0), logits
            ),
            "input_values": [
                np.asarray(
                    [
                        [
                            [0.1, 0.2, 0.7],
                            [0.2, 0.7, 0.1],
                            [0.6, 0.2, 0.2],
                            [0.3, 0.3, 0.4],
                        ],
                        [
                            [0.7, 0.2, 0.1],
                            [0.1, 0.3, 0.6],
                            [0.4, 0.5, 0.1],
                            [0.2, 0.2, 0.6],
                        ],
                    ],
                    dtype=np.float32,
                )
            ],
            "expected_output_shapes": [(2, 4)],
            "expected_output_dtypes": [np.dtype(np.int32)],
            "run_only_f32_variant": True,
            "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(
                [
                    "RandomUniform:3x4x3 -> Slice:2x4x3 -> Log:2x4x3 -> Neg:2x4x3 -> Log:2x4x3 -> Neg:2x4x3 -> Add:2x4x3 -> ArgMax:2x4 -> Cast:2x4"
                ],
                must_absent=["Multinomial"],
                no_unused_inputs=True,
            ),
            "opset_version": 23,
        },
        {
            "testcase": "random_categorical_logits_symbolic_batch",
            "prng_mode": "onnx",
            "callable": lambda logits: jax.random.categorical(
                jax.random.PRNGKey(0), logits
            ),
            "input_shapes": [("B", 3)],
            "run_only_dynamic": True,
            "expected_output_shapes": [("B",)],
            "expected_output_dtypes": [np.dtype(np.int32)],
            "run_only_f32_variant": True,
            "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(
                [
                    "Multinomial:Bx1 -> Reshape:B -> Cast:B",
                ],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
            "opset_version": 21,
        },
        {
            "testcase": "random_categorical_logits_symbolic_batch_opset23",
            "prng_mode": "onnx",
            "callable": lambda logits: jax.random.categorical(
                jax.random.PRNGKey(0), logits
            ),
            "input_shapes": [("B", 3)],
            "run_only_dynamic": True,
            "expected_output_shapes": [("B",)],
            "expected_output_dtypes": [np.dtype(np.int32)],
            "run_only_f32_variant": True,
            "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(
                [
                    "RandomUniformLike -> Slice -> Log -> Neg -> Log -> Neg -> Add -> ArgMax:B -> Cast:B",
                ],
                must_absent=["Multinomial"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
            "opset_version": 23,
        },
    ],
)
class RandomCategoricalPlugin(PrimitiveLeafPlugin):
    """Lower ``jax.random.categorical`` to ONNX ``Multinomial``.

    ONNX Runtime does not implement the version of the operator from opset 22, so the
    export takes the largest sum of a logit and Gumbel noise there, as JAX does.
    """

    _PRIM: ClassVar[Primitive] = _CATEGORICAL_PRIM
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(key: AbstractValue, logits: AbstractValue) -> ShapedArray:
        del key
        return ShapedArray(logits.shape[:-1], np.dtype(jnp.result_type(int)))

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        (_, logits_var), (out_var,) = eqn.invars, eqn.outvars
        shape = normalized_shape(logits_var.aval.shape)
        logits = cast_value_to_dtype(
            ctx,
            ctx.get_value_for_var(logits_var),
            ir.DataType.FLOAT,
            name_hint="categorical_logits",
        )
        if int(getattr(ctx.builder, "opset", 21)) <= 21:
            classes = _draw_multinomial(ctx, logits, shape)
        else:
            classes = _draw_largest(ctx, logits, shape)
        dtype = numpy_dtype_to_ir(np.dtype(out_var.aval.dtype))
        result = cast_value_to_dtype(ctx, classes, dtype, name_hint="categorical_out")
        ctx.bind_value_for_var(out_var, result)

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if not cls._ABSTRACT_EVAL_BOUND:
            cls._PRIM.def_abstract_eval(cls.abstract_eval)
            cls._ABSTRACT_EVAL_BOUND = True

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        storage_slot = "__orig_impl__categorical"

        def _make_value(
            orig: Callable[..., ArrayLike] | None,
        ) -> Callable[..., ArrayLike]:
            if orig is None:
                raise RuntimeError("Original jax.random.categorical not found")
            setattr(cls._PRIM, storage_slot, orig)

            def _patched(
                key: ArrayLike,
                logits: ArrayLike,
                axis: int = -1,
                shape: tuple[Any, ...] | list[Any] | None = None,
                replace: bool = True,
                mode: str | None = None,
            ) -> ArrayLike:
                if threefry_enabled():
                    # Trace JAX's own sampler so the key is honoured.
                    return orig(
                        key, logits, axis=axis, shape=shape, replace=replace, mode=mode
                    )
                logits = jnp.asarray(logits)
                is_last = logits.ndim > 0 and axis in (-1, logits.ndim - 1)
                if shape is not None or not (replace and is_last):
                    raise NotImplementedError("JAX samples with its own operations")
                if not isinstance(logits.shape[-1], int):
                    raise NotImplementedError("Multinomial needs a known class count")
                return cls._PRIM.bind(key, logits)

            return _patched

        return [
            MonkeyPatchSpec(
                target="jax.random",
                attr="categorical",
                make_value=_make_value,
                delete_if_missing=False,
            )
        ]


@RandomCategoricalPlugin._PRIM.def_impl
def _random_categorical_impl(key: ArrayLike, logits: ArrayLike) -> ArrayLike:
    orig = getattr(
        RandomCategoricalPlugin._PRIM,
        "__orig_impl__categorical",
        jax.random.categorical,
    )
    return orig(key, logits)
