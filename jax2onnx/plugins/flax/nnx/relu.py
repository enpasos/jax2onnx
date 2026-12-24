# jax2onnx/plugins/flax/nnx/relu.py

from __future__ import annotations
from typing import ClassVar, Final, cast

import jax

from jax2onnx._compat.jax import (
    JaxprEqn,
    Primitive as JaxPrimitive,
    ShapedArray,
)
from flax import nnx
from numpy.typing import ArrayLike

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)
from jax2onnx.plugins._post_check_onnx_graph import expect_graph
from jax2onnx.plugins.jax.nn._builder_utils import (
    lower_unary_elementwise,
)


nnx_relu_p: Final[JaxPrimitive] = JaxPrimitive("nnx.relu")
nnx_relu_p.def_impl(lambda x: jax.nn.relu(x))
nnx_relu_p.def_abstract_eval(lambda x: ShapedArray(x.shape, x.dtype))


@register_native_primitive(
    jaxpr_primitive=nnx_relu_p.name,
    jax_doc="https://jax.readthedocs.io/en/latest/_autosummary/jax.nn.relu.html",
    onnx=[
        {"component": "Relu", "doc": "https://onnx.ai/onnx/operators/onnx__Relu.html"}
    ],
    since="0.2.0",
    context="primitives.nnx",
    component="relu",
    testcases=[
        {
            "testcase": "relu_1d",
            "callable": lambda x: nnx.relu(x),
            "input_shapes": [(3,)],
            "post_check_onnx_graph": expect_graph(
                ["Relu:3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "relu_4d",
            "callable": lambda x: nnx.relu(x),
            "input_shapes": [("B", 28, 28, 32)],
            "post_check_onnx_graph": expect_graph(
                ["Relu:Bx28x28x32"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
    ],
)
class ReluPlugin(PrimitiveLeafPlugin):
    """
    plugins IR converter for flax.nnx.relu → ONNX Relu.
    """

    _PRIM: ClassVar[JaxPrimitive] = nnx_relu_p

    # ---------------- lowering (IR) ----------------
    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_unary_elementwise(
            ctx,
            eqn,
            op_name="Relu",
            input_hint="relu_in",
            output_hint="relu_out",
        )

    # ---------------- monkey patch binding ----------------
    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        def _patched_relu(x: ArrayLike) -> ArrayLike:
            return cast(ArrayLike, nnx_relu_p.bind(x))

        return [
            MonkeyPatchSpec(
                target="flax.nnx",
                attr="relu",
                make_value=lambda _: _patched_relu,
                delete_if_missing=False,
            )
        ]
