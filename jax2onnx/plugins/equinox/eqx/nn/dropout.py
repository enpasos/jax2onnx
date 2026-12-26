# jax2onnx/plugins/equinox/eqx/nn/dropout.py

from __future__ import annotations

from typing import Callable, ClassVar

import equinox as eqx
import jax
import jax.core as jax_core
import numpy as np
from jax.extend.core import Primitive
from jax.core import ShapedArray

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._dropout import (
    lower_dropout,
    register_dropout_primitive,
    uses_onnx_dropout,
)
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins._post_check_onnx_graph import expect_graph
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive="eqx.nn.dropout",
    jax_doc="https://docs.kidger.site/equinox/api/nn/dropout/",
    onnx=[
        {
            "component": "Dropout",
            "doc": "https://onnx.ai/onnx/operators/onnx__Dropout.html",
        },
        {
            "component": "Not",
            "doc": "https://onnx.ai/onnx/operators/onnx__Not.html",
        },
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.8.0",
    context="primitives.eqx",
    component="dropout",
    testcases=[
        {
            "testcase": "eqx_dropout_inference_mode",
            "callable": eqx.nn.Dropout(p=0.42, inference=True),
            "input_shapes": [(64,)],
            "post_check_onnx_graph": expect_graph(
                [
                    {
                        "path": "Dropout:64",
                        "inputs": {1: {"const": 0.42}, 2: {"const_bool": False}},
                        "must_absent": ["Not"],
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "eqx_dropout_training_mode",
            "prng_mode": "onnx",
            "callable": lambda x, model=eqx.nn.Dropout(p=0.5, inference=False): model(
                x, key=jax.random.PRNGKey(0)
            ),
            "input_shapes": [(64,)],
            "skip_numeric_validation": True,
            "post_check_onnx_graph": expect_graph(
                [
                    {
                        "path": "Dropout:64",
                        "inputs": {1: {"const": 0.5}, 2: {"const_bool": True}},
                        "must_absent": ["Not"],
                    },
                    "Dropout:64 -> Where:64",
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "eqx_dropout_dynamic_inference",
            "callable": lambda x, inference, key=None, model=eqx.nn.Dropout(
                p=0.5
            ): model(x, key=key, inference=inference),
            "input_shapes": [(64,)],
            "input_params": {"inference": np.array(True, dtype=bool)},
            "post_check_onnx_graph": expect_graph(
                [
                    {
                        "path": "Not -> Dropout:64",
                        "inputs": {1: {"const": 0.5}},
                    },
                    "Not -> Dropout:64 -> Where:64",
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "eqx_dropout_call_time_inference",
            "callable": lambda x, model=eqx.nn.Dropout(p=0.5): model(x, inference=True),
            "input_shapes": [(64,)],
            "post_check_onnx_graph": expect_graph(
                [
                    {
                        "path": "Dropout:64",
                        "inputs": {1: {"const": 0.5}, 2: {"const_bool": False}},
                        "must_absent": ["Not"],
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "eqx_dropout_batched_inference",
            "callable": lambda xs, _mod=eqx.nn.Dropout(p=0.3, inference=True): jax.vmap(
                _mod
            )(xs),
            "input_shapes": [("B", 64)],
            "post_check_onnx_graph": expect_graph(
                [
                    {
                        "path": "Dropout:Bx64",
                        "inputs": {1: {"const": 0.3}, 2: {"const_bool": False}},
                        "must_absent": ["Not"],
                    }
                ],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
    ],
)
class DropoutPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar[Primitive] = Primitive("eqx.nn.dropout")
    _PRIM.multiple_results = False
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        x: jax_core.AbstractValue,
        inference: jax_core.AbstractValue,
        *,
        p: float,
        call_time: bool = False,
    ) -> ShapedArray:
        del inference, p, call_time
        return ShapedArray(x.shape, x.dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: jax_core.JaxprEqn) -> None:
        lower_dropout(
            ctx,
            eqn,
            flag_name="inference",
            rate=eqn.params["p"],
            call_time=eqn.params["call_time"],
        )

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return [
            AssignSpec("equinox.nn", "dropout_p", cls._PRIM, delete_if_missing=True),
            MonkeyPatchSpec(
                target="equinox.nn.Dropout",
                attr="__call__",
                make_value=lambda orig: cls._patch_call(orig),
                delete_if_missing=False,
            ),
        ]

    @staticmethod
    def _patch_call(
        orig: Callable[..., jax.Array] | None,
    ) -> Callable[..., jax.Array]:
        def wrapped(
            self: eqx.nn.Dropout,
            x: jax.Array,
            *,
            key: jax.Array | None = None,
            inference: bool | np.bool_ | jax.Array | None = None,
            deterministic: bool | None = None,
        ) -> jax.Array:
            call_time = deterministic is not None or inference is not None
            inference_arg: bool | np.bool_ | jax.Array | None
            if deterministic is not None:
                inference_arg = deterministic
            elif inference is not None:
                inference_arg = inference
            else:
                inference_arg = self.inference
            if isinstance(self.p, (int, float)) and self.p == 0:
                inference_arg = True
                call_time = False
            if orig is not None and not uses_onnx_dropout(
                "inference", inference_arg, call_time=call_time
            ):
                # Equinox deprecated `deterministic` in favor of `inference`.
                return orig(self, x, key=key, inference=inference_arg)
            return DropoutPlugin._PRIM.bind(
                x, inference_arg, p=float(self.p), call_time=call_time
            )

        return wrapped

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if not cls._ABSTRACT_EVAL_BOUND:
            cls._PRIM.def_abstract_eval(
                lambda x, inference, *, p, call_time=False: cls.abstract_eval(
                    x, inference, p=p, call_time=call_time
                )
            )
            cls._ABSTRACT_EVAL_BOUND = True


register_dropout_primitive(DropoutPlugin._PRIM)
