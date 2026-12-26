# jax2onnx/plugins/flax/nnx/dropout.py

from __future__ import annotations
from typing import Any, Callable, ClassVar, Final, Sequence
import numpy as np
import numpy.typing as npt
import logging
from jax2onnx._compat.jax import (
    AbstractValue,
    JaxprEqn,
    Primitive,
    ShapedArray,
)
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    construct_and_call,
    register_native_primitive,
    with_rng_seed,
)

from jax2onnx.plugins._dropout import (
    lower_dropout,
    register_dropout_primitive,
    uses_onnx_dropout,
)
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec

from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG

from flax import nnx

logger: logging.Logger = logging.getLogger(__name__)


def _tp_to_numpy(tp: Any) -> Any:
    """Convert an ONNX TensorProto-like object to a NumPy array without importing onnx."""
    # Prefer raw_data when present
    if getattr(tp, "raw_data", None):
        # Minimal dtype map for the scalars we use here (BOOL/FP32/FP64)
        dt_map = {1: np.float32, 11: np.float64, 9: np.bool_}
        dtype = dt_map.get(getattr(tp, "data_type", 0), np.uint8)
        arr: npt.NDArray[Any] = np.frombuffer(tp.raw_data, dtype=dtype)
        shape = tuple(getattr(tp, "dims", ()))
        return arr.reshape(shape) if shape else (arr[0] if arr.size == 1 else arr)
    # Fallback to typed *_data fields
    dt = getattr(tp, "data_type", 0)
    if dt == 1 and getattr(tp, "float_data", None):
        arr = np.array(tp.float_data, dtype=np.float32)
    elif dt == 11 and getattr(tp, "double_data", None):
        arr = np.array(tp.double_data, dtype=np.float64)
    elif dt == 9 and getattr(tp, "int32_data", None):
        arr = np.array(tp.int32_data, dtype=np.bool_)
    else:
        arr = np.array([], dtype=np.float32)
    shape = tuple(getattr(tp, "dims", ()))
    return arr.reshape(shape) if shape else (arr[0] if arr.size == 1 else arr)


# Structural sanity check for call-params path:
#  - ensure a Not feeds Dropout with expected shapes (primitive vs MLP)
#  - ensure a Where reads the mask, so that ONNX Runtime keeps the Dropout
_CALL_CHECK: Final = EG(
    ["Not -> Dropout:Bx10 -> Where:Bx10", "Not -> Dropout:Bx20 -> Where:Bx20"],
    symbols={"B": None},
    mode="any",
    search_functions=False,
)


def _find_initializer(model: Any, name: str) -> Any | None:
    g = getattr(model, "graph", None)
    if g is None:
        return None
    return next(
        (i for i in getattr(g, "initializer", []) if getattr(i, "name", "") == name),
        None,
    )


def post_check_onnx_graph_init(model: Any) -> bool:
    """
    Init-params path checker:
      • path: input -> Dropout -> output with shape Bx10 (edge after Dropout)
      • no Not nodes
      • both ratio and training_mode are initializers, with values 0.5 and False
    """
    # 1) Structural + shape check on the top graph
    ok_path = EG(
        ["Dropout:Bx10"],
        symbols={"B": None},
        must_absent=["Not"],
        no_unused_inputs=True,
        mode="all",
        search_functions=False,
    )(model)
    if not ok_path:
        return False

    # 2) Initializer value checks
    g = getattr(model, "graph", None)
    if g is None:
        return False
    drop = next(
        (n for n in getattr(g, "node", []) if getattr(n, "op_type", "") == "Dropout"),
        None,
    )
    if drop is None:
        return False
    d_in = getattr(drop, "input", [])
    if len(d_in) < 3:
        return False
    ratio_name = d_in[1]
    tm_name = d_in[2]
    ratio_init = _find_initializer(model, ratio_name)
    tm_init = _find_initializer(model, tm_name)
    if ratio_init is None or tm_init is None:
        return False
    r_np = _tp_to_numpy(ratio_init)
    t_np = _tp_to_numpy(tm_init)
    try:
        ratio_ok = np.isclose(np.asarray(r_np).astype(np.float64), 0.5).all()
        tm_ok = (np.asarray(t_np).astype(np.bool_) == np.array(False)).all()
    except Exception:
        return False
    return bool(ratio_ok and tm_ok)


def post_check_onnx_graph(model: Any) -> bool:
    if not _CALL_CHECK(model):
        return False
    g = getattr(model, "graph", None)
    if g is None:
        return False
    nodes = list(getattr(g, "node", []))
    prod_by_output: dict[str, Any] = {}
    for n in nodes:
        for o in getattr(n, "output", []):
            if o:
                prod_by_output[o] = n

    d = next((n for n in nodes if getattr(n, "op_type", "") == "Dropout"), None)
    if d is None:
        return False
    d_in = list(getattr(d, "input", []))
    if len(d_in) < 3:
        return False

    ratio_name = d_in[1]
    tm_name = d_in[2]
    if not ratio_name:
        return False
    ratio_init = _find_initializer(model, ratio_name)
    if ratio_init is None:
        return False

    if not tm_name:
        return False
    if _find_initializer(model, tm_name) is not None:
        return False

    # Dynamic path: expect a Not producer and a non-initializer source
    not_node = prod_by_output.get(tm_name)
    if not_node is None or getattr(not_node, "op_type", "") != "Not":
        return False
    nin = list(getattr(not_node, "input", []))
    if not nin:
        return False
    src_name = nin[0]
    # Source must not be an initializer constant
    if _find_initializer(model, src_name) is not None:
        return False
    return True


@register_native_primitive(
    jaxpr_primitive="nnx.dropout",
    jax_doc="https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/stochastic.html#flax.nnx.Dropout",
    onnx=[
        {
            "component": "Constant",
            "doc": "https://onnx.ai/onnx/operators/onnx__Constant.html",
        },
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
    since="0.1.0",
    context="primitives.nnx",
    component="dropout",
    testcases=[
        {
            "testcase": "dropout_init_params",
            "callable": construct_and_call(
                nnx.Dropout,
                rate=0.5,
                deterministic=True,
                rngs=with_rng_seed(5),
            ),
            "input_shapes": [("B", 10)],
            # Modern check: shape/path via expect_graph and strict initializer values
            "post_check_onnx_graph": post_check_onnx_graph_init,
        },
        {
            "testcase": "dropout_call_params",
            "callable": construct_and_call(
                nnx.Dropout,
                rate=0.5,
                deterministic=False,
                rngs=with_rng_seed(5),
            ),
            "input_shapes": [("B", 10)],
            "input_params": {"deterministic": True},
            # Structural check: Dropout retains shape while inlining training_mode=False
            "post_check_onnx_graph": post_check_onnx_graph,
        },
    ],
)
class DropoutPlugin(PrimitiveLeafPlugin):
    """IR-only plugin for flax.nnx.Dropout."""

    _PRIM: ClassVar[Primitive] = Primitive("nnx.dropout")
    _PRIM.multiple_results = False
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(
        x: AbstractValue,
        deterministic: Any,
        *,
        rate: float,
        call_time: bool = False,
        broadcast_dims: tuple[int, ...] = (),
    ) -> ShapedArray:
        del deterministic, rate, call_time, broadcast_dims
        return ShapedArray(x.shape, x.dtype)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_dropout(ctx, eqn, flag_name="deterministic", **eqn.params)

    @staticmethod
    def _dropout(
        x: Any,
        deterministic: Any,
        *,
        rate: float,
        call_time: bool,
        broadcast_dims: Sequence[int] = (),
    ) -> Any:
        return DropoutPlugin._PRIM.bind(
            x,
            deterministic,
            rate=rate,
            call_time=call_time,
            broadcast_dims=tuple(broadcast_dims),
        )

    @staticmethod
    def _make_patch(orig_fn: Callable[..., Any] | None) -> Callable[..., Any]:
        def patched(
            self: nnx.Dropout,
            inputs: Any,
            *,
            deterministic: Any | None = None,
            rngs: Any | None = None,
        ) -> Any:
            x = inputs
            if deterministic is None:
                # init-params path
                det = self.deterministic
                call_time = False
            else:
                # call-params path → force dynamic lowering (build Not)
                det = deterministic
                call_time = True
            if orig_fn is not None and not uses_onnx_dropout(
                "deterministic", det, call_time=call_time
            ):
                return orig_fn(self, x, deterministic=deterministic, rngs=rngs)
            return DropoutPlugin._dropout(
                x,
                det,
                rate=float(self.rate),
                call_time=call_time,
                broadcast_dims=self.broadcast_dims,
            )

        return patched

    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return [
            AssignSpec("flax.nnx", "dropout_p", cls._PRIM, delete_if_missing=True),
            MonkeyPatchSpec(
                target="flax.nnx.Dropout",
                attr="__call__",
                make_value=lambda orig: cls._make_patch(orig),
                delete_if_missing=False,
            ),
        ]

    @classmethod
    def ensure_abstract_eval_bound(cls) -> None:
        if not cls._ABSTRACT_EVAL_BOUND:
            cls._PRIM.def_abstract_eval(cls.abstract_eval)
            cls._ABSTRACT_EVAL_BOUND = True


register_dropout_primitive(DropoutPlugin._PRIM)
