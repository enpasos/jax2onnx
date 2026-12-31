# tests/extra_tests/converter/test_onnx_function_inlining.py

"""Tools of ONNX and ONNX IR replace the calls of ONNX functions by their bodies."""

from __future__ import annotations

from collections.abc import Callable

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnx.inliner
import onnx.version_converter
import onnx_ir as ir
from onnx_ir.passes.common import InlinePass
import pytest

from jax2onnx import onnx_function, to_onnx
from tests.extra_tests.helpers.runtime import assert_matches_jax, run_onnx

_X = np.linspace(-1.0, 1.0, 6, dtype=np.float32).reshape(2, 3)


@onnx_function
def _scaled(x):
    return jnp.tanh(x) * 2.0


@onnx_function
def _twice(x):
    return _scaled(x) + _scaled(x + 1.0)


@onnx_function(unique=True, namespace="example.layers")
class _Block(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(3, 3, rngs=rngs)

    def __call__(self, x):
        return _twice(self.linear(x))


def _program() -> Callable[[jax.Array], jax.Array]:
    block = _Block(nnx.Rngs(0))
    return lambda x: block(x) + _twice(x)


def _inline_with_onnx(model: onnx.ModelProto) -> onnx.ModelProto:
    return onnx.inliner.inline_local_functions(model)


def _inline_with_onnx_ir(model: onnx.ModelProto) -> onnx.ModelProto:
    converted = ir.from_proto(model)
    InlinePass()(converted)
    return ir.to_proto(converted)


def _assert_same_results(changed: onnx.ModelProto, model: onnx.ModelProto) -> None:
    onnx.checker.check_model(changed, full_check=True)
    (actual,), (expected,) = run_onnx(changed, [_X]), run_onnx(model, [_X])
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


@pytest.mark.parametrize("inline", [_inline_with_onnx, _inline_with_onnx_ir])
def test_tools_can_inline_the_functions(inline):
    model = assert_matches_jax(_program(), _X)
    assert {function.name for function in model.functions} == {
        "_Block",
        "_scaled",
        "_twice",
    }

    inlined = inline(model)

    assert not inlined.functions
    _assert_same_results(inlined, model)


def test_a_model_with_functions_can_change_its_opset():
    """The way that docs/user_guide/known_limitations.md recommends."""
    model = to_onnx(_program(), inputs=[_X.shape], opset=21)

    converted = onnx.version_converter.convert_version(_inline_with_onnx(model), 23)

    assert {entry.domain: entry.version for entry in converted.opset_import}[""] == 23
    _assert_same_results(converted, model)
