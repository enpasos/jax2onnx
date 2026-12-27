# tests/extra_tests/converter/test_error_messages.py

"""Errors name the function of the user and explain wrong arguments."""

from __future__ import annotations

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from jax2onnx import StateInput, to_onnx


def _absolute(image: jax.Array) -> jax.Array:
    return image if image.sum() > 0 else -image


class _Plain:
    def __call__(self, image: jax.Array) -> jax.Array:
        return _absolute(image)


class _Module(nnx.Module):
    def __call__(self, image: jax.Array) -> jax.Array:
        return _absolute(image)


class _Equinox(eqx.Module):
    def __call__(self, image: jax.Array) -> jax.Array:
        return _absolute(image)


class _Dictionary(dict[str, int]):
    """A common helper whose attributes are its keys, so others raise KeyError."""

    def __getattr__(self, name: str) -> int:
        return self[name]

    def __call__(self, image: jax.Array) -> jax.Array:
        return _absolute(image)


@pytest.mark.parametrize(
    ("function", "name"),
    [
        (_absolute, "_absolute"),
        (lambda image: _absolute(image), "<lambda>"),
        (jax.jit(_absolute), "_absolute"),
        (nnx.jit(_absolute), "_absolute"),
        (_Plain(), "__call__"),
        (_Plain().__call__, "__call__"),
        (_Module(), "__call__"),
        (_Equinox(), "__call__"),
    ],
)
def test_an_error_names_the_function_and_its_argument(function, name):
    with pytest.raises(jax.errors.TracerBoolConversionError) as error:
        to_onnx(function, [("B", 3)])
    assert f"{name} at {__file__}:" in str(error.value)
    assert "the argument image" in str(error.value)


def test_an_object_that_raises_other_errors_for_unknown_attributes_is_named():
    with pytest.raises(jax.errors.TracerBoolConversionError, match="__call__ at "):
        to_onnx(_Dictionary(size=3), [("B", 3)])


def test_an_error_names_the_free_argument_of_a_partial_function():
    def choose(scale, image):
        return scale * _absolute(image)

    with pytest.raises(jax.errors.TracerBoolConversionError, match="argument image"):
        to_onnx(partial(choose, 2.0), [("B", 3)])


def test_an_error_names_a_function_with_a_result_that_is_no_array():
    def label(image):
        return "cat"

    with pytest.raises(TypeError, match="label at .*test_error_messages"):
        to_onnx(label, [("B", 3)])


def test_a_function_with_keyword_arguments_is_named():
    def scaled(image, *, scale):
        return scale * _absolute(image)

    with pytest.raises(jax.errors.TracerBoolConversionError, match="scaled at "):
        to_onnx(scaled, [("B", 3)], input_params={"scale": 2.0})


def test_an_error_names_the_array_of_an_argument_with_several_arrays():
    def scaled(image, weights):
        return weights["scale"] * _absolute(image + weights["offset"])

    with pytest.raises(jax.errors.TracerBoolConversionError) as error:
        to_onnx(scaled, [("B", 3), {"offset": (3,), "scale": (3,)}])
    assert f"scaled at {__file__}:" in str(error.value)
    assert "arguments image and weights['offset']" in str(error.value)


def test_an_error_about_declared_state_names_the_function():
    class Scaled(nnx.Module):
        def __init__(self) -> None:
            self.scale = nnx.Param(jnp.ones(3))

        def __call__(self, image: jax.Array, mask: jax.Array | None = None):
            return _absolute(self.scale[...]) * image

    model = Scaled()
    with pytest.raises(jax.errors.TracerBoolConversionError) as error:
        to_onnx(model, [("B", 3)], state=[StateInput(model.scale[...], "scale")])
    assert f"__call__ at {__file__}:" in str(error.value)
    # The state is not the optional argument of the function.
    assert "mask" not in str(error.value)


@pytest.mark.parametrize("opset", ["21", 21.0, None, True])
def test_an_opset_of_another_type_is_explained(opset):
    with pytest.raises(TypeError, match="opset must be an integer"):
        to_onnx(_absolute, [("B", 3)], opset=opset)


def test_an_opset_is_positive():
    with pytest.raises(ValueError, match="opset must be at least 1"):
        to_onnx(_absolute, [("B", 3)], opset=0)


def test_an_opset_can_be_a_numpy_integer():
    model = to_onnx(lambda x: x, [("B", 3)], opset=np.int64(21))
    assert model.opset_import[0].version == 21


def _flatten_after_pooling(image):
    small = nnx.max_pool(image, (2, 2), strides=(2, 2))
    return small.reshape(small.shape[0], -1, small.shape[-1])


def _add_positions(tokens):
    return tokens + jnp.ones((16, 4))[: tokens.shape[1]]


@pytest.mark.parametrize(
    ("function", "shape", "accepted"),
    [
        (_flatten_after_pooling, ("B", "H", "W", 3), ("B", "2*H", "2*W", 3)),
        (lambda x: jnp.split(x, 4), ("H", 3), ("4*H", 3)),
        (lambda x: x[::2] + x[1::2], ("H",), ("2*H",)),
        (lambda x: x[1:] if x.shape[0] > 7 else x, ("T",), ("T + 7",)),
        (_add_positions, ("B", "T", 4), "T <= 16"),
    ],
)
def test_an_error_explains_how_to_name_the_sizes_that_a_model_accepts(
    function, shape, accepted
):
    with pytest.raises(Exception) as error:
        to_onnx(function, [shape])
    assert any('"4*H" stands for' in note for note in error.value.__notes__)

    if isinstance(accepted, str):
        sizes = jax.export.symbolic_shape("B, T, 4", constraints=[accepted])
        accepted = jax.ShapeDtypeStruct(sizes, np.float32)
    to_onnx(function, [accepted])


def test_an_error_about_known_sizes_has_no_hint_about_unknown_ones():
    def fail(x):
        raise ValueError(f"max(1, 2) is more than {x.shape[0]}")

    with pytest.raises(ValueError, match="more than 1") as error:
        to_onnx(fail, [(1,)])
    assert not any("4*H" in note for note in getattr(error.value, "__notes__", []))


@pytest.mark.parametrize("draws_noise", [False, True])
def test_an_error_names_the_line_of_the_operation(draws_noise):
    def fail(x):
        # The converter replaces random keys and traces the program again for this.
        noise = jax.random.normal(jax.random.key(0), x.shape) if draws_noise else 1
        return jax.pure_callback(np.sin, x, x + noise)

    with pytest.raises(Exception) as error:
        to_onnx(fail, [(3,)])
    (note,) = error.value.__notes__
    assert "'pure_callback'" in note
    assert "test_error_messages.py" in note and note.endswith("fail.")


def test_an_error_names_an_operation_inside_of_a_jax_function():
    def fail(x):
        return jnp.linalg.svd(x + 1j)[1]

    with pytest.raises(NotImplementedError, match="'svd'") as error:
        to_onnx(fail, [(3, 3)])
    (note,) = error.value.__notes__
    assert "'svd'" in note
    assert "test_error_messages.py" in note and note.endswith("fail.")
