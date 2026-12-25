# tests/extra_tests/converter/test_error_messages.py

"""Errors name the function of the user and explain wrong arguments."""

from __future__ import annotations

from functools import partial

import equinox as eqx
import jax
import numpy as np
import pytest
from flax import nnx

from jax2onnx import to_onnx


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
