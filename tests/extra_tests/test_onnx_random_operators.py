# tests/extra_tests/test_onnx_random_operators.py

"""With ``prng_mode="onnx"``, samples ignore the key but have the right distribution."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
import pytest

from jax2onnx import onnx_function, to_onnx

_COUNT = 4000


def _sample(
    function: Callable[..., Any],
    *inputs: np.ndarray,
    specs: Sequence[Any] = (),
) -> list[np.ndarray]:
    """Export ``function`` of a key and draw from the model."""
    words = np.asarray([0, 42], np.uint32)
    model = to_onnx(
        lambda key, *rest: function(jax.random.wrap_key_data(key), *rest),
        [jax.ShapeDtypeStruct((2,), np.uint32), *(specs or inputs)],
        opset=21,  # ONNX Runtime has no kernels for the random operators of opset 22.
        prng_mode="onnx",
    )
    onnx.checker.check_model(model, full_check=True)
    ort.set_seed(5)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    names = [value.name for value in session.get_inputs()]
    return list(session.run(None, dict(zip(names, (words, *inputs), strict=True))))


def _split(draw: Callable[[jax.Array], Any], count: int = 2) -> Callable[..., Any]:
    """Draw with several keys."""
    return lambda key: tuple(draw(k) for k in jax.random.split(key, count))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_every_bit_is_random(dtype: type) -> None:
    with jax.enable_x64(dtype is np.uint64):
        (bits,) = _sample(lambda key: jax.random.bits(key, (_COUNT,), dtype))

    assert bits.dtype == dtype
    for position in range(np.iinfo(dtype).bits):
        share = np.mean((bits >> dtype(position)) & dtype(1))
        assert abs(share - 0.5) < 0.05, position


@pytest.mark.parametrize("count", [2, 3, 8, 256])
def test_integers_reach_every_value(count: int) -> None:
    (values,) = _sample(lambda key: jax.random.randint(key, (_COUNT,), 0, count))

    shares = np.bincount(values, minlength=count) / _COUNT
    assert shares.size == count
    np.testing.assert_allclose(shares, 1 / count, atol=4 * (1 / count / _COUNT) ** 0.5)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("shape", [(_COUNT, 4), (_COUNT // 4, 4, 4)])
def test_classes_have_their_probabilities(dtype: type, shape: tuple[int, ...]) -> None:
    probabilities = np.array([0.02, 0.08, 0.2, 0.7])
    logits = np.broadcast_to(np.log(probabilities) + 1, shape).astype(dtype)
    with jax.enable_x64(dtype is np.float64):
        (classes,) = _sample(lambda key, x: jax.random.categorical(key, x), logits)
        expected = jax.eval_shape(
            lambda x: jax.random.categorical(jax.random.key(0), x), logits
        )

    assert (classes.shape, classes.dtype) == (shape[:-1], expected.dtype)
    shares = np.bincount(classes.ravel(), minlength=4) / _COUNT
    np.testing.assert_allclose(shares, probabilities, atol=0.03)


def test_other_forms_of_categorical() -> None:
    logits = np.log(np.array([[0.1, 0.9], [0.5, 0.5], [0.9, 0.1]], np.float32))

    def draw(key: jax.Array, x: jax.Array) -> tuple[jax.Array, ...]:
        return (
            jax.random.categorical(key, x, axis=0),
            jax.random.categorical(key, x, shape=(500, 3)),
            jax.random.categorical(key, x, shape=(2, 3), replace=False),
            jax.random.categorical(key, x[0]),
        )

    first_axis, many, without_replacement, single = _sample(draw, logits)
    assert first_axis.shape == (2,) and single.shape == ()
    np.testing.assert_allclose(many.mean(axis=0), [0.9, 0.5, 0.1], atol=0.08)
    np.testing.assert_array_equal(without_replacement.sum(axis=0), [1, 1, 1])


_DRAWS: dict[str, Callable[..., Any]] = {
    "normal": lambda key, shape: jax.random.normal(key, shape),
    "uniform": lambda key, shape: jax.random.uniform(key, shape),
    "truncated_normal": lambda key, shape: jax.random.truncated_normal(
        key, -2.0, 2.0, shape
    ),
    "gamma": lambda key, shape: jax.random.gamma(key, 2.0, shape),
}


@pytest.mark.parametrize("name", _DRAWS)
def test_draws_with_different_keys_are_independent(name: str) -> None:
    draw = _DRAWS[name]
    first, second = _sample(_split(lambda key: draw(key, (_COUNT,))))

    assert first.std() > 0.1
    assert abs(np.corrcoef(first, second)[0, 1]) < 0.06


@pytest.mark.parametrize("name", _DRAWS)
def test_single_numbers_with_different_keys_differ(name: str) -> None:
    # ONNX Runtime gives neighbouring nodes almost the same first number.
    numbers = _sample(_split(lambda key: _DRAWS[name](key, ()), 6))

    assert np.std([float(number) for number in numbers]) > 0.05


def test_flips_with_different_keys_are_independent() -> None:
    first, second = _sample(_split(lambda key: jax.random.bernoulli(key, 0.5, (99, 7))))
    assert abs(np.mean(first == second) - 0.5) < 0.1

    flips = _sample(_split(lambda key: jax.random.bernoulli(key, 0.5), 24))
    assert 0 < sum(map(bool, flips)) < 24


def test_beta_combines_independent_loops() -> None:
    # Two loops with one structure draw the numbers of the two gamma distributions.
    (samples,) = _sample(lambda key: jax.random.beta(key, 2.0, 3.0, (_COUNT,)))

    np.testing.assert_allclose([samples.mean(), samples.std()], [0.4, 0.2], atol=0.02)


@pytest.mark.parametrize("name", _DRAWS)
def test_vmap_draws_for_every_key(name: str) -> None:
    def draw(key: jax.Array) -> jax.Array:
        return jax.vmap(lambda k: _DRAWS[name](k, (3,)))(jax.random.split(key, 50))

    (samples,) = _sample(draw)
    assert samples.shape == (50, 3)
    assert np.unique(samples).size == 150


def test_flips_and_classes_under_vmap() -> None:
    def draw(key: jax.Array) -> tuple[jax.Array, jax.Array]:
        keys = jax.random.split(key, _COUNT)
        return (
            jax.vmap(lambda k: jax.random.bernoulli(k, 0.2))(keys),
            jax.vmap(lambda k: jax.random.categorical(k, jnp.log(jnp.array([1, 3]))))(
                keys
            ),
        )

    flips, classes = _sample(draw)
    assert flips.shape == classes.shape == (_COUNT,)
    np.testing.assert_allclose([flips.mean(), classes.mean()], [0.2, 0.75], atol=0.03)


def test_sizes_can_be_symbolic() -> None:
    def noisy(key: jax.Array, x: jax.Array) -> tuple[jax.Array, ...]:
        return (
            x + jax.random.normal(key, x.shape),
            x + jax.random.uniform(key, x.shape),
            jax.random.bernoulli(key, 0.5, x.shape),
            jax.random.categorical(key, x),
        )

    results = _sample(noisy, np.zeros((5, 3), np.float32), specs=[("B", 3)])
    assert [result.shape for result in results] == [(5, 3)] * 3 + [(5,)]
    assert np.unique(results[0]).size == np.unique(results[1]).size == 15


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, None])
@pytest.mark.parametrize("x64", [False, True])
def test_normal_has_the_type_of_jax(dtype: type | None, x64: bool) -> None:
    with jax.enable_x64(x64):
        (samples,) = _sample(lambda key: jax.random.normal(key, (_COUNT,), dtype))
        expected = jax.random.normal(jax.random.key(0), (), dtype).dtype

    assert samples.dtype == expected
    np.testing.assert_allclose([samples.mean(), samples.std()], [0, 1], atol=0.08)


@onnx_function
def _noise(key: jax.Array) -> jax.Array:
    return jax.random.normal(key, (100,)) + jax.random.uniform(key, (100,))


def test_two_calls_of_a_function_draw_different_numbers() -> None:
    first, second = _sample(_split(_noise))
    assert abs(np.corrcoef(first, second)[0, 1]) < 0.4


def test_rng_uniform_and_rng_bit_generator() -> None:
    def draw(key: jax.Array) -> tuple[jax.Array, ...]:
        state = jnp.tile(jax.random.key_data(key), 2)
        _, bits = jax.lax.rng_bit_generator(state, (_COUNT,))
        return bits, jax.lax.rng_uniform(2.0, 4.0, (_COUNT,))

    bits, uniform = _sample(draw)
    assert abs(np.mean(bits & 1) - 0.5) < 0.05
    assert abs(bits.mean() / 2**32 - 0.5) < 0.05
    assert uniform.min() >= 2 and uniform.max() <= 4
    np.testing.assert_allclose(uniform.mean(), 3, atol=0.05)


def test_the_threefry_mode_refuses_the_generator_of_xla() -> None:
    with pytest.raises(NotImplementedError, match="rng_bit_generator"):
        to_onnx(
            lambda state: jax.lax.rng_bit_generator(state, (4,)),
            [jax.ShapeDtypeStruct((4,), np.uint32)],
            prng_mode="threefry",
        )
