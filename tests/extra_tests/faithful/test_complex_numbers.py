# tests/extra_tests/faithful/test_complex_numbers.py

"""Complex arrays, which an exported model holds as pairs of real numbers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
from flax import linen as nn
from flax import nnx
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import onnx_function, to_onnx
from tests.extra_tests.helpers.runtime import assert_matches_jax


def _array(*shape: int, seed: int = 0, dtype: Any = np.complex64) -> np.ndarray:
    generator = np.random.default_rng(seed)
    values = generator.normal(size=shape) + 1j * generator.normal(size=shape)
    return values.astype(dtype)


# Functions are looked up when they are called, so that patches apply.
_UNARY: dict[str, Callable[[jax.Array], Any]] = {
    **{
        name: (lambda name: lambda z: getattr(jnp, name)(z))(name)
        for name in (
            "negative conjugate real imag abs angle sign exp exp2 expm1 log log1p log2 "
            "log10 sqrt square reciprocal sin cos tan sinh cosh tanh isnan isfinite "
            "sum prod mean var cumsum cumprod sort argsort any count_nonzero ravel "
            "flip trace diag tril triu zeros_like ones_like nan_to_num"
        ).split()
    },
    "rsqrt": lambda z: lax.rsqrt(z),
    "power of an integer": lambda z: z**5 + z**-2 + z**0,
    "power of a number": lambda z: z**0.3,
    "power of a complex number": lambda z: z ** (0.5 + 1j),
    "python numbers": lambda z: (2.0 * z + 1j) / 3,
    "equality": lambda z: (z == z[0], z != z[0]),
    "where": lambda z: jnp.where(z.real > 0, z, 1j),
    "concatenate": lambda z: jnp.concatenate([z, z * 1j], axis=1),
    "stack and split": lambda z: jnp.split(jnp.stack([z, -z]), 2, axis=2),
    "pad": lambda z: jnp.pad(z, 1, constant_values=2 - 1j),
    "tile and repeat": lambda z: jnp.repeat(jnp.tile(z, (2, 1)), 2, axis=0),
    "slices": lambda z: z[1:, ::2] + z[::-1][:2, 1::2],
    "indices": lambda z: z[jnp.array([0, 2]), jnp.array([1, 3])],
    "take_along_axis": lambda z: jnp.take_along_axis(z, jnp.array([[1], [0], [9]]), 1),
    "set": lambda z: z.at[1].set(1j).at[0, 0].add(1 + 1j),
    "multiply": lambda z: z.at[1].multiply(2 - 1j).at[:, 1:-1].multiply(1j),
    "multiply outside": lambda z: z.at[0, 9].multiply(2j).at[-1, -1].multiply(z[0, 0]),
    "multiply columns": lambda z: z.at[:, jnp.array([2, 0, 7])].multiply(
        z[:, :3], unique_indices=True
    ),
    "multiply in vmap": lambda z: jax.vmap(lambda row, i: row.at[i].multiply(2j))(
        z, jnp.array([1, 0, 9])
    ),
    "divide": lambda z: z.at[2, 1].divide(1 + 1j),
    "dynamic_update_slice": lambda z: lax.dynamic_update_slice(z, z[:1, :2], (1, 1)),
    "matmul": lambda z: z @ z.conj().T,
    "einsum": lambda z: jnp.einsum("ij,ij->i", z, z.conj()),
    "outer": lambda z: jnp.outer(z[0], z[1]),
    "reduce": lambda z: lax.reduce(z, 1j, lax.add, (0,)),
    "scan": lambda z: lax.scan(lambda c, y: (c * 1j + y, c), z[0], z),
    "while_loop": lambda z: lax.while_loop(
        lambda state: state[1] < 3, lambda state: (state[0] * 1j, state[1] + 1), (z, 0)
    ),
    "fori_loop": lambda z: lax.fori_loop(0, 3, lambda i, state: state + i * 1j, z),
    "cond": lambda z: lax.cond(z[0, 0].real > 0, lambda y: y * 1j, lambda y: -y, z),
    "gradient": lambda z: jax.grad(lambda y: jnp.sum(jnp.abs(y) ** 2))(z),
    "holomorphic gradient": lambda z: jax.grad(
        lambda y: jnp.sum(y**3), holomorphic=True
    )(z),
}


@pytest.mark.parametrize("name", list(_UNARY))
def test_functions_of_complex_arrays_match_jax(name: str) -> None:
    assert_matches_jax(_UNARY[name], _array(3, 4), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize(
    "name", ["abs", "sqrt", "log", "tanh", "prod", "scan", "matmul", "sort"]
)
def test_complex128_keeps_its_precision(name: str) -> None:
    with jax.enable_x64():
        assert_matches_jax(
            _UNARY[name], _array(3, 4, dtype=np.complex128), rtol=1e-13, atol=1e-13
        )


@pytest.mark.parametrize("name", ["abs", "sign", "sqrt", "log", "tanh", "square"])
def test_extreme_complex_arguments_match_jax(name: str) -> None:
    values = np.array(
        [[0, 1e25, 1e25j, -1e-25], [3e30 + 4e30j, 1e-30 - 1e-30j, -40 + 2j, 40 - 1j]],
        np.complex64,
    )
    assert_matches_jax(_UNARY[name], values, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("length", [4, 6, 7])
@pytest.mark.parametrize(
    "name", ["fft", "ifft", "rfft", "irfft", "fft2", "ifft2", "rfft2", "irfft2", "fftn"]
)
def test_fourier_transforms_match_jax(name: str, length: int) -> None:
    def transform(x: jax.Array) -> jax.Array:
        return getattr(jnp.fft, name)(x)

    values = _array(3, length, seed=1, dtype=np.complex128)
    if name.startswith("rfft"):
        values = values.real
    with jax.enable_x64():
        assert_matches_jax(transform, values, rtol=1e-13, atol=1e-13)
    single = np.float32 if name.startswith("rfft") else np.complex64
    assert_matches_jax(transform, values.astype(single), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("average", ["mean", "median"])
def test_spectral_densities_match_jax(average: str) -> None:
    x = _array(2, 32).real

    def densities(x: jax.Array) -> list[jax.Array]:
        options = {"nperseg": 8, "average": average}
        _, power = jax.scipy.signal.welch(x, **options)
        _, cross = jax.scipy.signal.csd(x, x[::-1], **options)
        return [power, cross.real, cross.imag]

    assert_matches_jax(densities, x, rtol=1e-4, atol=1e-6)


def test_products_at_positions_that_can_occur_twice_are_refused() -> None:
    def scaled(z: jax.Array, positions: jax.Array) -> jax.Array:
        return z.at[positions].multiply(1j)

    with pytest.raises(NotImplementedError, match="unique_indices=True"):
        to_onnx(scaled, [_array(3, 4), np.array([0, 0], np.int32)])


def test_real_arrays_with_two_columns_are_not_pairs() -> None:
    values = np.arange(1, 7, dtype=np.float32).reshape(3, 2)
    assert_matches_jax(lambda x: jnp.conj(x), values)
    assert_matches_jax(lambda x: jnp.vdot(x, x), values)


@onnx_function
def _rotate(z: jax.Array, angle: jax.Array) -> jax.Array:
    return z * jnp.exp(1j * angle) + jnp.sum(z)


def test_functions_and_unused_inputs_take_pairs() -> None:
    z, angle = _array(3, 4), _array(3, 4, seed=1).real
    assert_matches_jax(lambda z, a: _rotate(_rotate(z, a), a), z, angle, rtol=1e-5)
    assert_matches_jax(lambda z, a: a * 2, z, angle)
    assert_matches_jax(lambda z: z, z)


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize(
    "options",
    [{}, {"lhs_dilation": (2, 2)}, {"rhs_dilation": (1, 2)}],
    ids=["plain", "transposed", "dilated"],
)
@pytest.mark.parametrize("real", ["none", "input", "kernel"])
def test_convolutions_of_complex_arrays_match_jax(
    real: str, options: dict[str, Any], groups: int
) -> None:
    x, kernel = _array(1, 4, 5, 6), _array(4, 4 // groups, 3, 3, seed=1)
    if real == "input":
        x.imag = 0
    elif real == "kernel":
        kernel.imag = 0

    def convolve(value: jax.Array) -> jax.Array:
        return lax.conv_general_dilated(
            value,
            jnp.asarray(kernel),
            (1, 1),
            ((1, 1), (1, 1)),
            feature_group_count=groups,
            **options,
        )

    assert_matches_jax(convolve, x, rtol=2e-5, atol=2e-5)


def test_layers_with_complex_parameters_match_jax() -> None:
    z = _array(3, 4)
    types: dict[str, Any] = {"dtype": jnp.complex64, "param_dtype": jnp.complex64}
    assert_matches_jax(nnx.Linear(4, 2, **types, rngs=nnx.Rngs(0)), z, rtol=1e-5)
    dense = nn.Dense(2, **types)
    variables = dense.init(jax.random.key(0), jnp.asarray(z))
    assert_matches_jax(lambda x: dense.apply(variables, x), z, rtol=1e-5)
    linear = eqx.nn.Linear(4, 2, dtype=jnp.complex64, key=jax.random.key(0))
    assert_matches_jax(lambda x: jax.vmap(linear)(x), z, rtol=1e-5)


@pytest.mark.parametrize("batch", [2, 5])
def test_fourier_layer_accepts_a_symbolic_batch(batch: int) -> None:
    weights = jnp.asarray(_array(2, 3, 5, 3))

    def layer(x: jax.Array) -> jax.Array:
        spectrum = jnp.fft.rfft2(x, axes=(1, 2))
        kept = jnp.einsum("bxyi,xyoi->bxyo", spectrum[:, :2, :3], weights)
        modes = jnp.zeros((x.shape[0], 8, 5, 5), jnp.complex64)
        modes = modes.at[:, :2, :3].set(kept)
        return jnp.fft.irfft2(modes, s=(8, 8), axes=(1, 2))

    x = _array(batch, 8, 8, 3, seed=2).real
    assert_matches_jax(layer, x, specs=[("B", 8, 8, 3)], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("name", "function"),
    [
        ("asin", lambda z: jnp.arcsin(z)),
        ("qr", lambda z: jnp.linalg.qr(z)),
        ("reduce_max", lambda z: jnp.max(z)),
    ],
)
def test_operations_without_a_complex_form_are_refused(
    name: str, function: Callable[[jax.Array], jax.Array]
) -> None:
    with pytest.raises(NotImplementedError, match=f"{name}' for complex numbers"):
        to_onnx(function, [_array(3, 4)])
