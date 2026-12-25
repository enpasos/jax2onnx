# tests/extra_tests/faithful/test_random_distributions.py

"""With ``prng_mode="threefry"``, a key gives the samples of JAX."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax

_COVARIANCE = np.array([[2.0, 0.3], [0.3, 1.0]], np.float32)
_LOGITS = np.log(np.array([[0.1, 0.6, 0.3], [0.5, 0.25, 0.25]], np.float32))

_SAMPLERS: dict[str, Callable[[jax.Array], Any]] = {
    "beta": lambda key: jax.random.beta(key, 0.7, 2.5, (6,)),
    "bernoulli": lambda key: jax.random.bernoulli(key, 0.3, (20,)),
    "binomial": lambda key: jax.random.binomial(key, 12, 0.4, (6,)),
    "categorical": lambda key: jax.random.categorical(key, _LOGITS, shape=(5, 2)),
    "categorical without replacement": lambda key: jax.random.categorical(
        key, _LOGITS, shape=(2, 2), replace=False
    ),
    "cauchy": lambda key: jax.random.cauchy(key, (6,)),
    "choice": lambda key: jax.random.choice(key, 20, (6,)),
    "choice without replacement": lambda key: jax.random.choice(
        key, jnp.arange(9.0), (5,), replace=False
    ),
    "choice with probabilities": lambda key: jax.random.choice(
        key, 3, (8,), p=np.array([0.2, 0.7, 0.1], np.float32)
    ),
    "dirichlet": lambda key: jax.random.dirichlet(key, jnp.array([0.4, 2, 5]), (3,)),
    "double_sided_maxwell": lambda key: jax.random.double_sided_maxwell(
        key, 1.0, 2.0, (6,)
    ),
    "exponential": lambda key: jax.random.exponential(key, (6,)),
    "gamma": lambda key: jax.random.gamma(key, jnp.array([0.2, 1.0, 9.0]), (4, 3)),
    "geometric": lambda key: jax.random.geometric(key, 0.2, (6,)),
    "gumbel": lambda key: jax.random.gumbel(key, (6,)),
    "laplace": lambda key: jax.random.laplace(key, (6,)),
    "loggamma": lambda key: jax.random.loggamma(key, 0.05, (6,)),
    "logistic": lambda key: jax.random.logistic(key, (6,)),
    "lognormal": lambda key: jax.random.lognormal(key, 0.5, (6,)),
    "maxwell": lambda key: jax.random.maxwell(key, (6,)),
    "multivariate_normal": lambda key: jax.random.multivariate_normal(
        key, jnp.array([1.0, -1.0]), _COVARIANCE, (4,)
    ),
    "normal": lambda key: jax.random.normal(key, (6,)),
    "pareto": lambda key: jax.random.pareto(key, 2.0, (6,)),
    "permutation": lambda key: jax.random.permutation(key, 11),
    "permutation of rows": lambda key: jax.random.permutation(
        key, jnp.arange(12.0).reshape(6, 2)
    ),
    "poisson with a small rate": lambda key: jax.random.poisson(key, 2.5, (8,)),
    "poisson with a large rate": lambda key: jax.random.poisson(key, 40.0, (8,)),
    "rademacher": lambda key: jax.random.rademacher(key, (12,)),
    "randint": lambda key: jax.random.randint(key, (9,), -5, 1000),
    "rayleigh": lambda key: jax.random.rayleigh(key, 2.0, (6,)),
    "t": lambda key: jax.random.t(key, 4.0, (6,)),
    "triangular": lambda key: jax.random.triangular(key, 0.0, 0.3, 1.0, (6,)),
    "truncated_normal": lambda key: jax.random.truncated_normal(key, -0.5, 2, (6,)),
    "uniform": lambda key: jax.random.uniform(key, (6,), minval=-2.0, maxval=3.0),
    "wald": lambda key: jax.random.wald(key, 1.5, (6,)),
    "weibull_min": lambda key: jax.random.weibull_min(key, 2.0, 1.5, (6,)),
}


# All other distributions transform the samples of these.
_BASIC = ("binomial", "gamma", "normal", "permutation", "randint", "uniform")
_BASIC += ("poisson with a small rate", "poisson with a large rate")


def _assert_samples_match(name: str, rtol: float, atol: float) -> None:
    def sample(words: jax.Array) -> Any:
        return _SAMPLERS[name](jax.random.wrap_key_data(words))

    words = np.asarray(jax.random.key_data(jax.random.key(3)))
    assert_matches_jax(sample, words, rtol=rtol, atol=atol, prng_mode="threefry")


@pytest.mark.parametrize("name", list(_SAMPLERS))
def test_samples_match_jax(name: str) -> None:
    _assert_samples_match(name, 2e-4, 1e-5)


@pytest.mark.parametrize("name", _BASIC)
def test_float64_samples_match_jax(name: str) -> None:
    with jax.enable_x64(True):
        _assert_samples_match(name, 1e-9, 1e-9)
