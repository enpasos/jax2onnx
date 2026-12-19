# jax2onnx/plugins/examples/mcmc/hmc.py

"""Hamiltonian Monte Carlo written in plain JAX.

The sampler draws its randomness from a key, takes gradients of the log density
inside a ``lax.fori_loop`` leapfrog integrator, accepts or rejects with
``lax.cond`` and runs the chain with ``lax.scan``. With
``prng_mode="threefry"`` the exported model reproduces JAX's chain from the
same key.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir
from onnx_ir.traversal import RecursiveGraphIterator

from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import register_example

STEP_SIZE: float = 0.1
N_LEAPFROG: int = 10
N_SAMPLES: int = 20

LogProb = Callable[[jax.Array], jax.Array]

# Bayesian logistic regression: 50 points with 2 features, labels drawn
# with weights (1, -1). Built with NumPy so that nothing runs JAX at import.
_rng: np.random.Generator = np.random.default_rng(7)
_X: np.ndarray = _rng.normal(size=(50, 2)).astype(np.float32)
_Y: np.ndarray = (
    _rng.uniform(size=50) < 1.0 / (1.0 + np.exp(-(_X @ np.array([1.0, -1.0]))))
).astype(np.float32)


def logistic_log_prob(w: jax.Array) -> jax.Array:
    """Log posterior of the weights, up to a constant, with a N(0, 1) prior."""
    logits = jnp.asarray(_X) @ w
    y = jnp.asarray(_Y)
    lik = jnp.sum(
        y * jax.nn.log_sigmoid(logits) + (1.0 - y) * jax.nn.log_sigmoid(-logits)
    )
    return lik - 0.5 * jnp.sum(w**2)


def leapfrog(
    log_prob: LogProb, q: jax.Array, p: jax.Array, step_size: float, n_steps: int
) -> tuple[jax.Array, jax.Array]:
    """Integrate Hamilton's equations with ``n_steps`` leapfrog steps."""
    grad_log_prob = jax.grad(log_prob)
    p = p + 0.5 * step_size * grad_log_prob(q)

    def body(
        _: jax.Array, state: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        q, p = state
        q = q + step_size * p
        p = p + step_size * grad_log_prob(q)
        return q, p

    q, p = jax.lax.fori_loop(0, n_steps - 1, body, (q, p))
    q = q + step_size * p
    p = p + 0.5 * step_size * grad_log_prob(q)
    return q, p


def hmc_step(
    log_prob: LogProb, q: jax.Array, key: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """One HMC transition: draw a momentum, integrate, then accept or reject."""
    key_p, key_u = jax.random.split(key)
    p0 = jax.random.normal(key_p, q.shape, q.dtype)
    q1, p1 = leapfrog(log_prob, q, p0, STEP_SIZE, N_LEAPFROG)
    log_ratio = (log_prob(q1) - 0.5 * jnp.sum(p1**2)) - (
        log_prob(q) - 0.5 * jnp.sum(p0**2)
    )
    accept = jnp.log(jax.random.uniform(key_u, dtype=q.dtype)) < log_ratio
    q_new = jax.lax.cond(accept, lambda: q1, lambda: q)
    return q_new, accept


def hmc_chain(
    log_prob: LogProb, q0: jax.Array, key_data: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Run ``N_SAMPLES`` transitions from ``q0``; ``key_data`` is ``uint32[2]``."""
    keys = jax.random.split(jax.random.wrap_key_data(key_data), N_SAMPLES)

    def step(
        q: jax.Array, key: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        q, accept = hmc_step(log_prob, q, key)
        return q, (q, accept)

    _, (samples, accepts) = jax.lax.scan(step, q0, keys)
    return samples, accepts


def logistic_hmc_step(q: jax.Array, key_data: jax.Array) -> tuple[jax.Array, jax.Array]:
    return hmc_step(logistic_log_prob, q, jax.random.wrap_key_data(key_data))


def logistic_hmc_chain(key_data: jax.Array) -> tuple[jax.Array, jax.Array]:
    return hmc_chain(logistic_log_prob, jnp.zeros(2, jnp.float32), key_data)


# ONNX operators that draw random numbers without a key.
_ONNX_RANDOM_OPS: frozenset[str] = frozenset(
    {
        "Bernoulli",
        "Multinomial",
        "RandomNormal",
        "RandomNormalLike",
        "RandomUniform",
        "RandomUniformLike",
    }
)


def _expect_keyed_graph(patterns: list[str]) -> Callable[[Any], bool]:
    """Match ``patterns`` and reject ONNX random operators in every graph.

    ``expect_graph`` searches only the top graph, but the chain testcases draw
    their samples inside the body of the scan's ``Loop``, so the random
    operators are looked for in ``Loop`` and ``If`` bodies and functions too.
    """
    check_structure = EG(patterns)

    def check(model: Any) -> bool:
        ir_model = (
            model if isinstance(model, ir.Model) else ir.serde.deserialize_model(model)
        )
        graphs: list[ir.Graph | ir.Function] = [
            ir_model.graph,
            *ir_model.functions.values(),
        ]
        found = sorted(
            {
                node.op_type
                for graph in graphs
                for node in RecursiveGraphIterator(graph)
                if node.op_type in _ONNX_RANDOM_OPS
            }
        )
        if found:
            raise AssertionError(f"ONNX random operators in the graph: {found}")
        return bool(check_structure(model))

    return check


register_example(
    component="HmcLogisticRegression",
    description=(
        "Hamiltonian Monte Carlo for Bayesian logistic regression: "
        "jax.grad in a fori_loop leapfrog, lax.cond accept, lax.scan chain, "
        'keys reproduced with prng_mode="threefry".'
    ),
    since="0.21.0",
    context="examples.mcmc",
    children=["jax.random.split", "jax.random.normal", "jax.random.uniform"],
    testcases=[
        {
            "testcase": "hmc_logistic_step",
            "callable": logistic_hmc_step,
            "input_values": [
                np.array([0.3, -0.2], dtype=np.float32),
                np.array([0, 3], dtype=np.uint32),
            ],
            "prng_mode": "threefry",
            "expected_output_shapes": [(2,), ()],
            "expected_output_dtypes": [np.dtype(np.float32), np.dtype(np.bool_)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": _expect_keyed_graph(["Loop", "If"]),
        },
        {
            "testcase": "hmc_logistic_chain",
            "callable": logistic_hmc_chain,
            "input_values": [np.array([0, 3], dtype=np.uint32)],
            "prng_mode": "threefry",
            # The export declares the stacked outputs of every lax.scan with a
            # symbolic length; ONNX Runtime returns N_SAMPLES rows.
            "expected_output_shapes": [
                ("JAX2ONNX_DYNAMIC_DIM_SENTINEL", 2),
                ("JAX2ONNX_DYNAMIC_DIM_SENTINEL",),
            ],
            "expected_output_dtypes": [np.dtype(np.float32), np.dtype(np.bool_)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": _expect_keyed_graph(["Loop"]),
        },
    ],
)

# AR(1) series y_t = 0.8 y_{t-1} + 0.5 e_t with 30 steps, built with NumPy.
_e: np.ndarray = np.random.default_rng(11).normal(size=30)
_AR_Y: np.ndarray = np.zeros(30, dtype=np.float32)
for _t in range(1, 30):
    _AR_Y[_t] = 0.8 * _AR_Y[_t - 1] + 0.5 * _e[_t]


def ar1_log_prob(theta: jax.Array) -> jax.Array:
    """Log posterior of ``(phi, log_sigma)`` for an AR(1) model.

    The likelihood is accumulated with ``lax.scan``, so ``jax.grad`` of this
    density exports a reverse scan inside the leapfrog ``fori_loop``.
    """
    phi, log_sigma = theta[0], theta[1]
    y = jnp.asarray(_AR_Y)

    def step(
        total: jax.Array, pair: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, None]:
        prev, cur = pair
        z = (cur - phi * prev) * jnp.exp(-log_sigma)
        return total - 0.5 * z**2 - log_sigma, None

    log_lik, _ = jax.lax.scan(step, jnp.zeros((), theta.dtype), (y[:-1], y[1:]))
    return log_lik - 0.5 * jnp.sum(theta**2)


def ar1_hmc_step(q: jax.Array, key_data: jax.Array) -> tuple[jax.Array, jax.Array]:
    return hmc_step(ar1_log_prob, q, jax.random.wrap_key_data(key_data))


def ar1_hmc_chain(key_data: jax.Array) -> tuple[jax.Array, jax.Array]:
    return hmc_chain(ar1_log_prob, jnp.array([0.5, -0.5], jnp.float32), key_data)


register_example(
    component="HmcAutoregressive",
    description=(
        "Hamiltonian Monte Carlo for an AR(1) model whose likelihood is a "
        "lax.scan, so the leapfrog gradient exports a reverse scan."
    ),
    since="0.21.0",
    context="examples.mcmc",
    children=["jax.lax.scan", "jax.random.normal", "jax.random.uniform"],
    testcases=[
        {
            "testcase": "hmc_ar1_step",
            "callable": ar1_hmc_step,
            "input_values": [
                np.array([0.5, -0.5], dtype=np.float32),
                np.array([0, 5], dtype=np.uint32),
            ],
            "prng_mode": "threefry",
            "expected_output_shapes": [(2,), ()],
            "expected_output_dtypes": [np.dtype(np.float32), np.dtype(np.bool_)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": _expect_keyed_graph(["Loop", "If"]),
        },
        {
            "testcase": "hmc_ar1_chain",
            "callable": ar1_hmc_chain,
            "input_values": [np.array([0, 5], dtype=np.uint32)],
            "prng_mode": "threefry",
            "expected_output_shapes": [
                ("JAX2ONNX_DYNAMIC_DIM_SENTINEL", 2),
                ("JAX2ONNX_DYNAMIC_DIM_SENTINEL",),
            ],
            "expected_output_dtypes": [np.dtype(np.float32), np.dtype(np.bool_)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": _expect_keyed_graph(["Loop"]),
        },
    ],
)
