# jax2onnx/converter/random_seeds.py

"""Give the random operators in loops and branches seeds of their own.

Without a ``seed``, ONNX Runtime derives one from the position of a node in its graph.
Nodes at the same position in two loops then give the same numbers.
"""

from __future__ import annotations

from typing import Final

import onnx_ir as ir

from .work_types import STANDARD_DOMAINS, model_graphs

_RANDOM_OPERATORS: Final[frozenset[str]] = frozenset(
    {
        "Bernoulli",
        "Multinomial",
        "RandomNormal",
        "RandomNormalLike",
        "RandomUniform",
        "RandomUniformLike",
    }
)
# A seed is a float32 number, which holds every integer up to this one.
_SEEDS: Final[int] = 2**24
# An odd step reaches all of them before it repeats one.
_STEP: Final[int] = 10_368_889


def seed_nested_random_operators(model: ir.Model) -> None:
    """Set the ``seed`` of random operators in nested graphs, if they have none."""
    count = 0
    for graph, _ in model_graphs(model):
        for node in graph.all_nodes():
            if (
                node.graph is not graph
                and node.domain in STANDARD_DOMAINS
                and node.op_type in _RANDOM_OPERATORS
                and "seed" not in node.attributes
            ):
                count += 1
                seed = float(count * _STEP % _SEEDS)
                node.attributes["seed"] = ir.AttrFloat32("seed", seed)
