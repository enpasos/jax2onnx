# tests/extra_tests/helpers/runtime.py

"""Run exported models in ONNX Runtime and compare them with JAX."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort

from jax2onnx import to_onnx


def runtime_array(value: Any) -> np.ndarray:
    """``value`` as an exported model takes and returns it."""
    if isinstance(value, jax.Array) and jnp.issubdtype(
        value.dtype, jax.dtypes.prng_key
    ):
        value = jax.random.key_data(value)
    array = np.asarray(value)
    if np.issubdtype(array.dtype, np.complexfloating):
        return np.stack((array.real, array.imag), axis=-1)
    return array


def run_onnx(
    model: onnx.ModelProto, inputs: Sequence[Any], *, optimize: bool = True
) -> list[np.ndarray]:
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 3
    if not optimize:
        level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.graph_optimization_level = level
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    names = [entry.name for entry in session.get_inputs()]
    arrays = [runtime_array(leaf) for leaf in jax.tree.leaves(list(inputs))]
    return session.run(None, dict(zip(names, arrays, strict=True)))


def assert_matches_jax(
    function: Callable[..., Any],
    *inputs: Any,
    specs: Sequence[Any] | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    **options: Any,
) -> onnx.ModelProto:
    """Export ``function`` and compare the results for ``inputs`` with JAX.

    The model must pass the full checker and return the shapes, types and values
    of JAX with and without the optimizations of ONNX Runtime. ``specs`` replaces
    the inputs of the export, for example by symbolic sizes.
    """
    arrays = jax.tree.map(jnp.asarray, list(inputs))
    expected = [runtime_array(leaf) for leaf in jax.tree.leaves(function(*arrays))]
    model = to_onnx(function, arrays if specs is None else list(specs), **options)
    onnx.checker.check_model(model, full_check=True)
    for optimize in (True, False):
        actual = run_onnx(model, inputs, optimize=optimize)
        for got, want in zip(actual, expected, strict=True):
            assert (got.dtype, got.shape) == (want.dtype, want.shape)
            if not np.issubdtype(want.dtype, np.floating):
                np.testing.assert_array_equal(got, want)
                continue
            epsilon = float(np.finfo(want.dtype).eps)
            np.testing.assert_allclose(
                got,
                want,
                rtol=64 * epsilon if rtol is None else rtol,
                atol=64 * epsilon if atol is None else atol,
            )
    return model


def model_nodes(model: onnx.ModelProto) -> Iterator[onnx.NodeProto]:
    """All nodes of a model with those of nested graphs and functions."""

    def visit(nodes: Any) -> Iterator[onnx.NodeProto]:
        for node in nodes:
            yield node
            for attribute in node.attribute:
                yield from visit(attribute.g.node)
                for graph in attribute.graphs:
                    yield from visit(graph.node)

    yield from visit(model.graph.node)
    for function in model.functions:
        yield from visit(function.node)


def op_types(model: onnx.ModelProto) -> set[str]:
    return {node.op_type for node in model_nodes(model)}
