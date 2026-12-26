# scripts/check_jax_examples.py

"""Export the examples in the docstrings of JAX and compare the results with JAX.

The docstrings are an independent measure of what jax2onnx covers: their authors did
not have an export in mind. Each expression that computes arrays is one example. The
arrays that it reads become the inputs of the model.

``KNOWN`` lists the functions whose examples are expected to differ. The script fails
if another example does.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from collections.abc import Callable, Iterator
import contextlib
import doctest
import importlib
import io
import logging
import tempfile
from types import ModuleType
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort

from jax2onnx import to_onnx

MODULES: tuple[str, ...] = (
    "jax",
    "jax.image",
    "jax.lax",
    "jax.nn",
    "jax.nn.initializers",
    "jax.numpy",
    "jax.numpy.fft",
    "jax.numpy.linalg",
    "jax.ops",
    "jax.random",
    "jax.scipy.fft",
    "jax.scipy.integrate",
    "jax.scipy.interpolate",
    "jax.scipy.linalg",
    "jax.scipy.ndimage",
    "jax.scipy.signal",
    "jax.scipy.special",
    "jax.scipy.stats",
)

_CALLBACK = "calls a Python function"
_FILE = "reads a file"
_EIGENVALUES = "needs the eigenvalues of a general or a complex matrix"
_SIGN = "singular vectors and eigenvectors can have another sign"
KNOWN: dict[str, str] = {
    "jax.pure_callback": _CALLBACK,
    "jax.nn.scaled_dot_general": "uses 8-bit floating-point numbers",
    "jax.nn.scaled_matmul": "uses 8-bit floating-point numbers",
    "jax.numpy.fft.hfft": "compares two results that differ by rounding",
    "jax.numpy.linalg.eig": _EIGENVALUES,
    "jax.numpy.linalg.eigh": _EIGENVALUES,
    "jax.numpy.linalg.eigvalsh": _EIGENVALUES,
    "jax.numpy.linalg.svd": _SIGN,
    "jax.numpy.load": _FILE,
    "jax.numpy.nanargmax": "takes argmax of NaN",
    "jax.numpy.poly": _EIGENVALUES,
    "jax.numpy.save": _FILE,
    "jax.numpy.signbit": "reads the sign of NaN",
    "jax.numpy.take": "reads outside of the array",
    "jax.scipy.linalg.eigh": _SIGN,
    "jax.scipy.linalg.funm": _EIGENVALUES,
    "jax.scipy.linalg.qr_multiply": "needs the Householder vectors of qr",
    "jax.scipy.linalg.rsf2csf": _EIGENVALUES,
    "jax.scipy.linalg.schur": _EIGENVALUES,
    "jax.scipy.linalg.solve_sylvester": _EIGENVALUES,
    "jax.scipy.linalg.sqrtm": _EIGENVALUES,
    "jax.scipy.linalg.svd": _SIGN,
}


def documented_functions() -> Iterator[tuple[str, str]]:
    """The names and docstrings of all functions with examples."""
    seen: set[str] = set()
    modules = [(name, importlib.import_module(name)) for name in MODULES]
    distributions = vars(importlib.import_module("jax.scipy.stats"))
    modules += [
        (f"jax.scipy.stats.{name}", value)
        for name, value in sorted(distributions.items())
        if isinstance(value, ModuleType)
    ]
    for module_name, module in modules:
        for name in sorted(vars(module)):
            value = getattr(module, name)
            text = getattr(value, "__doc__", None)
            if name.startswith("_") or not callable(value) or not isinstance(text, str):
                continue
            if ">>>" in text and text not in seen:
                seen.add(text)
                yield f"{module_name}.{name}", text


def _is_array(value: Any) -> bool:
    return isinstance(value, (jax.Array, np.ndarray)) and not isinstance(
        value, jax.core.Tracer
    )


def _is_key(value: Any) -> bool:
    return isinstance(value, jax.Array) and jnp.issubdtype(
        value.dtype, jax.dtypes.prng_key
    )


def _runtime_array(value: Any) -> np.ndarray:
    """``value`` as an exported model takes and returns it."""
    array = np.asarray(jax.random.key_data(value) if _is_key(value) else value)
    if np.iscomplexobj(array):
        return np.stack((array.real, array.imag), axis=-1)
    return array


def _difference(actual: list[np.ndarray], expected: list[np.ndarray]) -> str | None:
    for got, want in zip(actual, expected, strict=True):
        if (got.dtype, got.shape) != (want.dtype, want.shape):
            return f"{got.dtype}{got.shape} instead of {want.dtype}{want.shape}"
        if not jnp.issubdtype(want.dtype, jnp.floating):
            equal = np.array_equal(got, want)
        else:
            tolerance = 200 * float(jnp.finfo(want.dtype).eps)
            got, want = got.astype(np.float64), want.astype(np.float64)
            finite = np.abs(want[np.isfinite(want)])
            largest = float(finite.max()) if finite.size else 0.0
            equal = np.allclose(
                got, want, rtol=0, atol=tolerance * max(largest, 1.0), equal_nan=True
            )
        if not equal:
            return f"{got.ravel()[:4]} instead of {want.ravel()[:4]}"
    return None


class Example:
    """An expression with the names that its docstring has defined before."""

    def __init__(self, expression: ast.expr, names: dict[str, Any]) -> None:
        self.names = names
        self.code = compile(ast.Expression(expression), "docstring", "eval")
        self.inputs = sorted(
            {
                node.id
                for node in ast.walk(expression)
                if isinstance(node, ast.Name)
                and _is_array(names.get(node.id))
                and not _is_key(names[node.id])
            }
        )
        # Some arguments must be known, for example the size of a result.
        while self.inputs and not self._is_traceable():
            self.inputs.pop()

    def function(self) -> Callable[..., Any]:
        def evaluate(*arrays: jax.Array) -> Any:
            return eval(self.code, {**self.names, **dict(zip(self.inputs, arrays))})

        return evaluate

    def arrays(self) -> list[jax.Array]:
        return [jnp.asarray(self.names[name]) for name in self.inputs]

    def _is_traceable(self) -> bool:
        try:
            jax.eval_shape(self.function(), *self.arrays())
        except Exception:
            return False
        return True

    def results(self) -> list[Any]:
        """The arrays that JAX computes."""
        with contextlib.redirect_stdout(io.StringIO()):
            return jax.tree.leaves(jax.jit(self.function())(*self.arrays()))

    def problem(self, opset: int, expected: list[Any]) -> str | None:
        """Export the example. Return how it fails or differs from ``expected``."""
        arrays = self.arrays()
        options = ort.SessionOptions()
        options.log_severity_level = 4
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                model = to_onnx(
                    self.function(), arrays, opset=opset, prng_mode="threefry"
                )
            session = ort.InferenceSession(
                model.SerializeToString(), options, providers=["CPUExecutionProvider"]
            )
            feeds = {
                entry.name: _runtime_array(array)
                for entry, array in zip(session.get_inputs(), arrays, strict=True)
            }
            actual = session.run(None, feeds)
        except Exception as error:
            return f"{type(error).__name__}: {' '.join(str(error).split())}"
        return _difference(actual, [_runtime_array(value) for value in expected])


def _is_computation(expression: ast.expr) -> bool:
    if isinstance(expression, ast.Call):
        return ast.unparse(expression.func) not in ("jnp.array", "jnp.asarray")
    return isinstance(
        expression, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.Subscript, ast.Attribute)
    )


def examples(text: str) -> Iterator[tuple[str, Example, list[Any]]]:
    """The computations of a docstring that JAX can compile, with their results."""
    names: dict[str, Any] = {"jax": jax, "jnp": jnp, "lax": jax.lax, "np": np}
    names["__name__"] = "docstring"
    for part in doctest.DocTestParser().get_examples(text):
        try:
            tree = ast.parse(part.source)
            before = dict(names)
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(tree, "docstring", "exec"), names)
        except Exception:
            # Many docstrings show an error, and some need other libraries.
            continue
        statement = tree.body[-1] if len(tree.body) == 1 else None
        if not isinstance(statement, (ast.Expr, ast.Assign)) or statement.value is None:
            continue
        expression = statement.value
        if not _is_computation(expression):
            continue
        try:
            example = Example(expression, before)
            leaves, again = example.results(), example.results()
        except Exception:
            continue
        # NumPy generators give new numbers each time.
        arrays = [_runtime_array(leaf) for leaf in leaves if _is_array(leaf)]
        repeated = [_runtime_array(leaf) for leaf in again if _is_array(leaf)]
        if leaves and len(arrays) == len(leaves) and not _difference(arrays, repeated):
            yield " ".join(part.source.split()), example, leaves


def check(functions: list[tuple[str, str]], opset: int) -> Counter[str]:
    """Export the examples of ``functions``, print the problems and count the results."""
    counts: Counter[str] = Counter()
    for name, text in functions:
        for source, example, expected in examples(text):
            problem = example.problem(opset, expected)
            if problem is None:
                counts["agree with JAX"] += 1
                continue
            known = KNOWN.get(name)
            counts["differ as expected" if known else "differ"] += 1
            print(f"{'known ' if known else ''}{name}: {source[:120]}")
            print(f"    {known or problem[:300]}")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opset", type=int, default=23)
    parser.add_argument("--only", default="", help="part of the name of a function")
    parser.add_argument(
        "--part", default="0/1", help="check every n-th function, for example 0/3"
    )
    arguments = parser.parse_args()
    index, parts = (int(number) for number in arguments.part.split("/"))
    logging.disable(logging.WARNING)

    functions = [f for f in documented_functions() if arguments.only in f[0]]
    # Some examples write files.
    with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
        counts = check(functions[index::parts], arguments.opset)
    total = sum(counts.values())
    print(f"{total} examples: " + ", ".join(f"{n} {k}" for k, n in counts.items()))
    return 1 if counts["differ"] or not total else 0


if __name__ == "__main__":
    raise SystemExit(main())
