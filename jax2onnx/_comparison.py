# jax2onnx/_comparison.py

"""Run an exported model and compare its outputs with those of a JAX function."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import math
import os
from typing import Any, Final, Literal
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx._web import WebModel, run_on_web
from jax2onnx.converter.interface_names import NEW_PREFIX, STATE_PREFIX
from jax2onnx.converter.pytree_io import flat_values
from jax2onnx.converter.state_inputs import RESERVED_METADATA_PREFIX
from jax2onnx.plugins._module_state import StateArray

Runtime = Literal["cpu", "node", "chromium", "firefox", "webkit"]

# ONNX Runtime names the other element types like NumPy.
_ELEMENT_TYPES: Final[dict[str, str]] = {
    "float": "float32",
    "double": "float64",
    "bf16": "bfloat16",
}
_NHWC_TO_NCHW: Final[tuple[int, ...]] = (0, 3, 1, 2)
_NCHW_TO_NHWC: Final[tuple[int, ...]] = (0, 2, 3, 1)


class ModelRunError(RuntimeError):
    """A runtime could not load or run the model."""


@dataclass(frozen=True)
class Comparison:
    """How far the outputs of a model are from the expected ones."""

    problem: str | None
    # The largest absolute difference of a floating-point number.
    largest_error: float


def example_arrays(inputs: Sequence[Any]) -> list[Any]:
    """Replace shapes by random arrays if all ``inputs`` are shapes."""
    if not all(
        isinstance(value, (tuple, list))
        and all(isinstance(dimension, (int, str)) for dimension in value)
        for value in inputs
    ):
        return list(inputs)
    shapes = [
        [size if isinstance(size, int) else 2 for size in shape] for shape in inputs
    ]
    return [np.asarray(np.random.rand(*shape), dtype=np.float32) for shape in shapes]


def cpu_session(path: str | os.PathLike[str], *, optimize: bool = False) -> Any:
    """Load a model for the CPU.

    Without ``optimize``, every node runs as it was exported, and every value has
    its own memory. ONNX Runtime optimizes by default.
    """
    import onnxruntime

    options = onnxruntime.SessionOptions()
    if not optimize:
        options.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        )
        options.enable_mem_pattern = False
    # Sums of several threads can differ from run to run.
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(
        os.fspath(path), options, providers=["CPUExecutionProvider"]
    )


def _key_words(value: Any) -> Any:
    """Return the ``uint32`` words that stand for a typed key in a model."""
    if jnp.issubdtype(getattr(value, "dtype", None), jax.dtypes.prng_key):
        return jax.random.key_data(value)
    return value


def session_inputs(session: Any) -> dict[str, Any]:
    """Return the dtypes of the inputs of a session by name."""
    return _element_types(session.get_inputs())


def _element_types(entries: Sequence[Any]) -> dict[str, Any]:
    names = {
        entry.name: entry.type.removeprefix("tensor(").removesuffix(")")
        for entry in entries
    }
    return {
        name: jnp.dtype(_ELEMENT_TYPES.get(element, element))
        for name, element in names.items()
    }


def _model_input(value: Any, dtype: Any) -> np.ndarray:
    array: np.ndarray = np.asarray(_key_words(value))
    if np.iscomplexobj(array):
        array = np.stack([array.real, array.imag], axis=-1)
    return array.astype(dtype, copy=False)


def model_inputs(
    inputs: Mapping[str, Any],
    values: Sequence[Any],
    parameters: Mapping[str, Any],
    inputs_as_nchw: Collection[int] = (),
) -> dict[str, np.ndarray]:
    """Convert the arguments of a JAX function to the inputs of a model.

    ``inputs`` holds the dtype of every input of the model.
    """
    positional = [
        (
            np.transpose(value, _NHWC_TO_NCHW)
            if index in inputs_as_nchw and np.ndim(value) == 4
            else value
        )
        for index, value in enumerate(values)
    ]
    names = [name for name in inputs if name not in parameters]
    if len(names) != len(positional):
        raise ValueError(
            f"The model needs a list of {len(names)} inputs ({', '.join(names)}), "
            f"but got {len(positional)}"
        )
    arguments = {**parameters, **dict(zip(names, positional))}
    return {
        name: _model_input(arguments[name], dtype) for name, dtype in inputs.items()
    }


def without_state(inputs: Mapping[str, Any], count: int) -> dict[str, Any]:
    """Leave out the ``inputs`` for the state of a model, which follow ``count`` others.

    The model has them if somebody removed the state that was stored in it.
    """
    state = {name for name in [*inputs][count:] if name.startswith(STATE_PREFIX)}
    return {name: dtype for name, dtype in inputs.items() if name not in state}


class ModelState:
    """The state of a JAX model, before and after a call, for its exported model.

    ``arguments`` are the arrays that the call received, by the names of the inputs.
    """

    def __init__(
        self,
        session: Any,
        arrays: Sequence[StateArray],
        arguments: Mapping[str, Any],
    ) -> None:
        self._arguments = arguments
        self._required = session_inputs(session)
        self._optional = _element_types(session.get_overridable_initializers())
        self._arrays: dict[str, StateArray] = {}
        inputs = {id(value): name for name, value in arguments.items()}
        paths: dict[str, StateArray] = {}
        for array in arrays:
            path, count = array.name, 0
            while path in paths:
                count += 1
                path = f"{array.name}_{count}"
            paths[path] = array
            self._arrays[f"{STATE_PREFIX}{path}"] = array
            if id(array.old) in inputs:
                self._arrays[inputs[id(array.old)]] = array
        metadata = session.get_modelmeta().custom_metadata_map
        for key, path in metadata.items():
            name = key.removeprefix(f"{RESERVED_METADATA_PREFIX}{NEW_PREFIX}")
            if name != key and path in paths:
                self._arrays.setdefault(name, paths[path])

    def inputs(self, *, replaces_defaults: bool) -> dict[str, np.ndarray]:
        """The present state as inputs of the exported model."""
        inputs = {**self._required, **(self._optional if replaces_defaults else {})}
        return {
            name: _model_input(self._arrays[name].old, dtype)
            for name, dtype in inputs.items()
            if name in self._arrays and name not in self._arguments
        }

    def unknown(self, outputs: Sequence[str]) -> list[str]:
        """The state that these ``outputs`` return, but that the JAX model does not have."""
        names = (name.removeprefix(NEW_PREFIX) for name in outputs)
        inputs = {**self._required, **self._optional}
        return [name for name in names if name in inputs and name not in self._arrays]

    def outputs(self, names: Sequence[str]) -> list[np.ndarray]:
        """The new state for those of the outputs ``names`` that return it."""
        arrays = (self._arrays.get(name.removeprefix(NEW_PREFIX)) for name in names)
        return jax_outputs([array.new for array in arrays if array is not None])


def run_model(
    path: str | os.PathLike[str],
    session: Any,
    inputs: Mapping[str, np.ndarray],
    runtime: str = "cpu",
    *,
    optimize: bool = False,
    node_command: str = "node",
    npm_directory: str | os.PathLike[str] | None = None,
) -> dict[str, np.ndarray]:
    """Run a model, whose CPU session is ``session``, in a runtime."""
    if runtime == "cpu":
        names = [entry.name for entry in session.get_outputs()]
        return dict(zip(names, session.run(None, dict(inputs)), strict=True))
    [answer] = run_on_web(
        [WebModel(path, [inputs], optimize=optimize)],
        _web_runtime(runtime),
        npm_directory=npm_directory,
        node_command=node_command,
    ).models
    if isinstance(answer, str):
        raise ModelRunError(answer)
    return answer[0]


def _web_runtime(name: str) -> str:
    """Resolve the names of Chromium, which can also be an installed browser."""
    name = name.strip().lower()
    if name in ("browser", "chrome", "chromium"):
        browser = os.getenv("JAX2ONNX_ONNXRUNTIME_WEB_BROWSER", "")
        return browser.strip().lower() or "chromium"
    return name


def _jax_argument(value: Any) -> Any:
    array = jnp.asarray(value)
    if isinstance(value, (np.ndarray, np.generic)) and array.dtype != value.dtype:
        raise ValueError(
            f"Reference input dtype {value.dtype} would be narrowed to {array.dtype}; "
            "configure JAX as for export"
        )
    return array


def jax_arguments(
    values: Sequence[Any], parameters: Mapping[str, Any]
) -> tuple[list[Any], dict[str, Any]]:
    """Convert arrays to arguments of a JAX function; flags stay Python values."""
    arrays = (np.ndarray, np.generic, list, tuple)
    return [_jax_argument(value) for value in values], {
        name: _jax_argument(value) if isinstance(value, arrays) else value
        for name, value in parameters.items()
    }


def jax_outputs(result: Any) -> list[np.ndarray]:
    """Return the arrays of ``result`` in the order of the model outputs.

    Python numbers and NumPy arrays receive the types that JAX gives them.
    """
    leaves = map(_key_words, flat_values(result))
    return [
        np.asarray(leaf if isinstance(leaf, jax.Array) else jnp.asarray(leaf))
        for leaf in leaves
    ]


def _comparable(array: np.ndarray) -> np.ndarray:
    """Widen the small floating-point types; their differences would be inexact."""
    if array.dtype.name in ("float16", "bfloat16"):
        return array.astype(np.float32)
    return array


def _largest_error(expected: np.ndarray, got: np.ndarray) -> float:
    with np.errstate(invalid="ignore", over="ignore"):
        error = np.abs(expected - got)
    same = (expected == got) | (np.isnan(expected) & np.isnan(got))
    return float(np.max(error, where=~same, initial=0.0))


def compare_outputs(
    expected: Sequence[np.ndarray],
    got: Mapping[str, np.ndarray],
    *,
    rtol: float,
    atol: float,
    outputs_as_nchw: Collection[int] = (),
    warn_about_types: bool = False,
) -> Comparison:
    """Compare the outputs of a model with the expected ones.

    With ``warn_about_types``, an output of another type is converted to the expected
    type, with a warning.
    """
    if len(expected) != len(got):
        return Comparison(
            f"Output count mismatch (expected {len(expected)}, got {len(got)})",
            math.nan,
        )
    largest = 0.0
    problem = None
    for index, (reference, name) in enumerate(zip(expected, got)):
        label = f"Output {index} ({name})"
        output = got[name]
        if index in outputs_as_nchw and output.ndim == 4:
            output = output.transpose(_NCHW_TO_NHWC)
        if np.iscomplexobj(reference) and output.shape == (*reference.shape, 2):
            output = output[..., 0] + 1j * output[..., 1]
        for kind, wanted, found in (
            ("shape", reference.shape, output.shape),
            ("type", reference.dtype, output.dtype),
        ):
            if wanted == found:
                continue
            difference = f"{label} {kind} mismatch (expected {wanted}, got {found})"
            if kind == "shape" or not warn_about_types:
                return Comparison(difference, math.nan)
            warnings.warn(
                f"{difference}. In version 1.0, allclose returns False for this.",
                FutureWarning,
                stacklevel=4,  # past allclose and its decorator
            )
            output = output.astype(wanted)
        output, reference = _comparable(output), _comparable(reference)
        if not np.issubdtype(np.result_type(reference, output), np.inexact):
            if problem is None and not np.array_equal(reference, output):
                problem = f"{label} mismatch (non-floating tensors differ)"
            continue
        error = _largest_error(reference, output)
        largest = max(largest, error) if not math.isnan(error) else error
        if problem is None and not np.allclose(
            reference, output, rtol=rtol, atol=atol, equal_nan=True
        ):
            problem = (
                f"{label} mismatch (max abs diff {error}, rtol={rtol}, atol={atol})"
            )
    return Comparison(problem, largest)
