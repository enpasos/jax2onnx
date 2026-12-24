# jax2onnx/validation/run.py

"""Export the validation models, run them and compare the results with JAX."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
import itertools
import os
from pathlib import Path
import platform
from typing import Any, Final

import jax
import numpy as np
import onnx

from jax2onnx._comparison import (
    compare_outputs,
    cpu_session,
    jax_arguments,
    jax_outputs,
    model_inputs,
)
from jax2onnx._version import package_version, source_tree_version
from jax2onnx._web import WebModel, run_on_web
from jax2onnx.converter.pytree_io import CallArguments
from jax2onnx.user_interface import to_onnx
from jax2onnx.validation.models import TOLERANCES, Tolerance, ValidationModel

TARGETS: Final[tuple[str, ...]] = ("cpu", "node", "chromium", "firefox", "webkit")
_PACKAGES: Final[tuple[str, ...]] = (
    "jax",
    "flax",
    "equinox",
    "numpy",
    "onnx",
    "onnx-ir",
    "onnxruntime",
)


@dataclass(frozen=True)
class Array:
    """An input or an output of an exported model."""

    name: str
    dtype: str
    shape: tuple[int | str, ...]


@dataclass(frozen=True)
class Outcome:
    """The result of all runs of an exported model on one target."""

    problem: str | None = None
    # The largest absolute difference from JAX.
    largest_error: float = 0.0


@dataclass
class Case:
    """One export of a model and its results."""

    model: ValidationModel
    dtype: str
    opset: int
    inputs: tuple[Array, ...] = ()
    outputs: tuple[Array, ...] = ()
    # Why the export failed or is no valid ONNX model.
    problem: str | None = None
    results: dict[str, Outcome] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.model.name}, {self.dtype}, opset {self.opset}"

    @property
    def tolerance(self) -> Tolerance:
        return self.model.tolerances.get(self.dtype, TOLERANCES[self.dtype])

    @property
    def passed(self) -> bool:
        outcomes = self.results.values()
        return self.problem is None and all(not outcome.problem for outcome in outcomes)


@dataclass(frozen=True)
class Report:
    created: str
    environment: Mapping[str, str]
    targets: tuple[str, ...]
    cases: tuple[Case, ...]

    @property
    def passed(self) -> bool:
        return all(case.passed for case in self.cases)


@dataclass(frozen=True)
class _Export:
    """A model file with the inputs and the expected outputs of its runs."""

    case: Case
    path: Path
    feeds: list[dict[str, np.ndarray]]
    expected: list[list[np.ndarray]]


def _array(value: onnx.ValueInfoProto) -> Array:
    tensor = value.type.tensor_type
    dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type)
    return Array(
        value.name,
        np.dtype(dtype).name,
        tuple(size.dim_param or size.dim_value for size in tensor.shape.dim),
    )


def _export(case: Case, directory: Path) -> _Export:
    path = directory / f"{case.model.name}_{case.dtype}_opset{case.opset}.onnx"
    dtype = np.dtype(case.dtype)
    function, inputs, arguments_of_size = case.model.build(dtype)
    to_onnx(
        function,
        inputs,
        model_name=case.model.name,
        opset=case.opset,
        return_mode="file",
        output_path=str(path),
        # One file without external data runs on every target.
        export_mode="web",
        **case.model.options,
    )
    onnx.checker.check_model(str(path), full_check=True)
    graph = onnx.load(path).graph
    case.inputs = tuple(_array(value) for value in graph.input)
    case.outputs = tuple(_array(value) for value in graph.output)

    types = {array.name: np.dtype(array.dtype) for array in case.inputs}
    feeds, expected = [], []
    for size in case.model.sizes:
        arguments = CallArguments(arguments_of_size(size))
        feeds.append(model_inputs(types, arguments.leaves, {}))
        values, _ = jax_arguments(arguments.leaves, {})
        expected.append(jax_outputs(function(*arguments.assemble(values))))
    return _Export(case, path, feeds, expected)


def _interface_problem(
    case: Case, inputs: Mapping[str, np.ndarray], outputs: Mapping[str, np.ndarray]
) -> str | None:
    """Compare the arrays of a run with the types and shapes of the model."""
    sizes: dict[str, int] = {}
    entries = [(array, inputs[array.name]) for array in case.inputs]
    entries += [(array, outputs[array.name]) for array in case.outputs]
    for array, value in entries:
        if value.dtype.name != array.dtype:
            return f"'{array.name}' has the type {value.dtype}, not {array.dtype}"
        declared = tuple(
            sizes.setdefault(size, actual) if isinstance(size, str) else size
            for size, actual in zip(array.shape, value.shape)
        )
        if declared != value.shape or len(array.shape) != value.ndim:
            return f"'{array.name}' has the shape {value.shape}, not {array.shape}"
    return None


def _compare(export: _Export, outputs: Iterable[Mapping[str, np.ndarray]]) -> Outcome:
    case = export.case
    largest = 0.0
    for size, feeds, expected, got in zip(
        case.model.sizes, export.feeds, export.expected, outputs, strict=True
    ):
        comparison = compare_outputs(
            expected, got, rtol=case.tolerance.rtol, atol=case.tolerance.atol
        )
        largest = max(largest, comparison.largest_error)
        problem = _interface_problem(case, feeds, got) or comparison.problem
        for name, array in zip(got, expected):
            if problem is None and got[name].dtype != array.dtype:
                problem = f"'{name}' has the type {got[name].dtype}, not {array.dtype}"
        if problem:
            return Outcome(f"Size {size}: {problem}", largest)
    return Outcome(None, largest)


def _run_on_cpu(export: _Export) -> Outcome:
    outcome = Outcome()
    for optimize in (True, False):
        session = cpu_session(export.path, optimize=optimize)
        names = [entry.name for entry in session.get_outputs()]
        outputs = [dict(zip(names, session.run(None, feeds))) for feeds in export.feeds]
        result = _compare(export, outputs)
        if result.problem:
            return result
        outcome = Outcome(None, max(outcome.largest_error, result.largest_error))
    return outcome


def _own_version() -> str:
    """Return the version of jax2onnx and whether its files are a source tree."""
    source = " (source tree)" if source_tree_version() else ""
    return f"{package_version()}{source}"


def _summary(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def validate(
    models: Sequence[ValidationModel],
    *,
    directory: Path,
    targets: Sequence[str] = ("cpu",),
    opsets: Sequence[int] = (23,),
    npm_directory: str | os.PathLike[str] | None = None,
    progress: Any = lambda message: None,
) -> Report:
    """Validate ``models`` in all their precisions with every opset.

    The model files stay in ``directory``. A failure of a model does not stop the
    others, but an error of a web runtime itself is raised.
    """
    environment = {
        "Python": platform.python_version(),
        "Platform": f"{platform.system()} {platform.machine()}",
        "jax2onnx": _own_version(),
        **{name: metadata.version(name) for name in _PACKAGES},
    }
    for target in targets:
        if target != "cpu":  # a missing browser shows up before the exports
            environment |= run_on_web([], target, npm_directory=npm_directory).versions
    cases = [
        Case(model, dtype, opset)
        for model, opset in itertools.product(models, opsets)
        for dtype in model.dtypes
    ]
    exports = []
    for case in cases:
        progress(f"{case.name}: export")
        with jax.enable_x64(case.dtype == "float64"):
            try:
                exports.append(_export(case, directory))
            except Exception as error:
                case.problem = _summary(error)
    for target in targets:
        progress(f"Running {len(exports)} models: {target}")
        if target == "cpu":
            for export in exports:
                try:
                    export.case.results[target] = _run_on_cpu(export)
                except Exception as error:
                    export.case.results[target] = Outcome(_summary(error))
            continue
        answers = run_on_web(
            [WebModel(export.path, export.feeds, optimize=True) for export in exports],
            target,
            npm_directory=npm_directory,
        )
        for export, answer in zip(exports, answers.models, strict=True):
            export.case.results[target] = (
                Outcome(answer) if isinstance(answer, str) else _compare(export, answer)
            )
    return Report(
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        environment=environment,
        targets=tuple(targets),
        cases=tuple(cases),
    )
