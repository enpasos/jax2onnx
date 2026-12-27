# tests/extra_tests/framework/test_validation.py

"""The validation that releases run with the installed package."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import itertools
import json
import math
from pathlib import Path
import re
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx._web import WebRuntimeError
from jax2onnx.validation import __main__ as command_line
from jax2onnx.validation import run
from jax2onnx.validation.models import MODELS, Tolerance, ValidationModel
from jax2onnx.validation.report import as_json, as_markdown
from jax2onnx.validation.run import (
    Array,
    Case,
    Outcome,
    Report,
    _interface_problem,
    validate,
)


def _model(function: Callable[..., Any], **settings: Any) -> ValidationModel:
    def build(dtype: Any) -> Any:
        return (
            function,
            [jax.ShapeDtypeStruct(("batch", 2), dtype)],
            lambda size: [np.ones((size, 2), dtype)],
        )

    return ValidationModel("example", "JAX", "An example", build, **settings)


@pytest.mark.parametrize("model", MODELS, ids=lambda model: model.name)
def test_model_equals_jax(model: ValidationModel, tmp_path: Path) -> None:
    report = validate([replace(model, dtypes=("float32",))], directory=tmp_path)

    assert report.passed, as_markdown(report)


def test_models_cover_all_libraries_and_precisions() -> None:
    assert len({model.name for model in MODELS}) == len(MODELS)
    for library in ("JAX", "Flax NNX", "Flax Linen", "Equinox"):
        dtypes = {
            dtype
            for model in MODELS
            if model.library == library
            for dtype in model.dtypes
        }
        assert dtypes == {"float16", "float32", "float64"}
    for model in MODELS:
        # An exception from the usual tolerance needs a reason.
        assert bool(model.tolerances) == bool(model.note)


def test_different_results_fail(tmp_path: Path) -> None:
    calls = itertools.count()
    # Tracing for the export adds 0, and the call for the comparison adds 1.
    report = validate([_model(lambda x: x + next(calls))], directory=tmp_path)

    [case] = report.cases
    assert not report.passed
    assert case.problem is None
    assert case.results["cpu"].problem is not None
    assert "Size 1: Output 0 (out_0) mismatch" in case.results["cpu"].problem
    assert case.results["cpu"].largest_error == 1.0
    assert "**failed** (opset 23)" in as_markdown(report)
    assert "- example, float32, opset 23, cpu: Size 1:" in as_markdown(report)


def test_failed_export_does_not_stop_other_models(tmp_path: Path) -> None:
    def callback(x: jax.Array) -> Any:
        return jax.pure_callback(np.sin, x, x, vmap_method="sequential")

    report = validate([_model(callback), _model(jnp.sin)], directory=tmp_path)

    rejected, exported = report.cases
    assert rejected.problem is not None and "pure_callback" in rejected.problem
    assert rejected.results == {}
    assert exported.passed
    assert not report.passed


def test_wrong_declared_shape_is_a_problem() -> None:
    case = Case(MODELS[0], "float32", 23)
    case.inputs = (Array("x", "float32", ("batch", 2)),)
    case.outputs = (Array("y", "float32", ("batch",)),)
    x, y = np.ones((3, 2), np.float32), np.ones(3, np.float32)

    assert _interface_problem(case, {"x": x}, {"y": y}) is None
    for outputs in (y[:2], y[:, None], y.astype(np.float64)):
        assert "'y' has the" in str(_interface_problem(case, {"x": x}, {"y": outputs}))


def _report(outcome: Outcome) -> Report:
    model = _model(
        jnp.sin, tolerances={"float32": Tolerance(rtol=0.5, atol=0.25)}, note="Why"
    )
    case = Case(model, "float32", 23)
    case.inputs = (Array("x|y", "float32", ("batch", 2)),)
    case.results["cpu"] = outcome
    return Report("2026-12-23T00:00:00+00:00", {"jax": "1.0"}, ("cpu",), (case,))


@pytest.mark.parametrize("error", [math.nan, math.inf])
def test_json_report_without_a_known_error(error: float) -> None:
    content = json.loads(as_json(_report(Outcome("Shapes differ", error))))

    assert content["format"] == 1
    assert content["passed"] is False
    [case] = content["cases"]
    assert case["results"] == {
        "cpu": {"problem": "Shapes differ", "largest_error": None}
    }
    assert case["inputs"] == [
        {"name": "x|y", "dtype": "float32", "shape": ["batch", 2]}
    ]
    assert case["tolerance"] == {"rtol": 0.5, "atol": 0.25}


def test_markdown_report_explains_an_exceptional_tolerance() -> None:
    report = _report(Outcome(None, 0.125))
    other = Case(report.cases[0].model, "float64", 23)
    other.results["cpu"] = Outcome(None, 0.0)
    text = as_markdown(replace(report, cases=(*report.cases, other)))

    models, single, double = re.split("### float..", text)
    assert "| `example` | JAX: An example | `x\\|y`: float32[batch, 2] |" in models
    assert "| `example` | 1e-01 |" in single
    assert "- `example`: 0.25 + 0.5 · |value| is permitted. Why" in single
    assert double.rstrip().endswith("| `example` | 0 |")
    assert "Failures" not in text


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert command_line.main(["--list"]) == 0
    assert "jax_mlp: JAX. Dense network" in capsys.readouterr().out

    files = [tmp_path / "report.json", tmp_path / "report.md"]
    options = ["--json", str(files[0]), "--markdown", str(files[1])]
    options += ["--models-directory", str(tmp_path / "models")]
    status = command_line.main(
        ["--model", "jax_sampling", "--opset", "21", "--opset", "23", *options]
    )

    assert status == 0
    content = json.loads(files[0].read_text(encoding="utf-8"))
    assert [case["opset"] for case in content["cases"]] == [21, 23]
    assert files[1].read_text(encoding="utf-8") in capsys.readouterr().out
    assert len(list((tmp_path / "models").glob("*.onnx"))) == 2


def test_command_line_reports_failures(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = itertools.count()
    monkeypatch.setattr(command_line, "MODELS", [_model(lambda x: x + next(calls))])
    assert command_line.main([]) == 1

    # A runtime that is not installed says nothing about the models.
    def missing(*arguments: Any, **options: Any) -> Any:
        raise WebRuntimeError("onnxruntime-web is not installed")

    monkeypatch.setattr(run, "run_on_web", missing)
    monkeypatch.setattr(command_line, "MODELS", [_model(jnp.sin)])
    assert command_line.main(["--target", "node"]) == 2
    assert "onnxruntime-web is not installed" in capsys.readouterr().err
