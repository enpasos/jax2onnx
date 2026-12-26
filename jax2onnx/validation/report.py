# jax2onnx/validation/report.py

"""Write the results of a validation as JSON and as a Markdown page."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict
from itertools import groupby
import json
import math
from typing import Any, Final

from jax2onnx.validation.models import TOLERANCES, Tolerance, ValidationModel
from jax2onnx.validation.run import Array, Case, Outcome, Report

# Increased whenever a field changes its meaning or disappears.
FORMAT: Final[int] = 1
_TARGET_NAMES: Final[dict[str, str]] = {
    "cpu": "CPU",
    "node": "Node.js",
    "chromium": "Chromium",
    "firefox": "Firefox",
    "webkit": "WebKit",
}


def _outcome_as_json(outcome: Outcome) -> dict[str, Any]:
    # JSON has no numbers for an infinite error and for one of unknown size.
    known = math.isfinite(outcome.largest_error)
    return {
        "problem": outcome.problem,
        "largest_error": outcome.largest_error if known else None,
    }


def _case_as_json(case: Case) -> dict[str, Any]:
    return {
        "model": case.model.name,
        "library": case.model.library,
        "covers": case.model.covers,
        "note": case.model.note,
        "dtype": case.dtype,
        "opset": case.opset,
        "sizes": list(case.model.sizes),
        "inputs": [asdict(array) for array in case.inputs],
        "outputs": [asdict(array) for array in case.outputs],
        "tolerance": asdict(case.tolerance),
        "problem": case.problem,
        "results": {
            target: _outcome_as_json(outcome)
            for target, outcome in case.results.items()
        },
    }


def as_json(report: Report) -> str:
    content = {
        "format": FORMAT,
        "created": report.created,
        "passed": report.passed,
        "environment": dict(report.environment),
        "targets": list(report.targets),
        "cases": [_case_as_json(case) for case in report.cases],
    }
    return json.dumps(content, indent=2, allow_nan=False) + "\n"


def _row(cells: Iterable[object]) -> str:
    texts = (str(cell).replace("|", "\\|").replace("\n", " ") for cell in cells)
    return f"| {' | '.join(texts)} |"


def _table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    return [_row(header), _row("---" for _ in header), *map(_row, rows)]


def _interface(arrays: Iterable[Array]) -> str:
    return "<br>".join(
        f"`{array.name}`: {array.dtype}[{', '.join(map(str, array.shape))}]"
        for array in arrays
    )


def _description(model: ValidationModel) -> str:
    lines = [f"`{model.name}`", f"{model.library}: {model.covers}"]
    return "<br>".join(lines + ([f"*{model.note}*"] if model.note else []))


def _permitted(tolerance: Tolerance) -> str:
    return f"{tolerance.atol:g} + {tolerance.rtol:g} · |value|"


def _result(cases: Sequence[Case], target: str) -> str:
    """The largest error of all opsets, or the opsets that failed."""
    failed = [
        case
        for case in cases
        if case.problem or case.results.get(target, Outcome("missing")).problem
    ]
    if failed:
        return f"**failed** (opset {', '.join(str(case.opset) for case in failed)})"
    largest = f"{max(case.results[target].largest_error for case in cases):.0e}"
    if cases[0].dtype in cases[0].model.tolerances:
        return f"{largest} (permitted: {_permitted(cases[0].tolerance)})"
    return largest


def as_markdown(report: Report) -> str:
    """One table for each dtype with a row for each model."""
    lines = _table(
        ("Software", "Version"),
        report.environment.items(),
    )
    targets = [_TARGET_NAMES.get(target, target) for target in report.targets]
    by_dtype = sorted(report.cases, key=lambda case: case.dtype)
    for dtype, group in groupby(by_dtype, key=lambda case: case.dtype):
        cases = list(group)
        opsets = dict.fromkeys(str(case.opset) for case in cases)
        lines += [
            "",
            f"### {dtype}",
            "",
            f"Opsets {', '.join(opsets)}. Permitted difference from JAX: "
            f"{_permitted(TOLERANCES[dtype])}. The columns of the targets show the "
            "largest absolute difference.",
            "",
        ]
        rows = []
        for name in dict.fromkeys(case.model.name for case in cases):
            versions = [case for case in cases if case.model.name == name]
            rows.append(
                (
                    _description(versions[0].model),
                    _interface(versions[0].inputs),
                    _interface(versions[0].outputs),
                    *(_result(versions, target) for target in report.targets),
                )
            )
        lines += _table(("Model", "Inputs", "Outputs", *targets), rows)
    failures = [
        f"- {case.name}{', ' + target if target else ''}: {problem}"
        for case in report.cases
        for target, problem in (
            ("", case.problem),
            *((target, result.problem) for target, result in case.results.items()),
        )
        if problem
    ]
    if failures:
        lines += ["", "### Failures", "", *failures]
    return "\n".join(lines) + "\n"
