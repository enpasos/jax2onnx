# jax2onnx/validation/report.py

"""Write the results of a validation as JSON and as a Markdown page."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict
import json
import math
from typing import Any, Final

from jax2onnx.validation.models import TOLERANCES, Tolerance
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
    largest = max(case.results[target].largest_error for case in cases)
    return f"{largest:.0e}" if largest else "0"


def _by_model(cases: Iterable[Case]) -> dict[str, list[Case]]:
    models: dict[str, list[Case]] = {}
    for case in cases:
        models.setdefault(case.model.name, []).append(case)
    return models


def _models(report: Report) -> list[str]:
    """What the models contain. Only the dtype differs between their precisions."""
    rows = []
    for name, cases in _by_model(report.cases).items():
        shown = min(cases, key=lambda case: case.dtype != "float32")
        contents = f"{shown.model.library}: {shown.model.covers}"
        arrays = (_interface(shown.inputs), _interface(shown.outputs))
        rows.append((f"`{name}`", contents, *arrays))
    header = ["", "### Models", "", "Inputs and outputs are listed for `float32`.", ""]
    return header + _table(("Model", "Contents", "Inputs", "Outputs"), rows)


def _differences(report: Report, dtype: str) -> list[str]:
    models = _by_model(case for case in report.cases if case.dtype == dtype)
    opsets = dict.fromkeys(str(case.opset) for case in report.cases)
    targets = [_TARGET_NAMES.get(target, target) for target in report.targets]
    rows = [
        (f"`{name}`", *(_result(cases, target) for target in report.targets))
        for name, cases in models.items()
    ]
    exceptions = [
        f"- `{name}`: {_permitted(case.tolerance)} is permitted. {case.model.note}"
        for name, (case, *_) in models.items()
        if dtype in case.model.tolerances
    ]
    return [
        "",
        f"### {dtype}",
        "",
        f"Largest absolute difference from JAX. Opsets: {', '.join(opsets)}. "
        f"Permitted: {_permitted(TOLERANCES[dtype])}.",
        "",
        *_table(("Model", *targets), rows),
        *([""] if exceptions else []),
        *exceptions,
    ]


def as_markdown(report: Report) -> str:
    """The versions, the models, and a table of differences for each dtype."""
    lines = _table(("Software", "Version"), report.environment.items())
    lines += _models(report)
    for dtype in sorted({case.dtype for case in report.cases}):
        lines += _differences(report, dtype)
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
