# scripts/_coverage_generation.py

"""Shared helpers for generated coverage documentation."""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from pathlib import Path
from typing import Final

_STATUS_MEANINGS: Final[dict[str, str]] = {
    "covered": "jax2onnx has a plugin for it.",
    "covered_indirect": "It uses the plugin of another function or primitive.",
    "composite": (
        "It is a helper, or it is built from other functions. "
        "It needs no plugin of its own."
    ),
    "non_functional": "It is a type, a constant or a setting, not a computation.",
    "missing": "There is no plugin.",
    "missing_linalg": "There is no plugin. The function is part of `jax.lax.linalg`.",
}


def coverage_page_head(
    *,
    title: str,
    reference: str,
    url: str,
    statuses: Sequence[str],
    out_of_scope: str = "",
) -> list[str]:
    """Return the lines above the snapshot of a coverage page."""

    meanings = {**_STATUS_MEANINGS, "out_of_scope": out_of_scope}
    return [
        "---",
        "hide:",
        "  - toc",
        "---",
        "",
        f"# {title}",
        "",
        f"This page compares the official [{reference} reference]({url})",
        "with the plugins of jax2onnx. A script creates it from the names in the plugins,",
        "without exporting a model. A covered function can therefore still lack support",
        "for some arguments or sizes; see [Known Limitations](known_limitations.md).",
        "Functions that were added to the reference after the last update of this page are",
        "not listed.",
        "",
        "| Status | Meaning |",
        "|:--|:--|",
        *(f"| `{status}` | {meanings[status]} |" for status in statuses),
        "",
    ]


def _with_trailing_newline(content: str) -> str:
    return content if content.endswith("\n") else content + "\n"


def _diff_preview(actual: str, expected: str, *, max_lines: int = 80) -> str:
    diff = list(
        difflib.unified_diff(
            actual.splitlines(keepends=True),
            expected.splitlines(keepends=True),
            fromfile="current",
            tofile="generated",
        )
    )
    if len(diff) <= max_lines:
        return "".join(diff)
    preview = "".join(diff[:max_lines])
    return preview + f"... diff truncated after {max_lines} lines ...\n"


def write_or_check_generated(
    path: Path,
    content: str,
    *,
    check: bool,
    label: str,
) -> None:
    """Write generated content or check whether the target is current."""

    expected = _with_trailing_newline(content)
    if not check:
        path.write_text(expected, encoding="utf-8")
        print(f"Wrote {label} to {path}")
        return

    try:
        actual = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise SystemExit(f"{label} missing: {path}") from exc

    if actual != expected:
        diff = _diff_preview(actual, expected)
        raise SystemExit(f"{label} is stale: {path}\n{diff}")

    print(f"{label} is up to date: {path}")
