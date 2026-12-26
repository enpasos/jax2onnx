# scripts/check_documentation_examples.py

"""Run and type-check the Python examples of the documentation.

All examples of a page run in order in one process and an empty directory. They use
the installed jax2onnx, so the script can check a release from outside of a checkout.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap

ROOT: Path = Path(__file__).resolve().parents[1]
_BLOCK: re.Pattern[str] = re.compile(
    r"^(?P<indent> *)```python[^\n]*\n(?P<code>.*?)^(?P=indent)```", re.M | re.S
)
# How many examples of a page are no complete programs: They show a pattern with
# names that the reader has to fill in.
FRAGMENTS: dict[str, int] = {
    "README.md": 1,
    "docs/user_guide/quantized_mnist.md": 1,
}
# The example of this page shows an error.
_EXPECTED_ERRORS: dict[str, str] = {"docs/about/dependencies.md": "NOT_IMPLEMENTED"}
# Examples with this text need a library that is no dependency of jax2onnx.
_OPTIONAL: dict[str, str] = {"import lignax": "lignax", "from lignax": "lignax"}
_WEB: re.Pattern[str] = re.compile(r"allclose_onnxruntime_web|runtime=\"node\"")
# These pages need files of the reader, such as the weights of a trained policy.
_NOT_RUN: frozenset[str] = frozenset({"docs/user_guide/rl_policy_deployment.md"})

_RUNNER: str = """
import json, sys, traceback, types
# Some pages use helpers from the checkout. Only this folder of it is importable.
scripts = sys.modules["scripts"] = types.ModuleType("scripts")
scripts.__path__ = [sys.argv[2]]
page, blocks = json.load(sys.stdin)
# The examples are the main program, where jax2onnx looks for their functions.
sys.modules["__main__"] = types.ModuleType("__main__")
namespace = vars(sys.modules["__main__"])
answers = []
for line, code in blocks:
    try:
        exec(compile("\\n" * line + code, page, "exec"), namespace)
    except (NameError, SyntaxError) as error:
        answers.append(["fragment", str(error)])
    except BaseException:
        answers.append(["error", traceback.format_exc()])
    else:
        answers.append(["passed", ""])
with open(sys.argv[1], "w", encoding="utf-8") as file:
    json.dump(answers, file)
"""


@dataclass
class Page:
    path: Path
    passed: list[tuple[int, str]] = field(default_factory=list)
    fragments: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def _examples(path: Path) -> Iterator[tuple[int, str]]:
    text = path.read_text(encoding="utf-8")
    for match in _BLOCK.finditer(text):
        yield text[: match.start()].count("\n") + 1, textwrap.dedent(match["code"])


def _missing(code: str, *, web: bool) -> str | None:
    """The library that this example needs and that is not installed."""
    for text, module in _OPTIONAL.items():
        if text in code and importlib.util.find_spec(module) is None:
            return module
    return "onnxruntime-web" if _WEB.search(code) and not web else None


def run(path: Path, *, web: bool = False) -> Page:
    """Run the examples of a page."""
    page = Page(path)
    blocks = []
    for line, code in _examples(path):
        missing = _missing(code, web=web)
        if missing is None:
            blocks.append((line, code))
        else:
            page.skipped.append(f"{path}:{line}: needs {missing}")
    if not blocks:
        return page
    with tempfile.TemporaryDirectory() as directory:
        answer = Path(directory, "answer.json")
        workspace = Path(directory, "workspace")
        workspace.mkdir()
        process = subprocess.run(
            [
                *(sys.executable, "-W", "ignore", "-c", _RUNNER),
                *(str(answer), str(ROOT / "scripts")),
            ],
            input=json.dumps([str(path), blocks]),
            cwd=workspace,
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
        if not answer.exists():
            page.problems.append(f"{path}: {process.stderr}")
            return page
        answers = json.loads(answer.read_text(encoding="utf-8"))
    expected_error = _EXPECTED_ERRORS.get(path.relative_to(ROOT).as_posix())
    for (line, code), (status, message) in zip(blocks, answers, strict=True):
        if status == "passed" or (expected_error and expected_error in message):
            page.passed.append((line, code))
        elif status == "fragment" and page.skipped:
            page.skipped.append(f"{path}:{line}: needs an example that was skipped")
        elif status == "fragment":
            page.fragments.append(f"{path}:{line}: {message}")
        else:
            page.problems.append(f"{path}:{line}: {message}")
    return page


def check_types(pages: Sequence[Page]) -> str | None:
    """Return the errors that mypy finds in the examples that ran."""
    with tempfile.TemporaryDirectory() as directory:
        for page in pages:
            if page.passed:
                name = re.sub(r"\W", "_", page.path.stem)
                code = "\n".join(code for _, code in page.passed)
                Path(directory, f"example_{name}.py").write_text(code, encoding="utf-8")
        process = subprocess.run(
            [
                *(sys.executable, "-m", "mypy", "--check-untyped-defs"),
                *("--config-file", "", "--ignore-missing-imports"),
                # Examples of a page can use the same name for different things,
                # and mypy does not know the names that an example leaves out.
                *("--allow-redefinition", "--disable-error-code", "no-redef"),
                *("--disable-error-code", "name-defined"),
                # The overloads of nnx.split return a tuple of any length.
                *("--disable-error-code", "misc"),
                directory,
            ],
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
    return process.stdout + process.stderr if process.returncode else None


def main(values: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages", nargs="*", type=Path, help="all pages if omitted")
    parser.add_argument("--types", action="store_true", help="run mypy as well")
    parser.add_argument(
        "--web", action="store_true", help="also run examples with ONNX Runtime Web"
    )
    arguments = parser.parse_args(values)
    paths = arguments.pages or [ROOT / "README.md", *sorted(ROOT.glob("docs/**/*.md"))]
    pages = []
    problems = []
    for path in paths:
        name = path.resolve().relative_to(ROOT).as_posix()
        if name in _NOT_RUN:
            continue
        page = run(path.resolve(), web=arguments.web)
        if not (page.passed or page.fragments or page.problems or page.skipped):
            continue
        if "developer_guide" not in name:
            pages.append(page)
        print(f"{name}: {len(page.passed)} passed", flush=True)
        for note in page.skipped:
            print(f"  skipped, {note}")
        problems += page.problems
        if len(page.fragments) != FRAGMENTS.get(name, 0):
            expected = f"{name}: expected {FRAGMENTS.get(name, 0)} incomplete examples"
            problems.append("\n".join((expected, *page.fragments)))
    if arguments.types and (errors := check_types(pages)):
        problems.append(errors)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
