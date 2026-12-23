# jax2onnx/validation/__main__.py

"""Export representative models, run them and compare the results with JAX."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys
import tempfile

from jax2onnx._web import WebRuntimeError
from jax2onnx.validation.models import MODELS
from jax2onnx.validation.report import as_json, as_markdown
from jax2onnx.validation.run import TARGETS, validate


def _arguments(values: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m jax2onnx.validation", description=__doc__
    )
    parser.add_argument(
        "--model",
        action="append",
        choices=[model.name for model in MODELS],
        metavar="NAME",
        help="validate only this model (can be repeated)",
    )
    parser.add_argument(
        "--list", action="store_true", help="show the names of the models and exit"
    )
    parser.add_argument(
        "--target",
        action="append",
        choices=TARGETS,
        help="where the models run (can be repeated); cpu if omitted",
    )
    parser.add_argument(
        "--opset",
        action="append",
        type=int,
        help="ONNX opset of the exports (can be repeated); 23 if omitted",
    )
    parser.add_argument(
        "--npm-directory",
        type=Path,
        metavar="DIRECTORY",
        help="where onnxruntime-web and playwright are installed; "
        "the working directory if omitted",
    )
    parser.add_argument(
        "--models-directory",
        type=Path,
        metavar="DIRECTORY",
        help="keep the exported models here",
    )
    parser.add_argument("--json", type=Path, metavar="FILE", help="write a JSON report")
    parser.add_argument(
        "--markdown", type=Path, metavar="FILE", help="write a Markdown report"
    )
    return parser.parse_args(values)


def main(values: Sequence[str] | None = None) -> int:
    arguments = _arguments(values)
    models = [
        model
        for model in MODELS
        if arguments.model is None or model.name in arguments.model
    ]
    if arguments.list:
        for model in models:
            print(f"{model.name}: {model.library}. {model.covers}")
        return 0
    with tempfile.TemporaryDirectory() as temporary:
        directory = arguments.models_directory or Path(temporary)
        directory.mkdir(parents=True, exist_ok=True)
        try:
            report = validate(
                models,
                directory=directory,
                targets=tuple(dict.fromkeys(arguments.target or ("cpu",))),
                opsets=tuple(dict.fromkeys(arguments.opset or (23,))),
                npm_directory=arguments.npm_directory,
                progress=lambda message: print(message, file=sys.stderr, flush=True),
            )
        except WebRuntimeError as error:
            print(error, file=sys.stderr)
            return 2
    if arguments.json is not None:
        arguments.json.write_text(as_json(report), encoding="utf-8")
    text = as_markdown(report)
    if arguments.markdown is not None:
        arguments.markdown.write_text(text, encoding="utf-8")
    print(text)
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
