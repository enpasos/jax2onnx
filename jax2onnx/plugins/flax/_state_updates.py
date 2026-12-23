# jax2onnx/plugins/flax/_state_updates.py

"""Explain why a Flax NNX module that updates its own state cannot be exported."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final

from flax import nnx
from flax.errors import TraceContextError

from jax2onnx.converter.faithfulness import UnfaithfulExportError
from jax2onnx.plugins.jax.random._prng_mode import NATIVE_RANDOM_CHOICE

_INFERENCE_CHOICE: Final[str] = (
    "export inference behavior: call model.eval() before the export"
)
_FUNCTIONAL_CHOICE: Final[str] = (
    "make the changing state an input and an output of the model with nnx.split "
    "and nnx.merge, as shown in https://enpasos.github.io/jax2onnx/user_guide/"
    "faithful_inference/#state-that-changes"
)


def _describe(module: nnx.Module, root: nnx.Module) -> str:
    kind = type(module)
    prefix = "nnx." if kind.__module__.startswith("flax.nnx") else ""
    for path, node in nnx.iter_graph(root):
        if node is module and path:
            location = ".".join(str(part) for part in path)
            return f"{prefix}{kind.__name__} at '{location}'"
    return f"{prefix}{kind.__name__}"


def _explained(error: TraceContextError) -> UnfaithfulExportError:
    modules: list[nnx.Module] = []
    variable: nnx.Variable | None = None
    traceback = error.__traceback__
    while traceback is not None:
        owner = traceback.tb_frame.f_locals.get("self")
        if isinstance(owner, nnx.Module):
            modules.append(owner)
        elif isinstance(owner, nnx.Variable):
            variable = owner
        traceback = traceback.tb_next

    operation = _describe(modules[-1], modules[0]) if modules else "The function"
    if isinstance(variable, nnx.RngState):
        return UnfaithfulExportError(
            f"{operation} in training mode",
            "it takes a new random key from the model's own stream on every call. "
            "The exported model would use the same random numbers each time.",
            [_INFERENCE_CHOICE, _FUNCTIONAL_CHOICE, NATIVE_RANDOM_CHOICE],
        )
    if isinstance(variable, nnx.BatchStat):
        return UnfaithfulExportError(
            f"{operation} in training mode",
            "it normalizes with the statistics of the current batch and updates the "
            "running statistics. The exported model would lose that update.",
            [
                f"{_INFERENCE_CHOICE}, or pass use_running_average=True",
                _FUNCTIONAL_CHOICE,
            ],
        )
    kind = type(variable).__name__ if variable is not None else "Variable"
    return UnfaithfulExportError(
        operation,
        f"it assigns a new value to a {kind} of the model while it runs. The exported "
        "model would lose that value.",
        [_FUNCTIONAL_CHOICE],
    )


@contextmanager
def explain_state_updates() -> Iterator[None]:
    """Turn Flax's trace-level error into an explanation with choices."""
    try:
        yield
    except TraceContextError as error:
        raise _explained(error) from error
