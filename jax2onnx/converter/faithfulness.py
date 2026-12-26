# jax2onnx/converter/faithfulness.py

"""The error raised when an export would not behave like the JAX program."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final


class UnfaithfulExportError(NotImplementedError):
    """The exported model would behave differently from the JAX program.

    The export stops instead of writing a model that computes something else.
    The message names the operation, explains the difference and lists the
    choices the caller has.

    Attributes:
        operation: The JAX, Flax or Equinox operation that cannot be exported.
        difference: What the exported model would do differently.
        choices: Ways to proceed. Each one is an explicit decision of the caller.
    """

    def __init__(
        self, operation: str, difference: str, choices: Sequence[str] = ()
    ) -> None:
        self.operation = operation
        self.difference = difference
        self.choices = tuple(choices)
        super().__init__(operation, difference, self.choices)

    def __str__(self) -> str:
        text = f"{self.operation}: {self.difference}"
        if not self.choices:
            return text
        heading = "To proceed" if len(self.choices) == 1 else "To proceed, choose one"
        return "\n".join([text, f"{heading}:", *(f"  - {c}" for c in self.choices)])


_NO_PYTHON: Final[str] = "it calls a Python function, which an ONNX model cannot do."
_WITHOUT_CALLBACK: Final[tuple[str, ...]] = (
    "compute the result with JAX operations",
    "export the parts before and after the call as separate models",
)
_WITHOUT_CHECKS: Final[str] = (
    "if the call belongs to eqx.error_if, leave out these checks: set the environment "
    "variable EQX_ON_ERROR=off before you import Equinox"
)
_PYTHON_CALLBACKS: Final[Mapping[str, tuple[str, tuple[str, ...]]]] = MappingProxyType(
    {
        "pure_callback": ("jax.pure_callback", (*_WITHOUT_CALLBACK, _WITHOUT_CHECKS)),
        "io_callback": ("jax.experimental.io_callback", _WITHOUT_CALLBACK),
    }
)


def python_callback_error(primitive_name: str) -> UnfaithfulExportError | None:
    """Return the error for a primitive whose result comes from Python."""
    entry = _PYTHON_CALLBACKS.get(primitive_name)
    if entry is None:
        return None
    operation, choices = entry
    return UnfaithfulExportError(operation, _NO_PYTHON, choices)
