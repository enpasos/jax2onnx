# jax2onnx/plugins/_undecided_sizes.py

"""Report decisions that depend on a size which is unknown at export.

An export follows one path through the program, so every decision must be right for all
sizes. JAX raises an error for ``n > 3`` if it is not. It cannot do so for ``n == 3``,
because dictionaries compare sizes, too, and answers ``False``. A size that is a
condition, as in ``if n % 2:``, counts as true like most Python objects.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import sys
from types import FrameType
from typing import Any, Final
import warnings

import numpy as np

from jax2onnx._compat.jax import InconclusiveDimensionOperation, SymbolicSize
from jax2onnx.plugins._compile_time import is_exporting
from jax2onnx.plugins._patching import restore_attribute, stored_attribute

# These packages know that a comparison can be undecided.
_AWARE: Final[frozenset[str]] = frozenset({"jax", "jaxlib", "jax2onnx"})

_equals: Final[Callable[[Any, object], bool]] = vars(SymbolicSize)["__eq__"]


def _can_be_equal(size: Any, other: object) -> bool:
    """Whether some input makes two sizes equal that are not always equal."""
    if isinstance(other, SymbolicSize):
        if other.scope is not size.scope:
            return False
    elif not isinstance(other, (int, np.integer)):
        return False
    difference = size - other
    for never_zero in (lambda: difference >= 1, lambda: difference <= -1):
        try:
            if never_zero():
                return False
        except InconclusiveDimensionOperation:
            pass
    return True


def _is_program(frame: FrameType) -> bool:
    """Whether the exported program itself runs in ``frame``."""
    package = str(frame.f_globals.get("__name__", "")).partition(".")[0]
    return package not in _AWARE and is_exporting()


def _warn(decision: str, answer: bool) -> None:
    warnings.warn(
        f"{decision} depends on a size that is unknown at export. The model uses the "
        f"answer {answer} for every size. If it can be wrong, use operations that suit "
        "every size, or name the sizes that the model accepts in the shape of the "
        'input: "2*N" stands for an even size.',
        UserWarning,
        stacklevel=3,
    )


def _reported_eq(self: Any, other: object) -> bool:
    equal = _equals(self, other)
    if not equal and _is_program(sys._getframe(1)) and _can_be_equal(self, other):
        _warn(f"The comparison {self} == {other}", False)
    return equal


def _reported_ne(self: Any, other: object) -> bool:
    equal = _equals(self, other)
    if not equal and _is_program(sys._getframe(1)) and _can_be_equal(self, other):
        _warn(f"The comparison {self} != {other}", True)
    return not equal


def _reported_bool(self: Any) -> bool:
    if is_exporting() and _can_be_equal(self, 0):
        if not _is_program(sys._getframe(1)):
            raise InconclusiveDimensionOperation(
                f"Whether '{self}' is 0 depends on a size that is unknown at export."
            )
        _warn(f"The condition {self}", True)
    return True


@contextmanager
def undecided_sizes_reported() -> Iterator[None]:
    """Warn if the program decides something by a size that is unknown at export."""
    stored = {
        name: stored_attribute(SymbolicSize, name)
        for name in ("__eq__", "__ne__", "__bool__")
    }
    setattr(SymbolicSize, "__eq__", _reported_eq)
    setattr(SymbolicSize, "__ne__", _reported_ne)
    setattr(SymbolicSize, "__bool__", _reported_bool)
    try:
        yield
    finally:
        for name, value in stored.items():
            restore_attribute(SymbolicSize, name, value)
