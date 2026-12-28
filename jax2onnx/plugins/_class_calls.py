# jax2onnx/plugins/_class_calls.py

"""Find the method ``__call__`` that a class with ``@onnx_function`` had before."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

# Attribute of a function that replaces the ``__call__`` of a decorated class: the
# function itself, and the method that it replaces, or None for an inherited one.
# Functions that wrap the replacement receive a copy of the attribute.
_REPLACED: Final[str] = "__j2o_replaced_call__"


def mark_replacement(function: Callable[..., Any], method: Any) -> None:
    """Remember what ``function`` replaces: a method, or None for an inherited one."""
    setattr(function, _REPLACED, (function, method))


def is_replacement(stored: Any) -> bool:
    """Whether a decorated class stores ``stored`` in place of its method."""
    marks = getattr(stored, "__dict__", {}).get(_REPLACED)
    return marks is not None and marks[0] is stored


def stored_call(kind: type) -> Any:
    """What ``kind`` or its nearest base class stores as ``__call__``, or None.

    The attribute of the class itself would be the method that creates its objects.
    """
    stored = (vars(base).get("__call__") for base in kind.__mro__)
    return next((call for call in stored if call is not None), None)


def own_call(kind: type) -> Any:
    """What ``kind`` itself defines as its ``__call__``, or None."""
    stored = vars(kind).get("__call__")
    return getattr(stored, _REPLACED)[1] if is_replacement(stored) else stored


def inherited_call(kind: type, instance: object) -> Any:
    """What ``super(kind, instance)`` finds as ``__call__``.

    If another decorated class defines it, this is its method without the replacement.
    So the call is only one ONNX function.
    """
    kinds = type(instance).__mro__
    if kind not in kinds:  # The program calls the method of the class itself.
        kinds = kind.__mro__
    for base in kinds[kinds.index(kind) + 1 :]:
        if (call := own_call(base)) is not None:
            return call
    raise TypeError(f"{type(instance).__name__!r} object is not callable")


def bound_method(stored: Any, instance: object) -> Any:
    """The method of ``instance`` for what its class stores: a function, a static
    method or any other object that can be called."""
    bind = getattr(type(stored), "__get__", None)
    return stored if bind is None else bind(stored, instance, type(instance))
