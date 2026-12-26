# jax2onnx/converter/announcements.py

"""Announce during an export what version 1.0 will do differently."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Final

_DOCS: Final[str] = "https://enpasos.github.io/jax2onnx/user_guide"


class Change(Enum):
    """The current behavior, that of version 1.0, and a way to keep the current one."""

    BATCH_NORM = (
        "BatchNorm in training mode: the exported model uses the stored statistics, as "
        "in inference mode. From version 1.0, it normalizes with the statistics of the "
        "batch, as JAX does. To keep the current behavior, select inference mode before "
        f"the export: {_DOCS}/faithful_inference/"
    )
    DROPOUT = (
        "Active dropout: the exported model draws its own mask in each run. From version "
        "1.0, it draws the mask of JAX by default. Select inference mode before the "
        'export, or pass prng_mode="onnx" to keep the current behavior: '
        f"{_DOCS}/faithful_inference/"
    )
    ATTENTION_DROPOUT = (
        "Active dropout of nnx.dot_product_attention: the exported model leaves it out. "
        "From version 1.0, the model contains it. Pass deterministic=True to keep the "
        "current behavior."
    )
    RANDOM_NUMBERS = (
        "Random numbers: the exported model draws its own numbers and ignores the key. "
        "From version 1.0, it draws the numbers of JAX by default. Pass "
        f'prng_mode="onnx" to keep the current behavior: {_DOCS}/api/#random-numbers'
    )


_ANNOUNCED: ContextVar[dict[Change, None] | None] = ContextVar(
    "jax2onnx_announced", default=None
)


def announce(change: Change) -> None:
    """Report to the caller of the export that ``change`` concerns this model."""
    announced = _ANNOUNCED.get()
    if announced is not None:
        announced[change] = None


@contextmanager
def announcements() -> Iterator[dict[Change, None]]:
    """Collect the changes that concern an export, each one only once."""
    announced: dict[Change, None] = {}
    token = _ANNOUNCED.set(announced)
    try:
        yield announced
    finally:
        _ANNOUNCED.reset(token)
