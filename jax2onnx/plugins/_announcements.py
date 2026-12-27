# jax2onnx/plugins/_announcements.py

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
        "batch, as JAX does, and the export stops if a Flax NNX model would lose the new "
        "statistics. To keep the current behavior, select inference mode before the "
        f"export: {_DOCS}/faithful_inference/"
    )
    DROPOUT = (
        "Active dropout: the exported model draws its own mask in each run. From version "
        "1.0, it draws the mask of JAX by default, and the export stops if a Flax NNX "
        "model would lose its new random state. Select inference mode before the export, "
        'or pass prng_mode="onnx" to keep the current behavior: '
        f"{_DOCS}/faithful_inference/"
    )
    ATTENTION_DROPOUT = (
        "Active dropout of nnx.dot_product_attention: the exported model leaves it out. "
        "From version 1.0, the model contains it, and the export stops if a Flax NNX "
        "model would lose its new random state. Pass deterministic=True to keep the "
        "current behavior."
    )
    FLAG = (
        "The flag 'deterministic' from input_params reaches the dropout of an attention, "
        "or a call of nnx.Dropout with rngs: the exported model keeps the value of the "
        "flag. From version 1.0, the flag becomes an input of the model, as for every "
        "other dropout layer. To keep the current behavior, leave the flag out of "
        "input_params and set it in the exported function, for example "
        "lambda x: model(x, deterministic=True)."
    )
    CONTAINER = (
        "A dictionary or list in a Flax NNX module changes while the model runs: the "
        "exported model loses the new content. From version 1.0, the export stops with "
        "an error. Return the new content as a result of the exported function, or use a "
        "copy of the module inside the function to keep the current behavior: "
        f"nnx.clone(module). See {_DOCS}/faithful_inference/#state-that-changes"
    )
    RANDOM_NUMBERS = (
        "Random numbers: the exported model draws its own numbers and ignores the key. "
        "From version 1.0, it draws the numbers of JAX by default, and the export stops "
        "if a Flax NNX model would lose its new random state. Pass "
        f'prng_mode="onnx" to keep the current behavior: {_DOCS}/api/#random-numbers'
    )


_ANNOUNCED: ContextVar[dict[Change, str | None] | None] = ContextVar(
    "jax2onnx_announced", default=None
)


def announce(change: Change, new_input: str | None = None) -> None:
    """Report to the caller of the export that ``change`` concerns this model.

    A change that only makes ``new_input`` an input of the model does not concern a model
    that has this input already.
    """
    announced = _ANNOUNCED.get()
    if announced is not None:
        announced[change] = new_input


@contextmanager
def announcements() -> Iterator[dict[Change, str | None]]:
    """Collect the changes that concern an export, each one only once."""
    announced: dict[Change, str | None] = {}
    token = _ANNOUNCED.set(announced)
    try:
        yield announced
    finally:
        _ANNOUNCED.reset(token)
