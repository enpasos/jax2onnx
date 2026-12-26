# jax2onnx/plugins/jax/random/_prng_mode.py

"""Export-wide choice of how ``jax.random`` is lowered.

``"threefry"`` (default) lowers JAX's own Threefry-2x32 PRNG to integer ONNX
operators, so the exported model reproduces ``jax.random`` for a given key.
``"onnx"`` uses ONNX ``Random*`` operators, which ignore the key: the model draws
from the same distributions, but it does not return JAX's numbers.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final, Iterator, Literal, cast

PrngMode = Literal["onnx", "threefry"]
DEFAULT_PRNG_MODE: Final[PrngMode] = "threefry"
_NATIVE_RANDOM_CHOICE: Final[str] = (
    'pass prng_mode="onnx" to sample with ONNX random operators, which ignore the key'
)
VALID_PRNG_MODES: Final[frozenset[str]] = frozenset({"onnx", "threefry"})

_PRNG_MODE: Final[ContextVar[PrngMode]] = ContextVar(
    "jax2onnx_prng_mode", default=DEFAULT_PRNG_MODE
)


def normalize_prng_mode(value: str) -> PrngMode:
    mode = value.lower().strip()
    if mode not in VALID_PRNG_MODES:
        raise ValueError(
            f"Unsupported prng_mode '{value}'. Expected one of: "
            f"{sorted(VALID_PRNG_MODES)}"
        )
    return cast(PrngMode, mode)


def current_prng_mode() -> PrngMode:
    return _PRNG_MODE.get()


def threefry_enabled() -> bool:
    return _PRNG_MODE.get() == "threefry"


def random_choices(*choices: str) -> list[str]:
    """Ways to proceed after an error: ``choices``, and the other ``prng_mode``."""
    return [*choices, _NATIVE_RANDOM_CHOICE] if threefry_enabled() else [*choices]


@contextmanager
def prng_mode_scope(mode: PrngMode) -> Iterator[None]:
    token = _PRNG_MODE.set(mode)
    try:
        yield
    finally:
        _PRNG_MODE.reset(token)
