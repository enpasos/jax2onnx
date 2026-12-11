# jax2onnx/plugins/jax/random/_prng_mode.py

"""Export-wide choice of how ``jax.random`` is lowered.

``"onnx"`` (default) keeps the existing lowering to ONNX ``Random*`` operators,
which ignores the key. ``"threefry"`` lowers JAX's own Threefry-2x32 PRNG to
integer ONNX operators, so the exported model reproduces ``jax.random`` for a
given key.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final, Iterator, Literal, cast

PrngMode = Literal["onnx", "threefry"]
VALID_PRNG_MODES: Final[frozenset[str]] = frozenset({"onnx", "threefry"})

_PRNG_MODE: Final[ContextVar[PrngMode]] = ContextVar(
    "jax2onnx_prng_mode", default="onnx"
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


@contextmanager
def prng_mode_scope(mode: PrngMode) -> Iterator[None]:
    token = _PRNG_MODE.set(mode)
    try:
        yield
    finally:
        _PRNG_MODE.reset(token)
