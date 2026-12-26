# tests/extra_tests/faithful/test_undecided_sizes.py

"""Decisions of a program that depend on a size which is unknown at export."""

from __future__ import annotations

from collections.abc import Callable
import threading
from typing import Any
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import onnx_function, to_onnx
from jax2onnx._compat.jax import InconclusiveDimensionOperation
from tests.extra_tests.helpers.runtime import assert_matches_jax, run_onnx


def _warnings(program: Callable[..., Any], *sizes: Any) -> list[tuple[str, str]]:
    """The file and the decision of every warning during an export of ``program``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        to_onnx(program, [(size,) for size in sizes])
    found = [
        (entry.filename, str(entry.message).split(" depends")[0]) for entry in caught
    ]
    return list(dict.fromkeys(found))  # ONNX functions are traced more than once.


def _drop_an_odd_element(x: jax.Array) -> jax.Array:
    if x.shape[0] % 2:
        x = x[:-1]
    return x


def _reverse_odd_sizes(x: jax.Array) -> jax.Array:
    return x if not x.shape[0] % 2 else x[::-1]


@onnx_function
def _function_with_a_decision(x: jax.Array) -> jax.Array:
    return x + 1 if x.shape[0] == 3 else x * 2


@pytest.mark.parametrize(
    "program, decision",
    [
        (_drop_an_odd_element, "The condition mod(N, 2)"),
        (_reverse_odd_sizes, "The condition mod(N, 2)"),
        (lambda x: x if x.shape[0] % 2 == 0 else -x, "The comparison mod(N, 2) == 0"),
        (lambda x: x if x.shape[0] % 2 != 0 else -x, "The comparison mod(N, 2) != 0"),
        (lambda x: x if 3 == x.shape[0] else -x, "The comparison N == 3"),
        (lambda x: x if x.shape == (3,) else -x, "The comparison N == 3"),
        (lambda x: x if x.shape[0] in (3, "all") else -x, "The comparison N == 3"),
        (lambda x: x[::-1] if x.shape[0] - 1 else x, "The condition N - 1"),
        (lambda x: _function_with_a_decision(x), "The comparison N == 3"),
    ],
)
def test_a_decision_by_an_unknown_size_gives_a_warning(
    program: Callable[[jax.Array], jax.Array], decision: str
) -> None:
    assert _warnings(program, "N") == [(__file__, decision)]
    assert _warnings(program, 4) == []


def test_two_unknown_sizes() -> None:
    def program(x: jax.Array, y: jax.Array) -> jax.Array:
        return x + y if x.shape == y.shape else x.sum() + y.sum()

    assert _warnings(program, "N", "M") == [(__file__, "The comparison N == M")]
    assert _warnings(program, "N", "N") == []


def _always_the_same(x: jax.Array) -> jax.Array:
    n = x.shape[0]
    assert n and n != 0 and n + 1 != n and n - 1 != -3
    assert n == n and 2 * n // 2 == n and (4 * n + 1) % 4 == 1
    assert n is not None and n != None and n != "N"  # noqa: E711
    return jnp.concatenate([x, x[:1]]) * n


def test_decisions_that_are_right_for_every_size_give_no_warning() -> None:
    assert _warnings(_always_the_same, "N") == []
    # Here the sizes that the model accepts decide the condition.
    assert _warnings(_drop_an_odd_element, "2*N") == []
    assert _warnings(_drop_an_odd_element, "2*N + 1") == []
    small = jax.export.symbolic_shape("N", constraints=["N <= 8"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        to_onnx(
            lambda x: x if x.shape[0] == 9 else -x,
            [jax.ShapeDtypeStruct(small, np.float32)],
        )


def test_a_model_for_some_sizes_follows_the_right_path() -> None:
    odd = np.arange(5, dtype=np.float32)
    assert_matches_jax(_drop_an_odd_element, odd, specs=[("2*N + 1",)])
    assert_matches_jax(_drop_an_odd_element, odd[:4], specs=[("2*N",)])


def test_a_condition_that_suits_every_size_stays_possible() -> None:
    def pad_to_eight(x: jax.Array) -> jax.Array:
        missing = -x.shape[0] % 8
        if missing:
            x = jnp.pad(x, (0, missing))
        return x

    with pytest.warns(UserWarning, match="use operations that suit every size"):
        model = to_onnx(pad_to_eight, [("N",)])
    for size in (3, 8, 13):
        x = np.arange(size, dtype=np.float32)
        np.testing.assert_array_equal(run_onnx(model, (x,))[0], pad_to_eight(x))


def test_conditions_inside_of_jax_are_errors() -> None:
    # The function pads the bits if their number is no multiple of 8.
    def pack(x: jax.Array) -> jax.Array:
        return jnp.packbits(x > 2)

    with pytest.raises(InconclusiveDimensionOperation, match=r"mod\(N, 8\)") as caught:
        to_onnx(pack, [("N",)])
    assert any('"4*H"' in note for note in caught.value.__notes__)
    for size in (16, 19):
        x = np.arange(size, dtype=np.float32) % 5
        spec = "8*N" if size == 16 else "8*N + 3"
        assert_matches_jax(pack, x, specs=[(spec,)])


def test_sizes_behave_as_usual_after_the_export() -> None:
    (size,) = jax.export.symbolic_shape("N")

    def fails(x: jax.Array) -> jax.Array:
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        to_onnx(fails, [("N",)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert size % 2 and size % 2 != 0 and not size == 3
    assert "__bool__" not in vars(type(size))


def test_other_threads_decide_as_usual() -> None:
    answers: list[Any] = []

    def decide() -> None:
        (size,) = jax.export.symbolic_shape("N")
        answers.append((bool(size % 2), size % 2 == 0, size != 3))

    def program(x: jax.Array) -> jax.Array:
        thread = threading.Thread(target=decide)
        thread.start()
        thread.join()
        return x + 1

    assert _warnings(program, "N") == []
    assert answers == [(True, False, True)]
