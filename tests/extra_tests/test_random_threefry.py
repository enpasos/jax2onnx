# tests/extra_tests/test_random_threefry.py

"""``prng_mode="threefry"`` reproduces ``jax.random`` bit for bit."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from jax2onnx.user_interface import to_onnx

ort = pytest.importorskip("onnxruntime")

_W = jax.random.wrap_key_data
_KEY_SPEC = jax.ShapeDtypeStruct((2,), jnp.uint32)
_SEEDS = (0, 1, 42, 2**31 - 1)


def _keys() -> list[list[np.ndarray]]:
    return [[np.asarray(jax.random.key_data(jax.random.key(s)))] for s in _SEEDS]


def _export(
    fn: Callable[..., Any], specs: Sequence[jax.ShapeDtypeStruct], opset: int
) -> Any:
    model = to_onnx(fn, list(specs), opset=opset, prng_mode="threefry")
    onnx.checker.check_model(model, full_check=True)
    ops = {node.op_type for node in model.graph.node}
    assert not any(op.startswith("Random") for op in ops), ops
    return ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )


def _check(
    fn: Callable[..., Any],
    *,
    specs: Sequence[jax.ShapeDtypeStruct] = (_KEY_SPEC,),
    feeds: list[list[np.ndarray]] | None = None,
    opset: int = 23,
    exact: bool = True,
) -> None:
    session = _export(fn, specs, opset)
    names = [inp.name for inp in session.get_inputs()]
    for args in feeds if feeds is not None else _keys():
        (got,) = session.run(None, dict(zip(names, args)))
        expected = np.asarray(fn(*args))
        assert got.dtype == expected.dtype
        assert got.shape == expected.shape
        if exact:
            np.testing.assert_array_equal(got, expected)
        else:
            np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)


_INTEGER_CASES: dict[str, Callable[[Any], Any]] = {
    "bits_3x4": lambda k: jax.random.bits(_W(k), (3, 4)),
    "bits_uint8": lambda k: jax.random.bits(_W(k), (5,), dtype=jnp.uint8),
    "bits_uint16": lambda k: jax.random.bits(_W(k), (5,), dtype=jnp.uint16),
    "split": lambda k: jax.random.key_data(jax.random.split(_W(k), 4)),
    "split_2x3": lambda k: jax.random.key_data(jax.random.split(_W(k), (2, 3))),
    "split_1": lambda k: jax.random.key_data(jax.random.split(_W(k), 1)),
    "fold_in": lambda k: jax.random.key_data(jax.random.fold_in(_W(k), 7)),
    "split_index_fold_in_bits": lambda k: jax.random.bits(
        jax.random.fold_in(jax.random.split(_W(k))[1], 7), (8,)
    ),
    "raw_key_split_bits": lambda k: jax.random.bits(jax.random.split(k)[1], (4,)),
    "vmap_bits": lambda k: jax.vmap(lambda kk: jax.random.bits(kk, (3,)))(
        jax.random.split(_W(k), 4)
    ),
    "vmap_fold_in": lambda k: jax.random.key_data(
        jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
            _W(k), jnp.arange(3, dtype=jnp.uint32)
        )
    ),
    "randint": lambda k: jax.random.randint(_W(k), (6,), 0, 10),
    "scan_key_carry": lambda k: jax.lax.scan(
        lambda c, _: (
            jax.random.split(c)[0],
            jax.random.bits(jax.random.split(c)[1], (2,)),
        ),
        _W(k),
        None,
        length=3,
    )[1],
    "cond_key": lambda k: jax.random.key_data(
        jax.lax.cond(
            k[0] > 5,
            lambda kk: jax.random.split(kk)[0],
            lambda kk: kk,
            _W(k),
        )
    ),
}


@pytest.mark.parametrize("name", sorted(_INTEGER_CASES))
def test_threefry_integer_results_match_jax(name: str) -> None:
    _check(_INTEGER_CASES[name])


_FLOAT_CASES: dict[str, tuple[Callable[[Any], Any], bool]] = {
    "uniform": (lambda k: jax.random.uniform(_W(k), (6,), dtype=jnp.float32), True),
    "normal": (lambda k: jax.random.normal(_W(k), (6,), dtype=jnp.float32), False),
    "bernoulli": (lambda k: jax.random.bernoulli(_W(k), 0.3, (16,)), True),
    "categorical": (
        lambda k: jax.random.categorical(
            _W(k), jnp.log(jnp.array([0.2, 0.3, 0.5])), shape=(10,)
        ),
        True,
    ),
}


@pytest.mark.parametrize("name", sorted(_FLOAT_CASES))
def test_threefry_samplers_match_jax_at_opset_26(name: str) -> None:
    fn, exact = _FLOAT_CASES[name]
    _check(fn, opset=26, exact=exact)


def test_threefry_seed_matches_jax() -> None:
    _check(
        lambda s: jax.random.key_data(jax.random.key(s)),
        specs=[jax.ShapeDtypeStruct((), jnp.int32)],
        feeds=[[np.asarray(v, np.int32)] for v in (0, 5, -3, 2**31 - 1)],
    )


def test_threefry_x64_bits_and_seed_match_jax() -> None:
    with jax.enable_x64():
        _check(lambda k: jax.random.bits(_W(k), (5,), dtype=jnp.uint64))
        _check(
            lambda s: jax.random.key_data(jax.random.key(s)),
            specs=[jax.ShapeDtypeStruct((), jnp.int64)],
            feeds=[[np.asarray(v, np.int64)] for v in (0, 5, -3, 2**40 + 7)],
        )


def test_threefry_uniform_below_opset_26_names_the_limit() -> None:
    with pytest.raises(NotImplementedError, match="opset 26"):
        to_onnx(
            lambda k: jax.random.uniform(_W(k), (3,)),
            [_KEY_SPEC],
            opset=23,
            prng_mode="threefry",
        )


def test_default_prng_mode_keeps_onnx_random_lowering() -> None:
    model = to_onnx(lambda k: jax.random.normal(_W(k), (3,)), [_KEY_SPEC], opset=21)
    ops = {node.op_type for node in model.graph.node}
    assert "RandomNormalLike" in ops


def test_unknown_prng_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="prng_mode"):
        to_onnx(lambda x: x, [_KEY_SPEC], prng_mode="philox")  # type: ignore[arg-type]
