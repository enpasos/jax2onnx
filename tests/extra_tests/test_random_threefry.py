# tests/extra_tests/test_random_threefry.py

"""Check Threefry keys and bits exactly, and floating samplers against JAX."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest
from onnx.reference import ReferenceEvaluator

from jax2onnx import UnfaithfulExportError, to_onnx

ort = pytest.importorskip("onnxruntime")

_W = jax.random.wrap_key_data
_KEY_SPEC = jax.ShapeDtypeStruct((2,), jnp.uint32)
_SEEDS = (0, 1, 42, 2**31 - 1)
# A typed key that the exported function reads from its closure, like a key
# kept in a model's state.
_CAPTURED_KEY = jax.random.key(42)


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
    "clone": lambda k: jax.random.bits(jax.random.clone(_W(k)), (3,)),
    "captured_typed_key": lambda k: jax.random.bits(_CAPTURED_KEY, (4,))
    ^ jax.random.bits(_W(k), (4,)),
    "captured_typed_key_split": lambda k: jax.random.bits(
        jax.random.split(_CAPTURED_KEY)[1], (4,)
    )
    ^ k[0],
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
    "truncated_normal": (
        lambda k: jax.random.truncated_normal(_W(k), -1.0, 1.0, (6,), jnp.float32),
        False,
    ),
    "truncated_normal_initializer": (
        lambda k: jax.nn.initializers.truncated_normal(stddev=0.5)(
            _W(k), (2, 3), jnp.float32
        ),
        False,
    ),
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


@pytest.mark.parametrize("x64", [False, True])
def test_threefry_normal_default_dtype_follows_jax(x64: bool) -> None:
    def sample(k: jax.Array) -> jax.Array:
        return jax.random.normal(_W(k), (6,))

    with jax.enable_x64(x64):
        model = to_onnx(sample, [_KEY_SPEC], opset=26, prng_mode="threefry")
        onnx.checker.check_model(model, full_check=True)
        # CPU ONNX Runtime has no double-precision Erf kernel.
        dtype = onnx.TensorProto.DOUBLE if x64 else onnx.TensorProto.FLOAT
        assert model.graph.output[0].type.tensor_type.elem_type == dtype
        key = np.array([0, 42], dtype=np.uint32)
        (got,) = ReferenceEvaluator(model).run(None, {model.graph.input[0].name: key})
        np.testing.assert_allclose(got, sample(key), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
@pytest.mark.parametrize("truncated", [False, True])
def test_threefry_low_precision_normal(x64: bool, dtype: Any, truncated: bool) -> None:
    def sample(k: jax.Array) -> jax.Array:
        if truncated:
            return jax.random.truncated_normal(_W(k), -1.0, 1.0, (64,), dtype=dtype)
        return jax.random.normal(_W(k), (64,), dtype=dtype)

    with jax.enable_x64(x64):
        model = to_onnx(sample, [_KEY_SPEC], opset=26, prng_mode="threefry")
        onnx.checker.check_model(model, full_check=True)
        expected_type = onnx.helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
        assert model.graph.output[0].type.tensor_type.elem_type == expected_type
        key = np.array([0, 42], dtype=np.uint32)
        feeds = {model.graph.input[0].name: key}
        if dtype == jnp.float16:
            session = ort.InferenceSession(
                model.SerializeToString(), providers=["CPUExecutionProvider"]
            )
            (got,) = session.run(None, feeds)
        else:
            # CPU ONNX Runtime lacks bfloat16 arithmetic kernels.
            (got,) = ReferenceEvaluator(model).run(None, feeds)
        np.testing.assert_allclose(
            got.astype(np.float32),
            np.asarray(sample(key), dtype=np.float32),
            atol=2e-3,
            rtol=2e-3,
        )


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
        _check(
            lambda s: jax.random.key_data(jax.vmap(jax.random.key)(s)),
            specs=[jax.ShapeDtypeStruct((3,), jnp.int64)],
            feeds=[[np.asarray([5, -3, 2**40 + 7], np.int64)]],
        )


def _seed_batch(s: Any) -> Any:
    return jax.random.key_data(jax.vmap(jax.vmap(jax.random.key))(s))


@pytest.mark.parametrize("prng_mode", ["onnx", "threefry"])
def test_batch_of_seeds_matches_jax(prng_mode: str) -> None:
    seeds = np.asarray([[0, 5, -3], [7, 2**31 - 1, 1]], np.int32)
    model = to_onnx(
        _seed_batch,
        [jax.ShapeDtypeStruct(seeds.shape, jnp.int32)],
        prng_mode=prng_mode,  # type: ignore[arg-type]
    )
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (got,) = session.run(None, {session.get_inputs()[0].name: seeds})
    np.testing.assert_array_equal(got, np.asarray(_seed_batch(seeds)))


def _tensor_sizes(model: Any) -> list[int]:
    sizes = [int(np.prod(init.dims)) for init in model.graph.initializer]
    for node in model.graph.node:
        for attr in node.attribute:
            if attr.HasField("t"):
                sizes.append(int(np.prod(attr.t.dims)))
    return sizes


def test_threefry_large_draw_stores_no_counter_table() -> None:
    def fn(k: Any) -> Any:
        return jax.random.bits(_W(k), (40, 50))

    model = to_onnx(fn, [_KEY_SPEC], prng_mode="threefry")
    assert max(_tensor_sizes(model)) < 100
    _check(fn)


_OTHER_GENERATOR_CASES: dict[str, Callable[[Any], Any]] = {
    "bits": lambda k: jax.random.bits(jax.random.wrap_key_data(k, impl="rbg"), (2,)),
    "split": lambda k: jax.random.key_data(
        jax.random.split(jax.random.wrap_key_data(k, impl="rbg"))
    ),
    "fold_in": lambda k: jax.random.key_data(
        jax.random.fold_in(jax.random.wrap_key_data(k, impl="rbg"), 7)
    ),
}


@pytest.mark.parametrize("name", sorted(_OTHER_GENERATOR_CASES))
def test_threefry_rejects_keys_of_another_generator(name: str) -> None:
    with pytest.raises(NotImplementedError, match="threefry2x32"):
        to_onnx(
            _OTHER_GENERATOR_CASES[name],
            [jax.ShapeDtypeStruct((4,), jnp.uint32)],
            prng_mode="threefry",
        )


def test_threefry_rejects_a_seed_for_another_generator() -> None:
    with pytest.raises(NotImplementedError, match="threefry2x32"):
        to_onnx(
            lambda s: jax.random.key_data(jax.random.key(s, impl="rbg")),
            [jax.ShapeDtypeStruct((), jnp.int32)],
            prng_mode="threefry",
        )


def test_split_rejects_keys_of_another_generator_in_default_mode() -> None:
    with pytest.raises(NotImplementedError, match="threefry2x32"):
        to_onnx(
            _OTHER_GENERATOR_CASES["split"], [jax.ShapeDtypeStruct((4,), jnp.uint32)]
        )


def test_threefry_below_opset_18_names_the_limit() -> None:
    with pytest.raises(NotImplementedError, match="opset 18"):
        to_onnx(
            lambda k: jax.random.bits(_W(k), (3,)),
            [_KEY_SPEC],
            opset=17,
            prng_mode="threefry",
        )


def test_split_below_opset_18_names_the_limit_in_default_mode() -> None:
    with pytest.raises(NotImplementedError, match="opset 18"):
        to_onnx(
            lambda k: jax.random.key_data(jax.random.split(_W(k))),
            [_KEY_SPEC],
            opset=17,
        )


@pytest.mark.parametrize("opset", [18, 21, 25])
@pytest.mark.parametrize("name", sorted(_FLOAT_CASES))
def test_threefry_samplers_below_opset_26_match_jax(name: str, opset: int) -> None:
    """Without BitCast, the float is assembled arithmetically and stays exact."""
    fn, exact = _FLOAT_CASES[name]
    _check(fn, opset=opset, exact=exact)
    if onnx.defs.onnx_opset_version() < 26:
        return
    # The samples are the same as with BitCast, not merely close to JAX.
    session = _export(fn, [_KEY_SPEC], opset)
    reference = _export(fn, [_KEY_SPEC], 26)
    for (key,) in _keys():
        (got,) = session.run(None, {session.get_inputs()[0].name: key})
        (at_26,) = reference.run(None, {reference.get_inputs()[0].name: key})
        np.testing.assert_array_equal(got, at_26)


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_threefry_low_precision_uniform_below_opset_26(dtype: Any) -> None:
    def sample(k: jax.Array) -> jax.Array:
        return jax.random.uniform(_W(k), (64,), dtype=dtype)

    model = to_onnx(sample, [_KEY_SPEC], opset=21, prng_mode="threefry")
    onnx.checker.check_model(model, full_check=True)
    for (key,) in _keys():
        feeds = {model.graph.input[0].name: key}
        if dtype == jnp.float16:
            session = ort.InferenceSession(
                model.SerializeToString(), providers=["CPUExecutionProvider"]
            )
            (got,) = session.run(None, feeds)
        else:
            # CPU ONNX Runtime lacks bfloat16 arithmetic kernels.
            (got,) = ReferenceEvaluator(model).run(None, feeds)
        np.testing.assert_array_equal(
            np.asarray(got).astype(np.float32),
            np.asarray(sample(key)).astype(np.float32),
        )


_ONNX_RANDOM_OPS = {
    "Bernoulli",
    "Multinomial",
    "RandomNormal",
    "RandomNormalLike",
    "RandomUniform",
    "RandomUniformLike",
}


def test_random_numbers_follow_the_key_by_default() -> None:
    def sample(words: jax.Array) -> tuple[jax.Array, ...]:
        first, second, third = jax.random.split(_W(words), 3)
        return (
            jax.random.normal(first, (3,)),
            jax.random.bernoulli(second, 0.25, (64,)),
            jax.random.categorical(third, jnp.zeros((5, 4))),
        )

    model = to_onnx(sample, [_KEY_SPEC])

    assert not _ONNX_RANDOM_OPS & {node.op_type for node in model.graph.node}
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    for seed in (0, 1):
        words = np.asarray(jax.random.PRNGKey(seed))
        for got, want in zip(
            session.run(None, {session.get_inputs()[0].name: words}), sample(words)
        ):
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def test_onnx_random_operators_are_an_explicit_choice() -> None:
    model = to_onnx(
        lambda k: jax.random.normal(_W(k), (3,)),
        [_KEY_SPEC],
        opset=21,
        prng_mode="onnx",
    )
    assert "RandomNormal" in {node.op_type for node in model.graph.node}


@pytest.mark.parametrize("prng_mode", ["onnx", "threefry"])
def test_an_error_recommends_only_the_other_mode(prng_mode: Any) -> None:
    def split(words: jax.Array) -> jax.Array:
        return jax.random.key_data(jax.random.split(_W(words)))

    with pytest.raises(UnfaithfulExportError) as caught:
        to_onnx(split, [_KEY_SPEC], opset=17, prng_mode=prng_mode)
    first, *others = caught.value.choices
    assert "opset=18" in first
    assert len(others) == (prng_mode == "threefry")


def test_unknown_prng_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="prng_mode"):
        to_onnx(lambda x: x, [_KEY_SPEC], prng_mode="philox")  # type: ignore[arg-type]
