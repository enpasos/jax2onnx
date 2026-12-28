# tests/extra_tests/framework/test_announcements.py

"""Warnings about what version 1.0 will do differently."""

from __future__ import annotations

from collections.abc import Callable
import functools
from typing import Any
import warnings

import equinox as eqx
from flax import linen as nn
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import onnx_function, to_onnx
from jax2onnx.plugins._announcements import Change

_KEY = np.asarray([0, 7], dtype=np.uint32)
Program = Callable[[jax.Array], jax.Array]


def _announced(
    function: Callable[..., Any],
    shape: tuple[int, ...] = (4, 3),
    *others: Any,
    **options: Any,
) -> list[Change]:
    """The changes that an export announces, each with the file of the caller."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        to_onnx(function, [shape, *others], **options)
    announced = [entry for entry in caught if entry.category is FutureWarning]
    assert all(entry.filename == __file__ for entry in announced)
    return [Change(str(entry.message)) for entry in announced]


def _key() -> jax.Array:
    return jax.random.wrap_key_data(_KEY)


def _nnx_batch_norm(training: bool, **arguments: Any) -> Program:
    layer = nnx.BatchNorm(3, use_running_average=not training, rngs=nnx.Rngs(0))
    return lambda x: layer(x, **arguments)


def _linen_batch_norm(training: bool) -> Program:
    layer = nn.BatchNorm(use_running_average=not training)
    variables = layer.init(jax.random.key(0), jnp.ones((4, 3)))
    return lambda x: layer.apply(variables, x, mutable=["batch_stats"])[0]


@pytest.mark.parametrize("prng_mode", ["onnx", "threefry"])
@pytest.mark.parametrize(
    "create",
    [
        lambda: _nnx_batch_norm(training=True),
        lambda: _nnx_batch_norm(training=False, use_running_average=False),
        lambda: _linen_batch_norm(training=True),
    ],
)
def test_batch_norm_in_training_mode(
    create: Callable[[], Program], prng_mode: Any
) -> None:
    assert _announced(create(), prng_mode=prng_mode) == [Change.BATCH_NORM]


@pytest.mark.parametrize(
    "create",
    [
        lambda: _nnx_batch_norm(training=False),
        lambda: _nnx_batch_norm(training=True, use_running_average=True),
        lambda: _linen_batch_norm(training=False),
    ],
)
def test_batch_norm_in_inference_mode(create: Callable[[], Program]) -> None:
    assert _announced(create()) == []


@pytest.mark.parametrize(
    "layer",
    [
        lambda x: nnx.Dropout(0.5)(x, deterministic=True),
        lambda x: nnx.Dropout(0.0)(x, deterministic=False),
        lambda x: x + jax.lax.rng_uniform(0.0, 1.0, x.shape),
        lambda x: x + jax.random.key_data(jax.random.split(_key()))[0, 0],
    ],
)
def test_programs_that_do_not_change(layer: Program) -> None:
    assert _announced(layer) == []


@pytest.mark.parametrize(
    "dropout",
    [
        lambda x: nnx.Dropout(0.5)(x, deterministic=False),
        lambda x: nn.Dropout(0.5).apply({}, x, deterministic=False),
        lambda x: eqx.nn.Dropout(0.5)(x, key=_key(), inference=False),
    ],
)
def test_active_dropout(dropout: Program) -> None:
    assert _announced(dropout) == [Change.DROPOUT]
    assert _announced(dropout, prng_mode="threefry") == [Change.DROPOUT]
    assert _announced(dropout, prng_mode="onnx") == []


def test_a_flag_that_is_an_input_stays_an_input() -> None:
    def dropout(x: jax.Array, *, deterministic: bool) -> jax.Array:
        return nnx.Dropout(0.5)(x, deterministic=deterministic)

    assert _announced(dropout, input_params={"deterministic": False}) == []


def _nnx_attention(rate: float = 0.5, deterministic: bool | None = None) -> Any:
    return nnx.MultiHeadAttention(
        num_heads=1,
        in_features=3,
        dropout_rate=rate,
        deterministic=deterministic,
        decode=False,
        rngs=nnx.Rngs(0),
    )


def _attend(x: jax.Array, deterministic: bool, **options: Any) -> jax.Array:
    x = x[:, :, None]
    options = {"dropout_rate": 0.5, "dropout_rng": _key(), **options}
    return nnx.dot_product_attention(x, x, x, deterministic=deterministic, **options)


def _linen_attention(layer: type[nn.Module], rate: float = 0.5) -> Any:
    model = layer(num_heads=1, dropout_rate=rate)
    variables = model.init(jax.random.key(0), jnp.ones((2, 4, 3)), deterministic=True)

    def attend(x: jax.Array, deterministic: bool) -> jax.Array:
        return model.apply(variables, x, deterministic=deterministic)

    return attend


@onnx_function
class _Block(nnx.Module):
    def __init__(self) -> None:
        self.attention = _nnx_attention()

    def __call__(self, x: jax.Array, deterministic: bool) -> jax.Array:
        return self.attention(x, deterministic=deterministic)


@pytest.mark.parametrize(
    "create",
    [
        _nnx_attention,
        _Block,
        lambda: _attend,
        lambda: functools.partial(_attend, precision=jax.lax.Precision.HIGH),
        lambda: _linen_attention(nn.MultiHeadDotProductAttention),
        lambda: _linen_attention(nn.SelfAttention),
        lambda: lambda x, deterministic: nnx.Dropout(0.5)(
            x, deterministic=deterministic, rngs=_key()
        ),
    ],
)
def test_a_flag_that_becomes_an_input(create: Callable[[], Any]) -> None:
    options = {"input_params": {"deterministic": True}}
    assert _announced(create(), (2, 4, 3), **options) == [Change.FLAG]


def test_a_flag_without_a_change() -> None:
    options = {"input_params": {"deterministic": True}}
    own_mode, dropout = _nnx_attention(deterministic=True), nnx.Dropout(0.5)

    def attention_with_its_own_mode(x: jax.Array, deterministic: bool) -> jax.Array:
        return own_mode(x)

    def followed_by_dropout(x: jax.Array, deterministic: bool) -> jax.Array:
        # The dropout layer makes the flag an input.
        return dropout(_attend(x, deterministic), deterministic=deterministic)

    for program in (
        _nnx_attention(rate=0.0),
        _linen_attention(nn.SelfAttention, rate=0.0),
        attention_with_its_own_mode,
        followed_by_dropout,
    ):
        assert _announced(program, (2, 4, 3), **options) == []


@pytest.mark.parametrize("deterministic", [True, False])
def test_dropout_of_the_attention_function(deterministic: bool) -> None:
    def attend(x: jax.Array) -> jax.Array:
        return nnx.dot_product_attention(
            x, x, x, dropout_rate=0.5, deterministic=deterministic, dropout_rng=_key()
        )

    expected = [] if deterministic else [Change.ATTENTION_DROPOUT]
    assert _announced(attend, (1, 4, 1, 3)) == expected


@pytest.mark.parametrize(
    "sample",
    [
        lambda key, x: jax.random.uniform(key, x.shape),
        lambda key, x: jax.random.normal(key, x.shape),
        lambda key, x: jax.random.bernoulli(key, 0.5, x.shape),
        lambda key, x: jax.random.categorical(key, x)[:, None],
        lambda key, x: jax.random.permutation(key, x),
    ],
)
def test_random_numbers_of_the_default_mode(
    sample: Callable[[jax.Array, jax.Array], jax.Array],
) -> None:
    def program(x: jax.Array) -> jax.Array:
        return x + sample(_key(), x)

    assert _announced(program) == [Change.RANDOM_NUMBERS]
    for mode in ("onnx", "threefry", "ONNX"):
        assert _announced(program, prng_mode=mode) == []


class _Last(nnx.Module):
    """Keeps a part of its input in a dictionary."""

    def __init__(self) -> None:
        self.cache = nnx.data({"last": jnp.zeros(3)})

    def __call__(self, x: jax.Array) -> jax.Array:
        result = x - self.cache["last"]
        self.cache["last"] = x[0]
        return result


class _Average(nnx.Module):
    """Returns its new state."""

    def __init__(self) -> None:
        self.mean = nnx.Variable(jnp.zeros(3))

    def __call__(self, x: jax.Array) -> jax.Array:
        self.mean[...] = 0.5 * (self.mean[...] + x[0])
        return self.mean[...]


class _LinenAverage(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        mean = self.variable("cache", "mean", jnp.zeros, 3)
        mean.value = 0.5 * (mean.value + x[0])
        return x - mean.value


def _bound_average() -> nn.Module:
    module = _LinenAverage()
    return module.bind(module.init(_key(), jnp.ones((4, 3))), mutable=["cache"])


@pytest.mark.parametrize(
    ("create", "copied"),
    [
        (_Last, nnx.clone),
        (_Average, nnx.clone),
        (
            _bound_average,
            lambda model: lambda x: model.apply(model.variables, x, mutable=["cache"]),
        ),
    ],
)
def test_state_that_the_model_does_not_pass_on(
    create: Callable[[], Any], copied: Callable[..., Any]
) -> None:
    model = create()
    before = jax.tree.leaves(getattr(model, "variables", None) or nnx.state(model))
    exported = to_onnx(model, [(4, 3)])
    assert [value.name for value in exported.graph.input] == ["in_0"]
    assert [value.name for value in exported.graph.output] == ["out_0"]
    assert _announced(model) == [Change.STATE]
    assert _announced(lambda x: copied(model)(x)) == []
    after = jax.tree.leaves(getattr(model, "variables", None) or nnx.state(model))
    assert all(new is old for new, old in zip(after, before, strict=True))


def test_state_of_a_module_in_the_arguments() -> None:
    def program(x: jax.Array, model: _Average) -> jax.Array:
        return model(x) * 2

    assert _announced(program, (4, 3), _Average()) == [Change.STATE]
    # The caller gets the new state, or does not need it.
    assert _announced(lambda x, m: (m(x) * 2, m), (4, 3), _Average()) == []
    assert _announced(lambda x, m: nnx.clone(m)(x) * 2, (4, 3), _Average()) == []


def test_state_that_the_next_run_does_not_need() -> None:
    class Recorder(_Last):
        def __call__(self, x: jax.Array) -> jax.Array:
            self.cache["last"] = x[0]
            return x

    @onnx_function
    def values(x: jax.Array) -> Any:
        return model(x), dict(model.cache)

    model = Recorder()
    assert _announced(lambda x: (model(x), model.cache["last"])) == []
    assert _announced(values) == []


def test_new_state() -> None:
    class Creates(nnx.Module):
        def __init__(self, in_dictionary: bool) -> None:
            self.table = nnx.data({"sum": jnp.zeros(3)})
            self.in_dictionary = in_dictionary

        def __call__(self, x: jax.Array) -> Any:
            if self.in_dictionary:
                self.table["last"] = x[0]
                return x
            self.last = nnx.data(x[0] * 2)
            return x, self.last

    for in_dictionary in (True, False):
        model = Creates(in_dictionary)
        assert _announced(model) == [Change.NEW_STATE]
        assert _announced(lambda x: nnx.clone(model)(x)) == []
        model(jnp.ones((4, 3)))
        assert Change.NEW_STATE not in _announced(model)


class _LinenNoise(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return x + jax.random.normal(self.make_rng("noise"), x.shape)


class _LinenOffset(nn.Module):
    """Draws its numbers only once."""

    def setup(self) -> None:
        self.offset = jax.random.normal(self.make_rng("noise"), (3,))

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + self.offset


class _LinenOffsets(nn.Module):
    """The ``setup`` of a layer draws numbers when the layer is used for the first time."""

    first: nn.Module = _LinenOffset()
    second: nn.Module = _LinenOffset()

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return self.first(x)

    def both(self, x: jax.Array) -> jax.Array:
        return self.second(self(x))


def test_random_numbers_that_the_exported_model_repeats() -> None:
    def bound(kind: type[nn.Module]) -> Any:
        return kind().bind({}, rngs={"noise": _key()})

    def called(kind: type[nn.Module]) -> Any:
        """Flax gives the module another scope with the same random numbers."""
        model = bound(kind)
        model(jnp.ones((4, 3)))
        return model

    repeated = Change.REPEATED_NUMBERS
    for create in (bound, called):
        assert _announced(create(_LinenNoise), prng_mode="threefry") == [repeated]
        assert repeated in _announced(create(_LinenNoise))
        assert _announced(create(_LinenNoise), prng_mode="onnx") == []
        # The next call uses the numbers of ``setup`` again.
        assert _announced(create(_LinenOffset), prng_mode="threefry") == []
        assert repeated not in _announced(create(_LinenOffset))
        assert _announced(create(_LinenOffsets).both, prng_mode="threefry") == []
    # This program has the same numbers in every call.
    copied = lambda x: bound(_LinenNoise)(x)  # noqa: E731
    assert _announced(copied, prng_mode="threefry") == []


class _Positions(nnx.Module):
    """Stores a table that it needs again."""

    def __init__(self) -> None:
        self.tables: dict[int, jax.Array] = {}

    def __call__(self, x: jax.Array) -> jax.Array:
        size = x.shape[-1]
        if size not in self.tables:
            self.tables[size] = jnp.sin(jnp.arange(float(size)))
        return x + self.tables[size]


@onnx_function
class _FunctionPositions(_Positions):
    pass


@pytest.mark.parametrize("kind", [_Positions, _FunctionPositions])
def test_a_stored_table_is_not_lost(kind: type[_Positions]) -> None:
    model = kind()
    assert _announced(lambda x: model(model(x))) == []
    assert model.tables == {}


class _LinenStores(nn.Module):
    """Stores a table that it needs again, or a value that depends on the input."""

    table: bool

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        def init() -> jax.Array:
            return jnp.sin(jnp.arange(3.0)) if self.table else x.mean(0)

        return x + self.variable("cache", "stored", init).value


class _LinenLayers(nn.Module):
    table: bool

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return _LinenStores(self.table)(_LinenStores(self.table)(x))


@pytest.mark.parametrize("kind", [_LinenStores, _LinenLayers])
def test_new_variables_of_a_bound_linen_model(kind: type[nn.Module]) -> None:
    def announced(table: bool) -> list[Change]:
        return _announced(kind(table).bind({}, mutable=["cache"]))

    assert announced(table=True) == []
    assert announced(table=False) == [Change.NEW_STATE]


def test_every_change_is_announced_once() -> None:
    dropout = nnx.Dropout(0.5)

    @onnx_function
    def block(x: jax.Array) -> jax.Array:
        return dropout(x, deterministic=False) + jax.random.normal(_key(), x.shape)

    announced = _announced(lambda x: block(block(x)) + block(x * 2))
    assert sorted(change.name for change in announced) == ["DROPOUT", "RANDOM_NUMBERS"]
