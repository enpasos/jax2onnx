# tests/extra_tests/converter/test_onnx_function_linen_setup.py

"""Functions use the arrays that Flax Linen modules compute in ``setup`` as in JAX.

Flax runs ``setup`` when a module is used for the first time, which can be inside of an
ONNX function, and the module keeps the arrays for later calls.
"""

from __future__ import annotations

from collections.abc import Callable
import itertools
from typing import Any

from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import onnx_function, to_onnx

_X = np.linspace(-1, 1, 8, dtype=np.float32).reshape(2, 4)


def _check(module: nn.Module, *flags: str) -> onnx.ModelProto:
    """Export ``module`` and compare the model with JAX for all values of the flags."""
    key = jax.random.key(1)
    variables = module.init({"params": key, "noise": key}, _X)

    def program(x: jax.Array, **values: bool) -> jax.Array:
        return module.apply(variables, x, rngs={"noise": key}, **values)

    model = to_onnx(
        program,
        [_X.shape],
        input_params=dict.fromkeys(flags, False) or None,
        prng_mode="threefry",
    )
    onnx.checker.check_model(model, full_check=True)
    types = {
        value.type.tensor_type.elem_type
        for graph in (model.graph, *model.functions)
        for value in graph.value_info
    }
    assert onnx.TensorProto.DOUBLE not in types
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    assert {value.name for value in session.get_inputs()} == {"in_0", *flags}
    for values in itertools.product((False, True), repeat=len(flags)):
        chosen = dict(zip(flags, values))
        expected = np.asarray(program(jnp.asarray(_X), **chosen))
        feeds = {name: np.asarray(value) for name, value in chosen.items()}
        (actual,) = session.run(None, {"in_0": _X, **feeds})
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual, expected, atol=1e-4)
    return model


class _Twice(nn.Module):
    """Call a function two times with the same module."""

    block: Callable[[], nn.Module]

    @nn.compact
    def __call__(self, x: jax.Array, **flags: Any) -> jax.Array:
        block = self.block()
        return block(block(x, **flags), **flags)


class _Encoding(nn.Module):
    """A module without ``__call__`` that computes an array and draws numbers."""

    def setup(self) -> None:
        self.dense = nn.Dense(4)
        self.table = jnp.sin(jnp.arange(4.0))
        self.offset = jax.random.normal(self.make_rng("noise"), (4,))

    def encode(self, x: jax.Array) -> jax.Array:
        return self.dense(x) * self.table

    def decode(self, x: jax.Array) -> jax.Array:
        noise = jax.random.normal(self.make_rng("noise"), x.shape)
        return self.dense(x) + self.offset + noise


class _Wrapper(nn.Module):
    encoding: nn.Module

    def encode(self, x: jax.Array) -> jax.Array:
        return self.encoding.encode(x)

    def decode(self, x: jax.Array) -> jax.Array:
        return self.encoding.decode(x)


# Flax copies this module for every model, and uses the copy again if it still exists.
_ENCODING = _Encoding()


class _Block(nn.Module):
    def transformed(
        self, encoding: Any, x: jax.Array, negate: bool, halve: bool
    ) -> jax.Array:
        x = encoding.encode(x)
        x = encoding.decode(jnp.where(negate, -x, x))
        return jnp.where(halve, x / 2, x)


@onnx_function
class _Own(_Block):
    def setup(self) -> None:
        self.encoding = _Encoding()

    def __call__(
        self, x: jax.Array, negate: bool = False, halve: bool = False
    ) -> jax.Array:
        return self.transformed(self.encoding, x, negate, halve)


@onnx_function
class _Passed(_Block):
    encoding: nn.Module

    def __call__(
        self, x: jax.Array, negate: bool = False, halve: bool = False
    ) -> jax.Array:
        return self.transformed(self.encoding, x, negate, halve)


@onnx_function
class _Shared(_Block):
    def setup(self) -> None:
        self.wrapper = _Wrapper(_ENCODING)

    def __call__(
        self, x: jax.Array, negate: bool = False, halve: bool = False
    ) -> jax.Array:
        return self.transformed(self.wrapper, x, negate, halve)


@onnx_function
class _SharedCompact(_Block):
    @nn.compact
    def __call__(
        self, x: jax.Array, negate: bool = False, halve: bool = False
    ) -> jax.Array:
        return self.transformed(_Wrapper(_ENCODING), x, negate, halve)


class _InsideFirst(nn.Module):
    """Flax copies the module inside of a function. The copy is used outside, too."""

    @nn.compact
    def __call__(self, x: jax.Array, **flags: Any) -> jax.Array:
        return _Wrapper(_ENCODING).decode(_SharedCompact()(x, **flags))


@onnx_function
def _new_layers(x: jax.Array, negate: bool = False, halve: bool = False) -> jax.Array:
    """Create modules that become parts of the module that calls this function."""
    x = _Wrapper(_Encoding()).decode(nn.Dense(4)(x))
    x = jnp.where(negate, -x, x)
    return jnp.where(halve, x / 2, x)


class _Surrounding(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array, **flags: Any) -> jax.Array:
        return nn.Dense(4)(_new_layers(_new_layers(x, **flags), **flags))


# Each flag is one more recording of the function, and each recording needs ``setup``.
@pytest.mark.parametrize("flags", [(), ("negate", "halve")])
@pytest.mark.parametrize(
    "block",
    [
        _Own,
        lambda: _Passed(_Encoding()),
        _Shared,
        _SharedCompact,
        _InsideFirst,
        _Surrounding,
    ],
)
def test_setup_runs_as_in_jax(
    block: Callable[[], nn.Module], flags: tuple[str, ...]
) -> None:
    _check(_Twice(block), *flags)


@onnx_function
class _Noise(nn.Module):
    def setup(self) -> None:
        self.dense = nn.Dense(4)
        self.offset = jax.random.normal(self.make_rng("noise"), (4,))

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.dense(x) + self.offset


class _Holder(nn.Module):
    noise: nn.Module

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.noise(x)


_NOISE = _Noise()


class _TwoHolders(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return _Holder(_NOISE, name="second")(_Holder(_NOISE, name="first")(x))


@onnx_function
class _DecoratedHolders(_TwoHolders):
    pass


@onnx_function
class _Nested(nn.Module):
    def setup(self) -> None:
        self.holders = _DecoratedHolders()

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.holders(self.holders(x))


class _Mapped(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        mapped = nn.vmap(
            _Twice,
            variable_axes={"params": None},
            split_rngs={"params": False, "noise": True},
        )
        return mapped(_TwoHolders)(x)


@pytest.mark.parametrize("block", [_TwoHolders, _Nested, _Mapped])
def test_copies_of_a_module_exist_as_long_as_in_jax(block: type[nn.Module]) -> None:
    # Flax uses the copy that it made for one holder for the other one, too, but only
    # while the first holder exists. A new copy runs ``setup`` and can have own weights.
    _check(_Twice(block))


class _Table(nn.Module):
    def setup(self) -> None:
        self.dense = nn.Dense(4)
        self.table = jnp.sin(jnp.arange(4.0))

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.dense(x) + self.table

    def scaled(self, x: jax.Array) -> jax.Array:
        return self.dense(x) * self.table


class _Drawn(nn.Module):
    def setup(self) -> None:
        self.table = jax.random.normal(self.make_rng("noise"), (4,))

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + self.table


@onnx_function
class _Jitted(nn.Module):
    def setup(self) -> None:
        self.table = nn.jit(_Table)()
        self.drawn = nn.jit(_Drawn)()

    def __call__(self, x: jax.Array) -> jax.Array:
        # Flax runs ``setup`` of the original modules during these calls, too.
        x = self.drawn(self.table(x))
        return self.table.scaled(x)


def test_setup_of_modules_with_a_jitted_call() -> None:
    _check(_Twice(_Jitted))


class _Model(nn.Module):
    def setup(self) -> None:
        self.block = _NamedBlock()
        self.scale = jnp.arange(1.0, 5.0)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.block(x) * self.scale


@onnx_function
class _NamedBlock(nn.Module):
    def setup(self) -> None:
        self.layers = [_Table(), _Table()]

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.layers[1](self.layers[0](x))


def test_arrays_from_setup_have_names() -> None:
    model = _Model()
    variables = model.init(jax.random.key(0), _X)
    names = ["layers.0.table", "layers.1.table"]
    # The arrays of a bound module are constants.
    exported = to_onnx(model.bind(variables), [_X.shape])
    assert "scale" in {value.name for value in exported.graph.initializer}
    (function,) = exported.functions
    constants = {n.output[0] for n in function.node if n.op_type == "Constant"}
    assert constants >= set(names)
    # Otherwise, ``setup`` is a part of the program.
    exported = to_onnx(lambda x: model.apply(variables, x), [_X.shape])
    (function,) = exported.functions
    assert list(function.input) == ["x", *names]


def test_an_export_leaves_a_bound_module_as_it_was() -> None:
    model = _Twice(_Own)
    keys = {"params": jax.random.key(0), "noise": jax.random.key(1)}
    variables = model.init(keys, _X)
    bound = model.bind(variables, rngs=keys)
    to_onnx(bound, [_X.shape], prng_mode="threefry")
    expected = model.bind(variables, rngs=keys)(_X)
    np.testing.assert_array_equal(bound(_X), expected)


@onnx_function
class _WrongHeads(nn.Module):
    heads: int = 3

    def setup(self) -> None:
        self.query = nn.Dense(4)
        if 4 % self.heads:
            raise ValueError(f"4 is not divisible by {self.heads} heads")
        self.out = nn.Dense(4)

    def __call__(self, x: jax.Array, negate: bool = False) -> jax.Array:
        x = self.out(self.query(x))
        return jnp.where(negate, -x, x)


@pytest.mark.parametrize("flags", [None, {"negate": False}])
def test_an_error_in_setup_reaches_the_user(flags: dict[str, bool] | None) -> None:
    with pytest.raises(ValueError, match="4 is not divisible by 3 heads"):
        to_onnx(
            lambda x, **flags: _WrongHeads().apply({}, x, **flags),
            [_X.shape],
            input_params=flags,
        )


class _Counted(nn.Module):
    def setup(self) -> None:
        self.count = self.variable("statistics", "count", lambda: jnp.zeros(()))

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + self.count.value


@onnx_function
class _WithUnusedModule(nn.Module):
    def setup(self) -> None:
        self.unused = _Counted()

    def __call__(self, x: jax.Array) -> jax.Array:
        return x * 2


def test_setup_of_an_unused_module_does_not_run() -> None:
    def program(x: jax.Array) -> Any:
        return _WithUnusedModule().apply({}, x, mutable=["statistics"])

    assert len(jax.tree.leaves(program(jnp.asarray(_X)))) == 1
    assert len(to_onnx(program, [_X.shape]).graph.output) == 1
