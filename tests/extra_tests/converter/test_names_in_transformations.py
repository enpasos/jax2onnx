# tests/extra_tests/converter/test_names_in_transformations.py

"""Transformations such as ``jax.jit`` do not change the names in a model."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial
from typing import Any

import equinox as eqx
from flax import linen, nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from jax2onnx import StateInput, onnx_function, to_onnx

_SHAPE = (3, 4)
_X = np.ones(_SHAPE, np.float32)


def _nodes(graph: Any) -> Iterator[str]:
    """The nodes of a graph or function, and those in the bodies of its nodes."""
    for node in graph.node:
        if node.op_type != "Constant":
            yield node.name
        for attribute in node.attribute:
            if attribute.HasField("g"):
                yield from _nodes(attribute.g)


def _names(model: onnx.ModelProto) -> tuple[list[str], set[str], list[list[str]]]:
    """The nodes and weights of a model, and the nodes of its functions."""
    weights = {tensor.name for tensor in model.graph.initializer}
    functions = [list(_nodes(function)) for function in model.functions]
    return list(_nodes(model.graph)), weights, functions


def _run(module: Callable[..., Any], x: jax.Array) -> Any:
    return module(x)


def _bound(call: Callable[..., Any], model: Any) -> Callable[..., Any]:
    return lambda x: call(model, x)


class _Block(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.first, self.second = (nnx.Linear(4, 4, rngs=rngs) for _ in range(2))
        self.scale = nnx.Param(jnp.ones((1, 4)))

    def __call__(self, x: jax.Array) -> jax.Array:
        with jax.named_scope("attention"):
            y = jnp.tanh(self.first(x)) * self.scale[...]
        return self.second(y) + x


class _Net(nnx.Module):
    def __init__(self, call: Callable[..., Any] = _run, block: Any = _Block) -> None:
        rngs = nnx.Rngs(0)
        self.blocks = nnx.List([block(rngs) for _ in range(2)])
        self.head = nnx.Linear(4, 4, rngs=rngs)
        self.call = call

    def __call__(self, x: jax.Array) -> jax.Array:
        for block in self.blocks:
            x = self.call(block, x)
        return jnp.sin(self.head(x))


_Function = onnx_function(type("_Function", (_Block,), {}))
_CompiledNet = type("_CompiledNet", (_Net,), {"__call__": nnx.jit(_Net.__call__)})


@pytest.mark.parametrize("block", [_Block, _Function])
@pytest.mark.parametrize(
    "program",
    [
        lambda block: _Net(nnx.jit(_run), block),
        lambda block: _Net(nnx.remat(_run), block),
        lambda block: _Net(nnx.jit(nnx.remat(_run)), block),
        lambda block: nnx.jit(_Net(block=block)),
        lambda block: _CompiledNet(block=block),
        lambda block, call=nnx.jit(_run): _bound(call, _Net(block=block)),
        lambda block, call=nnx.jit(_run): _bound(call, _Net(nnx.remat(_run), block)),
    ],
    ids=[
        "jit of a part",
        "remat of a part",
        "jit and remat of a part",
        "jit of the model",
        "jit of __call__",
        "jit of a function",
        "remat inside jit",
    ],
)
def test_flax_nnx(program: Callable[[Any], Any], block: Any) -> None:
    nodes, weights, functions = _names(to_onnx(_Net(block=block), [_SHAPE]))
    assert "blocks.1/attention/first/Gemm_0" in nodes or "blocks.1" in nodes
    transformed = _names(to_onnx(program(block), [_SHAPE]))
    assert transformed[0] == nodes and transformed[1] >= weights
    # Equal calls share a function if its weights are inputs.
    assert all(names in functions for names in transformed[2])


class _LinenBlock(linen.Module):
    @linen.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        with jax.named_scope("attention"):
            y = jnp.tanh(linen.Dense(4, name="first")(x))
        return linen.Dense(4, name="second")(y) + x


_LinenFunction = onnx_function(type("_LinenFunction", (_LinenBlock,), {}))


@onnx_function
class _LinenClass(linen.Module):
    @linen.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.tanh(linen.Dense(4, name="first")(x)) + x


class _Inherited(_LinenBlock):
    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.tan(super().__call__(x))


class _LinenNet(linen.Module):
    transform: Callable[[Any], Any]
    block: Any = _LinenBlock

    @linen.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.transform(self.block)(name="block")(x)
        return jnp.sin(linen.Dense(4, name="head")(x))


@pytest.mark.parametrize("block", [_LinenBlock, _LinenFunction])
@pytest.mark.parametrize("transform", [linen.jit, linen.remat])
def test_flax_linen(transform: Callable[[Any], Any], block: Any) -> None:
    plain, part = _LinenNet(lambda module: module, block), _LinenNet(transform, block)
    variables = plain.init(jax.random.key(0), _X)
    names = _names(to_onnx(plain.bind(variables), [_SHAPE]))
    assert "block/attention/first/Gemm_0" in names[0] or "block" in names[0]
    whole = transform(_LinenNet)(lambda module: module, block)
    for program in (
        lambda x: part.apply(variables, x),
        lambda x: whole.apply(variables, x),
        lambda x: jax.jit(plain.apply)(variables, x),
    ):
        transformed = _names(to_onnx(program, [_SHAPE]))
        assert transformed[0] == names[0] and transformed[1] >= names[1]
        assert transformed[2] == names[2]


class _Stage(linen.Module):
    """Its parts have the same names as the stages of a model."""

    block: Any

    def setup(self) -> None:
        self.layers = [self.block() for _ in range(2)]

    def __call__(self, x: jax.Array) -> jax.Array:
        for layer in self.layers:
            x = layer(x)
        return jnp.sin(x)


def _equal_layers(transform: Callable[[Any], Any]) -> Iterator[linen.Module]:
    """Models with several layers of one class, which ``transform`` returned."""

    class Methods(linen.Module):
        def setup(self) -> None:
            self.first, self.second = linen.Dense(4), linen.Dense(4)

        @transform
        def encode(self, x: jax.Array) -> jax.Array:
            return jnp.tanh(self.first(x))

        @transform
        def __call__(self, x: jax.Array) -> jax.Array:
            return self.second(self.encode(x))

    class Method(Methods):
        def __call__(self, x: jax.Array) -> jax.Array:
            return self.second(self.encode(x)) + x

    class Model(linen.Module):
        layer: Callable[[], Any]

        def setup(self) -> None:
            self.layers = [self.layer() for _ in range(2)]
            self.last = self.layer()

        def __call__(self, x: jax.Array) -> jax.Array:
            for layer in (*self.layers, self.last):
                x = layer(x)
            return jnp.tan(x)

    block, function = transform(_LinenBlock), transform(_LinenClass)
    stage = transform(_Stage)
    for layer in (
        block,
        function,
        transform(_Inherited),
        Methods,
        Method,
        lambda: stage(block),
        lambda: stage(function),
    ):
        yield Model(layer)
        yield layer()


@pytest.mark.parametrize(
    "transform",
    [linen.jit, linen.remat, lambda target: linen.jit(linen.remat(target))],
    ids=["jit", "remat", "jit and remat"],
)
def test_equal_linen_layers_share_a_class(transform: Callable[[Any], Any]) -> None:
    models = zip(_equal_layers(lambda target: target), _equal_layers(transform))
    for plain, model in models:
        variables = plain.init(jax.random.key(0), _X)
        for keys in ({}, {"rngs": {"dropout": jax.random.key(0)}}):
            names, transformed = (
                _names(to_onnx(partial(module.apply, variables, **keys), [_SHAPE]))
                for module in (plain, model)
            )
            assert transformed[0] == names[0] and transformed[1] >= names[1]
            # Flax compiles equal layers once, and JAX keeps the result.
            assert all(function in names[2] for function in transformed[2])


@pytest.mark.parametrize("block", [_LinenBlock, _Inherited])
def test_parts_with_the_name_of_their_module(block: Callable[[], Any]) -> None:
    model = _Stage(lambda: _Stage(block))
    variables = model.init(jax.random.key(0), _X)
    names = ["attention/first/Gemm_0", "attention/Tanh_0", "second/Gemm_0", "Add_0"]
    if block is _Inherited:
        names.append("Tan_0")
    for _ in range(2):
        names = [f"layers_{index}/{name}" for index in range(2) for name in names]
        names.append("Sin_0")
    assert _names(to_onnx(model.bind(variables), [_SHAPE]))[0] == names


class _Wrapper(linen.Module):
    layers_0: linen.Module  # Parts of a stage have this name, too.

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.layers_0(x)


@pytest.mark.parametrize("transform", [lambda target: target, linen.jit, linen.remat])
def test_a_linen_model_with_a_single_part(transform: Callable[[Any], Any]) -> None:
    """The names are those of the part, because all layers belong to it."""
    wrap = transform(_Wrapper)
    for part in (
        _Stage(lambda: _Stage(_LinenBlock)),
        _Stage(lambda: _Stage(_LinenClass)),
        _LinenClass(),
        _LinenEncoder(),
    ):
        alone = part.init(jax.random.key(0), _X)
        nodes, weights, functions = _names(to_onnx(part.bind(alone), [_SHAPE]))
        for model in (wrap(part), wrap(wrap(part))):
            variables = model.init(jax.random.key(0), _X)
            for program in (
                model.bind(variables),
                partial(model.apply, variables),
                lambda x: model.apply({"params": variables["params"]}, x),
            ):
                names = _names(to_onnx(program, [_SHAPE]))
                assert names[0] == nodes and names[1] >= weights
                assert all(function in functions for function in names[2])


def _call_each(layers: list[Any], x: jax.Array) -> jax.Array:
    for layer in layers:
        x = layer(x)
    return x


class _LayersInLists(linen.Module):
    """Its layers do not belong to the sequences that ``call`` can create for them."""

    call: Callable[[list[Any], jax.Array], jax.Array]

    @linen.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.call([linen.Dense(4), linen.relu, _LinenBlock()], x)
        return self.call([linen.LayerNorm(), _LinenBlock(), linen.tanh], x)


@pytest.mark.parametrize("transform", [lambda target: target, linen.jit, linen.remat])
def test_a_linen_sequence_adds_no_name(transform: Callable[[Any], Any]) -> None:
    sequence = transform(linen.Sequential)
    plain = _LayersInLists(_call_each)
    variables = plain.init(jax.random.key(0), _X)
    nodes, weights, _ = _names(to_onnx(plain.bind(variables), [_SHAPE]))
    assert {"Dense_0/Gemm_0", "Relu_0", "_LinenBlock_1/second/Gemm_0"} <= set(nodes)
    for call in (
        lambda layers, x: sequence(layers)(x),
        lambda layers, x: linen.Sequential([sequence(layers[:2]), layers[2]])(x),
    ):
        model = _LayersInLists(call)
        names = _names(to_onnx(model.bind(variables), [_SHAPE]))
        assert names[0] == nodes and names[1] >= weights


def test_a_linen_sequence_with_a_name_or_weights_of_its_own() -> None:
    class Model(linen.Module):
        @linen.compact
        def __call__(self, x: jax.Array) -> jax.Array:
            x = linen.Sequential([linen.Dense(4), linen.tanh], name="mlp")(x)
            return linen.Sequential([lambda x: linen.Dense(4)(x), linen.relu])(x)

    model = Model()
    variables = model.init(jax.random.key(0), _X)
    nodes, weights, _ = _names(to_onnx(model.bind(variables), [_SHAPE]))
    own = ["Sequential_0/Dense_0/Gemm_0", "Sequential_0/Relu_0"]
    assert nodes == ["mlp/Dense_0/Gemm_0", "mlp/Tanh_0", *own]
    assert {"Dense_0.kernel", "Sequential_0.Dense_0.kernel"} <= weights


def test_flax_linen_without_the_scopes_for_profiles() -> None:
    model = _LinenNet(lambda module: module)
    variables = model.init(jax.random.key(0), _X)
    names = _names(to_onnx(model.bind(variables), [_SHAPE]))
    with linen.override_named_call(False):
        assert _names(to_onnx(model.bind(variables), [_SHAPE])) == names


def test_a_layer_has_its_name_once() -> None:
    """Its class can call a layer of Flax, and a plugin can leave the call to Flax."""

    class Activated(linen.Dense):
        def __call__(self, x: jax.Array) -> jax.Array:
            return jnp.tanh(super().__call__(x))

    class Model(linen.Module):
        @linen.compact
        def __call__(self, x: jax.Array) -> jax.Array:
            x = linen.LayerNorm(name="norm")(x, mask=jnp.ones_like(x, bool))
            return Activated(4, name="dense")(x)

    model = Model()
    variables = model.init(jax.random.key(0), _X)
    nodes = _names(to_onnx(model.bind(variables), [_SHAPE]))[0]
    assert nodes[-2:] == ["dense/Gemm_0", "dense/Tanh_0"]
    assert "norm/Sub_0" in nodes and not any("norm/norm" in name for name in nodes)


class _EqxBlock(eqx.Module):
    first: eqx.nn.Linear
    second: eqx.nn.Linear

    def __call__(self, x: jax.Array) -> jax.Array:
        with jax.named_scope("attention"):
            y = jnp.tanh(self.first(x))
        return self.second(y) + x


class _EqxNet(eqx.Module):
    blocks: list[_EqxBlock]
    head: eqx.nn.Linear
    call: Callable[..., Any]

    def __call__(self, x: jax.Array) -> jax.Array:
        for block in self.blocks:
            x = self.call(block, x)
        return jnp.sin(self.head(x))


_CompiledEqxNet = type(
    "_CompiledEqxNet", (_EqxNet,), {"__call__": eqx.filter_jit(_EqxNet.__call__)}
)


def _eqx_net(call: Callable[..., Any] = _run, kind: Any = _EqxNet) -> Any:
    keys = jax.random.split(jax.random.key(0), 5)
    layers = [eqx.nn.Linear(4, 4, key=key) for key in keys]
    blocks = [_EqxBlock(*layers[:2]), _EqxBlock(*layers[2:4])]
    return kind(blocks, layers[4], call)


@pytest.mark.parametrize(
    "program",
    [
        lambda: _eqx_net(eqx.filter_jit(_run)),
        lambda: _eqx_net(eqx.filter_checkpoint(_run)),
        lambda: _eqx_net(eqx.filter_jit(eqx.filter_checkpoint(_run))),
        lambda: eqx.filter_jit(_eqx_net()),
        lambda: jax.jit(_bound(_run, _eqx_net())),
        lambda: _eqx_net(kind=_CompiledEqxNet),
        lambda: _bound(eqx.filter_jit(_run), _eqx_net()),
    ],
    ids=[
        "jit of a part",
        "checkpoint of a part",
        "jit and checkpoint of a part",
        "filter_jit of the model",
        "jax.jit of the model",
        "jit of __call__",
        "jit of a function",
    ],
)
def test_equinox(program: Callable[[], Any]) -> None:
    names = _names(to_onnx(jax.vmap(_eqx_net()), [_SHAPE]))
    assert "blocks.1/attention/first/Gemm_0" in names[0]
    transformed = _names(to_onnx(jax.vmap(program()), [_SHAPE]))
    assert transformed[0] == names[0] and transformed[1] >= names[1]


def _three_blocks() -> _Block:
    """Three blocks whose weights are stacked."""
    keys = jax.random.split(jax.random.key(0), 3)
    return nnx.vmap(lambda key: _Block(nnx.Rngs(key)))(keys)


def _nodes_with_state(program: Callable[..., Any]) -> list[str]:
    """The nodes of ``program`` if all of its weights are declared as state."""
    weights = filter(eqx.is_inexact_array, jax.tree.leaves(program))
    state = [StateInput(weight, f"w{index}") for index, weight in enumerate(weights)]
    return _names(to_onnx(program, [_SHAPE], state=state))[0]


@pytest.mark.parametrize("transform", [nnx.jit, nnx.remat])
def test_weights_that_are_state(transform: Callable[[Any], Any]) -> None:
    for block in (_Block, _Function):
        nodes = _names(to_onnx(_Net(block=block), [_SHAPE]))[0]
        assert _nodes_with_state(_Net(transform(_run), block)) == nodes

    def layer(weights: dict[str, jax.Array], x: jax.Array) -> jax.Array:
        return jnp.tanh(x @ weights["w"])

    def model(weights: dict[str, dict[str, jax.Array]], x: jax.Array) -> jax.Array:
        x = transform(layer)(weights["encoder"], x)
        return transform(layer)(weights["decoder"], x)

    weights = {"encoder": {"w": jnp.eye(4)}, "decoder": {"w": jnp.eye(4) + 1}}
    assert _nodes_with_state(jax.tree_util.Partial(model, weights)) == [
        "encoder/Gemm_0",
        "encoder/Tanh_0",
        "decoder/Gemm_0",
        "decoder/Tanh_0",
    ]


def test_vmap_over_modules() -> None:
    net = _Net(nnx.vmap(_run))
    net.blocks = nnx.List([_three_blocks()])
    scopes = {name.rpartition("/")[0] for name in _names(to_onnx(net, [_SHAPE]))[0]}
    part = {"", "/attention", "/attention/first", "/second"}
    assert scopes == {"", "head", *(f"blocks.0{scope}" for scope in part)}


def test_one_compiled_function_for_two_modules() -> None:
    call = nnx.jit(_run)
    rngs = nnx.Rngs(0)
    encoder, decoder = nnx.Linear(4, 4, rngs=rngs), nnx.Linear(4, 4, rngs=rngs)
    model = to_onnx(lambda x: call(decoder, call(encoder, x)), [_SHAPE])
    assert _names(model)[0] == ["encoder/Gemm_0", "decoder/Gemm_0"]


def test_loops_and_branches() -> None:
    def step(x: jax.Array, block: _Block) -> jax.Array:
        return block(x)

    class Model(nnx.Module):
        def __init__(self) -> None:
            self.layers = _three_blocks()
            self.last = _Block(nnx.Rngs(0))

        def __call__(self, x: jax.Array) -> jax.Array:
            carry = nnx.Carry
            x = nnx.scan(step, in_axes=(carry, 0), out_axes=carry)(x, self.layers)
            return nnx.cond(x[0, 0] > 0, _run, lambda _, x: x, self.last, x)

    nodes = _names(to_onnx(Model(), [_SHAPE]))[0]
    for name in (
        "layers/Loop_0",
        "layers/scan_loop_0/attention/first/Gemm_0",
        "layers/scan_loop_0/Add_0",
        "last/If_0",
        "last/cond_then_0/attention/first/Gemm_0",
        "last/cond_then_0/Add_0",
    ):
        assert name in nodes


def test_loop_over_linen_layers() -> None:
    class Step(linen.Module):
        @linen.compact
        def __call__(self, x: jax.Array, _: None) -> tuple[jax.Array, None]:
            return _LinenBlock(name="block")(x), None

    class Model(linen.Module):
        has_head: bool

        @linen.compact
        def __call__(self, x: jax.Array) -> Any:
            axes, rngs = {"params": 0}, {"params": True}
            layers = linen.scan(
                linen.remat(Step), variable_axes=axes, split_rngs=rngs, length=3
            )
            x = layers(name="layers")(x, None)[0]
            return linen.Dense(4, name="head")(x) if self.has_head else x

    for module, scope in ((Model(True), "layers/block/"), (Model(False), "")):
        variables = module.init(jax.random.key(0), _X)
        nodes = _names(to_onnx(module.bind(variables), [_SHAPE]))[0]
        assert nodes[0] == "Loop_0"
        assert f"scan_loop_0/{scope}attention/first/Gemm_0" in nodes
        assert f"scan_loop_0/{scope}Add_0" in nodes


class _LinenEncoder(linen.Module):
    def setup(self) -> None:
        self.block = _LinenBlock()

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.block(x)

    def encode(self, x: jax.Array) -> jax.Array:
        return jnp.tanh(self(x))


@pytest.mark.parametrize("transform", [linen.jit, linen.remat])
def test_linen_methods_and_functions(transform: Callable[[Any], Any]) -> None:
    class Model(linen.Module):
        @linen.compact
        def __call__(self, x: jax.Array) -> jax.Array:
            x = _LinenEncoder(name="encoder").encode(x)
            x = transform(_run)(_LinenBlock(name="block"), x)
            return linen.RNN(linen.SimpleCell(4), name="rnn")(x[None])

    module = Model()
    variables = module.init(jax.random.key(0), _X)
    nodes = _names(to_onnx(module.bind(variables), [_SHAPE]))[0]
    for name in (
        "encoder/block/second/Gemm_0",
        "encoder.encode/Tanh_0",
        "block/second/Gemm_0",
        "rnn/scan_loop_0/SimpleCell_0/h/Gemm_0",
    ):
        assert name in nodes
    assert not any("_run" in name or "scan_fn" in name for name in nodes)


@jax.jit
def _activation(x: jax.Array) -> jax.Array:
    return jnp.tanh(x) + 1


def test_functions_under_jit() -> None:
    weights = {"encoder": {"w": jnp.eye(4)}, "decoder": {"w": jnp.eye(4) + 1}}

    def layer(weights: dict[str, jax.Array], x: jax.Array) -> jax.Array:
        return jnp.tanh(x @ weights["w"])

    def model(x: jax.Array) -> jax.Array:
        for part in weights.values():
            x = jax.jit(layer)(part, x)
        return x

    layers = [
        "encoder/Gemm_0",
        "encoder/Tanh_0",
        "decoder/Gemm_0",
        "decoder/Tanh_0",
    ]
    for program, names in (
        # A function adds its name, unless it is the whole program ...
        (lambda x: _activation(x * 2), ["Mul_0", *_prefixed("_activation")]),
        (_activation, _prefixed("")),
        (eqx.filter_jit(_activation), _prefixed("")),
        (lambda x: _activation(_activation(x)), [*_prefixed(""), "Tanh_1", "Add_1"]),
        # ... or reads weights, whose places say more.
        (model, layers),
        (jax.jit(model), layers),
    ):
        assert _names(to_onnx(program, [_SHAPE]))[0] == names


def _prefixed(function: str) -> list[str]:
    prefix = f"{function.strip('_')}/" if function else ""
    return [f"{prefix}Tanh_0", f"{prefix}Add_0"]


class _Recurrent(nnx.Module):
    def __init__(self) -> None:
        rngs = nnx.Rngs(0)
        self.rnn = nnx.RNN(nnx.SimpleCell(4, 4, rngs=rngs))
        self.head = nnx.Linear(4, 4, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.head(self.rnn(x))


def test_program_with_random_keys() -> None:
    model = _Recurrent()
    names = _names(to_onnx(model, [(2, 3, 4)]))
    assert "rnn/cell/Loop_0" in names[0]
    compiled = _names(to_onnx(_bound(nnx.jit(_run), model), [(2, 3, 4)]))
    assert compiled[0] == names[0]


@onnx_function
class _Nested(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.block, self.function = _Block(rngs), _Function(rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return nnx.remat(_run)(self.function, nnx.remat(_run)(self.block, x))


def test_transformations_inside_functions() -> None:
    plain, copied = (_Net(call, _Nested) for call in (_run, nnx.jit(_run)))
    names, same = (_names(to_onnx(net, [_SHAPE])) for net in (plain, copied))
    assert "block/attention/first/Gemm_0" in names[2][0] and "function" in names[2][0]
    assert same[0] == names[0] and all(nodes in names[2] for nodes in same[2])
