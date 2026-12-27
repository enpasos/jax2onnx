# tests/extra_tests/converter/test_readable_names.py

"""Nodes, weights and values carry the names that the program gives them."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Mapping
import importlib
from pathlib import Path
import re
from types import ModuleType, SimpleNamespace
from typing import Any

import equinox as eqx
from flax import linen, nnx
from flax.nnx import bridge
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
import pytest

from jax2onnx import StateInput, onnx_function, to_onnx
from jax2onnx.converter import source_names


class _Block(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.norm = nnx.LayerNorm(4, rngs=rngs)
        self.linear = nnx.Linear(4, 4, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + jnp.tanh(self.linear(self.norm(x)))


class _Net(nnx.Module):
    def __init__(self) -> None:
        rngs = nnx.Rngs(0)
        self.blocks = nnx.List([_Block(rngs) for _ in range(2)])
        self.head = nnx.Linear(4, 2, rngs=rngs)
        self.scale = nnx.Param(jnp.asarray([2.0, 3.0]))
        self._table = np.arange(8, dtype=np.float32).reshape(4, 2)

    def __call__(self, x: jax.Array) -> jax.Array:
        for block in self.blocks:
            x = block(x)
        with jax.named_scope("output"):
            y = self.head(x) * self.scale[...]
        return checkpoint_name(y, "logits") + x @ self._table


_Function = onnx_function(type("_Function", (_Block,), {}))


class _Dense(linen.Module):
    @linen.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return linen.Dense(2, name="head")(linen.relu(linen.Dense(3)(x)))


def _weights(model: onnx.ModelProto) -> list[str]:
    return [tensor.name for tensor in model.graph.initializer]


def _nodes(model: onnx.ModelProto) -> list[str]:
    return [node.name for node in model.graph.node]


def _scopes(model: onnx.ModelProto) -> list[str]:
    """The scopes of the nodes, without repetitions."""
    return list(dict.fromkeys(name.rpartition("/")[0] for name in _nodes(model)))


def test_flax_nnx() -> None:
    model = to_onnx(_Net(), [("B", 4)])
    assert {
        "blocks.0.norm.scale",
        "blocks.0.linear.kernel",
        "blocks.1.linear.bias",
        "head.kernel",
        "scale",
    } <= set(_weights(model))
    nodes = _nodes(model)
    assert "blocks.0/linear/Gemm_0" in nodes and "blocks.1/linear/Gemm_0" in nodes
    assert "blocks.1/Tanh_0" in nodes and "output/head/Gemm_0" in nodes
    assert "logits" in {name for node in model.graph.node for name in node.output}


def test_flax_linen() -> None:
    module = _Dense()
    variables = module.init(jax.random.key(0), jnp.ones((1, 4)))
    for program in (lambda x: module.apply(variables, x), module.bind(variables)):
        model = to_onnx(program, [("B", 4)])
        assert _nodes(model) == ["Dense_0/Gemm_0", "Relu_0", "head/Gemm_0"]
        assert _weights(model) == [
            "Dense_0.kernel",
            "Dense_0.bias",
            "head.kernel",
            "head.bias",
        ]


class _Encoder(linen.Module):
    def setup(self) -> None:
        self.dense = linen.Dense(4)
        self.norm = linen.BatchNorm(use_running_average=True)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.shift(self.norm(x)) * 2

    def shift(self, x: jax.Array) -> jax.Array:
        return self._scaled(self.dense(x)) + 1

    def _scaled(self, x: jax.Array) -> jax.Array:
        return x / 3


class _Repeated(linen.Module):
    """Three layers in one lax.scan."""

    @linen.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        layers = linen.scan(
            lambda layer, x, _: (layer(x), None),
            variable_axes={"params": 0},
            split_rngs={"params": True},
            length=3,
        )
        return layers(_Dense(name="layers"), x[:, :2], None)[0]


def test_methods_and_statistics_of_flax_linen() -> None:
    x = jnp.ones((2, 4))
    encoder, repeated = _Encoder(), _Repeated()
    first, second = (
        module.init(jax.random.key(0), x) for module in (encoder, repeated)
    )

    model = to_onnx(lambda x: encoder.apply(first, x), [("B", 4)])
    assert _scopes(model) == ["norm", "shift/dense", "shift", ""]
    assert {"norm.scale", "norm.mean", "dense.kernel"} <= set(_weights(model))
    method = to_onnx(encoder.bind(first).shift, [("B", 4)])
    assert _scopes(method) == ["shift/dense", "shift"]

    loop = to_onnx(lambda x: repeated.apply(second, x), [("B", 4)]).graph.node[-1]
    [body] = [attribute.g for attribute in loop.attribute if attribute.HasField("g")]
    scopes = {node.name.rpartition("/")[0] for node in body.node}
    assert scopes == {"scan_loop_0", "scan_loop_0/Dense_0", "scan_loop_0/head"}

    # All layers belong to one part of this model, so its name tells nothing.
    model = linen.Sequential([encoder])
    third = model.init(jax.random.key(0), x)
    assert set(third) == {"params", "batch_stats"}
    wrapped = to_onnx(model.bind(third), [("B", 4)])
    assert _scopes(wrapped) == ["norm", "shift/dense", "shift", ""]
    assert {"norm.scale", "norm.mean", "dense.kernel"} <= set(_weights(wrapped))

    # The class names tell two models apart.
    both = to_onnx(lambda x: repeated.apply(second, encoder.apply(first, x)), [(2, 4)])
    assert {"_Encoder/shift/dense", "_Repeated"} <= set(_scopes(both))
    assert {"first.dense.kernel", "second.layers.head.kernel"} <= set(_weights(both))


class _Bridged(nnx.Module):
    """A Flax NNX model with Flax Linen layers."""

    def __init__(self) -> None:
        def layer(module: linen.Module) -> nnx.Module:
            bridged = bridge.ToNNX(module, rngs=nnx.Rngs(0))
            return bridge.lazy_init(bridged, jnp.ones((2, 4)))

        self.first = nnx.Linear(4, 4, rngs=nnx.Rngs(0))
        self.layers = nnx.List([layer(_Encoder()) for _ in range(2)])
        self.last = layer(linen.Dense(4, name="last"))

    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.first(x)
        for layer in self.layers:
            x = layer(x)
        return self.last(x)


def test_flax_linen_layers_in_flax_nnx() -> None:
    model = to_onnx(_Bridged(), [("B", 4)])
    assert _scopes(model) == [
        "first",
        *(
            f"layers.{index}{name}"
            for index in range(2)
            for name in ("/norm", "/shift/dense", "/shift", "")
        ),
        "last",
    ]
    assert {"layers.1.dense.kernel", "last.kernel"} <= set(_weights(model))


def test_equinox() -> None:
    mlp = eqx.nn.MLP(4, 2, 3, depth=1, key=jax.random.key(0))
    model = to_onnx(jax.vmap(mlp), [("B", 4)])
    assert _weights(model)[:3] == [
        "layers.0.weight",
        "layers.0.bias",
        "layers.1.weight",
    ]
    assert "layers.1/Gemm_0" in _nodes(model)


class _Wrapper:
    """A plain Python object that passes its input to a model."""

    def __init__(self, model: Callable[..., Any]) -> None:
        self.model = model

    def __call__(self, x: jax.Array) -> Any:
        return self.model(x)


class _WrapperModule(nnx.Module):
    def __init__(self, model: Callable[..., Any]) -> None:
        self.model = model

    def __call__(self, x: jax.Array) -> Any:
        return self.model(x * TABLES["scale"] + TABLES["shift"])


TABLES = {"scale": np.arange(4.0, 8.0), "shift": np.arange(4.0)}


def test_names_leave_out_the_objects_around_a_model() -> None:
    net = _Net()
    model = to_onnx(net, [("B", 4)])
    for wrapped in (_Wrapper(_Wrapper(net)), lambda x: net(x)):
        same = to_onnx(wrapped, [("B", 4)])
        assert _nodes(same) == _nodes(model) and _weights(same) == _weights(model)

    # Arrays that the wrapper reads from elsewhere change nothing.
    scaled = to_onnx(_Wrapper(_WrapperModule(net)), [("B", 4)])
    assert set(_scopes(scaled)) == {"TABLES", *_scopes(model)}
    assert set(_weights(scaled)) >= {"TABLES.scale", "TABLES.shift", "head.kernel"}

    # A decorated class that no name is left for is called like its function.
    function = to_onnx(_Wrapper(_Function(nnx.Rngs(0))), [("B", 4)])
    assert _nodes(function) == ["_Function_0"]


def test_names_tell_layers_and_models_apart() -> None:
    rngs = nnx.Rngs(0)
    layers = [nnx.Linear(4, 4, rngs=rngs) for _ in range(2)]
    encoder, decoder = _Block(rngs), _Block(rngs)
    for program, scopes in (
        (lambda x: encoder.linear(x), {"linear"}),
        (lambda x: layers[1](layers[0](x)), {"layers.0", "layers.1"}),
        (
            lambda x: decoder(encoder(x)),
            {"encoder", "encoder/linear", "decoder/linear", "decoder/norm"},
        ),
    ):
        model = to_onnx(program, [("B", 4)])
        assert scopes <= set(_scopes(model))
        modules = {scope.replace("/", ".") for scope in scopes}
        assert all(
            f"{module}.kernel" in _weights(model)
            for module in modules
            if module.endswith("linear") or module[-1].isdecimal()
        )


def test_modules_with_the_same_name_inside_each_other() -> None:
    rngs = nnx.Rngs(0)
    inner = nnx.Sequential(lambda x: jnp.tanh(x), nnx.Linear(4, 4, rngs=rngs))
    model = to_onnx(
        nnx.Sequential(nnx.Sequential(inner, jnp.sin), nnx.Linear(4, 4, rngs=rngs)),
        [("B", 4)],
    )
    assert _nodes(model) == [
        "layers.0/layers.0/Tanh_0",
        "layers.0/layers.0/layers.1/Gemm_0",
        "layers.0/Sin_0",
        "layers.1/Gemm_0",
    ]


def test_the_nodes_of_a_layer_are_numbered_from_zero() -> None:
    """The result of a node can have the name of the operator, too."""
    rngs = nnx.Rngs(0)
    model = nnx.Sequential(
        nnx.Conv(2, 2, (3, 3), rngs=rngs),
        nnx.BatchNorm(2, use_running_average=True, rngs=rngs),
        lambda x: nnx.max_pool(x, (2, 2)),
        lambda x: jax.lax.cumsum(x, axis=1),
    )
    nodes = _nodes(to_onnx(model, [("B", 8, 8, 2)]))
    names = {"layers.0/Conv_0", "layers.1/BatchNormalization_0", "MaxPool_0"}
    assert names | {"CumSum_0"} <= set(nodes)


def test_nodes_of_the_optimizer_keep_the_scope() -> None:
    """The optimizer changes two operators and calculates the maximum with two nodes."""

    def function(x: jax.Array, n: jax.Array) -> tuple[jax.Array, jax.Array]:
        with jax.named_scope("Multiplier"):
            x = jax.nn.silu(x)
        with jax.named_scope("ReshapeLayer"):
            x = x.reshape(x.shape[0], 1, x.shape[1])
        with jax.named_scope("counter"):
            return x, jnp.maximum(n, 1)

    with jax.enable_x64():
        model = to_onnx(
            function, [("B", "T"), jax.ShapeDtypeStruct((2,), jnp.int64)], opset=24
        )
    assert [node.name for node in model.graph.node] == [
        "Multiplier/Swish_0",
        "ReshapeLayer/Unsqueeze_0",
        "counter/Less_0",
        "counter/Where_0",
    ]
    assert "ReshapeLayer/axes" in _weights(model)


class _Noisy(nnx.Module):
    def __init__(self) -> None:
        self.net = _Net()

    def __call__(self, x: jax.Array) -> jax.Array:
        with jax.named_scope("noise"):
            x += jax.random.normal(jax.random.key(0), x.shape[1:])
        return self.net(x)


def test_names_in_a_program_with_random_numbers() -> None:
    model = to_onnx(_Noisy(), [("B", 4)], prng_mode="threefry")
    scopes = _scopes(to_onnx(_Net(), [("B", 4)]))
    assert {"noise", "noise/normal", *scopes} == set(_scopes(model))


@onnx_function
class _Layers(eqx.Module):
    layers: list[eqx.nn.Linear]

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.layers[1](self.layers[0](x))


class _Head(eqx.Module):
    body: _Layers
    head: eqx.nn.Linear

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.head(self.body(x))


def test_declared_state_keeps_the_names_of_nodes_and_functions() -> None:
    first, second, third = (
        eqx.nn.Linear(4, 4, key=key) for key in jax.random.split(jax.random.key(0), 3)
    )
    program = _Head(_Layers([first, second]), third)
    state = [
        StateInput(array, f"array_{index}")
        for index, array in enumerate(jax.tree.leaves(program))
    ]
    plain, stateful = (to_onnx(program, [(4,)], state=x) for x in (None, state))
    assert {"body", "head/Gemm_0"} <= set(_nodes(plain))
    assert _nodes(stateful) == _nodes(plain)
    [function], [same] = plain.functions, stateful.functions
    assert "layers.1/Gemm_0" in [node.name for node in function.node]
    assert [node.name for node in same.node if node.op_type == "Gemm"] == [
        node.name for node in function.node if node.op_type == "Gemm"
    ]


@onnx_function
def _halves(x: jax.Array) -> dict[str, jax.Array]:
    return {"left": x[:2], "right": x[2:]}


@onnx_function
def _shift(x: jax.Array, by: jax.Array) -> jax.Array:
    return x + by


def test_calls_of_functions_name_their_results() -> None:
    weights = {"decoder": {"offset": jnp.arange(2.0)}}

    def program(x: jax.Array) -> jax.Array:
        with jax.named_scope("encoder"):
            first, second = _halves(x), _halves(x + 1)
        y = _shift(first["right"], weights["decoder"]["offset"])
        return y * second["left"]

    model = to_onnx(program, [(4,)])
    calls = {n.name: list(n.output) for n in model.graph.node if n.domain}
    assert calls == {
        "encoder/_halves": ["encoder/_halves/left", "encoder/_halves/right"],
        "encoder/_halves_1": ["encoder/_halves_1/left", "encoder/_halves_1/right"],
        "decoder/_shift": ["decoder/_shift/out_0"],
    }


@onnx_function
class _LinenLayer(linen.Module):
    @linen.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return x + linen.Dense(4)(x)


class _LinenModel(linen.Module):
    def setup(self) -> None:
        self.first = _LinenLayer()
        self.gain = self.param("gain", lambda _: jnp.arange(4.0))

    @onnx_function
    def encode(self, x: jax.Array) -> jax.Array:
        return self.first(x) * self.gain

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.encode(x)


def test_functions_of_linen_modules_have_relative_names() -> None:
    module = _LinenModel()
    variables = module.init(jax.random.key(0), jnp.ones(4))
    model = to_onnx(lambda x: 2 * module.apply(variables, x), [("B", 4)])
    [encode, layer] = model.functions
    assert "encode" in _nodes(model)
    assert "first" in [node.name for node in encode.node]
    assert "Dense_0/Gemm_0" in [node.name for node in layer.node]
    names = {
        name for function in model.functions for n in function.node for name in n.output
    }
    assert {"gain", "Dense_0.kernel", "Dense_0.bias"} <= names


def test_weights_in_containers_and_closures() -> None:
    params = {"w": jnp.eye(4), "layers": [jnp.arange(4.0)]}

    def apply(weights: Any, x: jax.Array) -> jax.Array:
        return x @ weights["w"] + weights["layers"][0]

    assert _weights(to_onnx(lambda x: apply(params, x), [("B", 4)]))[:2] == [
        "w",
        "layers.0",
    ]
    bound = jax.tree_util.Partial(apply, params)
    assert _weights(to_onnx(bound, [("B", 4)]))[0].endswith("w")


class _Agent:
    """A plain Python object that holds a model."""

    __slots__ = ("_policy", "options")

    def __init__(self) -> None:
        self._policy = nnx.Linear(4, 2, rngs=nnx.Rngs(0))
        self.options = SimpleNamespace(bias=np.arange(2, dtype=np.float32))

    def act(self, x: jax.Array) -> jax.Array:
        return self._policy(x) + self.options.bias


def test_weights_in_python_objects() -> None:
    model = to_onnx(_Agent().act, [("B", 4)])
    assert _weights(model)[:3] == ["_policy.kernel", "_policy.bias", "options.bias"]


@pytest.mark.parametrize(
    "labels",
    [
        np.asarray(["cat", "dog"]),
        np.asarray(["cat", None], dtype=object),
        np.asarray(["2026-01-01", "2026-01-02"], dtype="datetime64[D]"),
        np.asarray([(1, 0.5), (2, 1.5)], dtype=[("id", int), ("size", float)]),
    ],
    ids=["texts", "objects", "dates", "records"],
)
def test_an_array_without_numbers_is_not_a_weight(labels: np.ndarray) -> None:
    # The scale is an array of the same shape that JAX converts to float32.
    classifier = SimpleNamespace(labels=labels, scale=np.asarray([1.5, 2.5]))
    model = to_onnx(lambda x: x * classifier.scale, [("B", 2)])
    assert _weights(model)[0] == "classifier.scale"


def test_the_names_of_converted_weights_need_one_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversions = []
    convert = source_names._converted

    def counted(array: np.ndarray, like: np.ndarray) -> np.ndarray:
        conversions.append(array)
        return convert(array, like)

    monkeypatch.setattr(source_names, "_converted", counted)
    table = np.random.default_rng(0).normal(size=(50, 4))
    weights = [row.copy() for row in table]

    def program(x: jax.Array) -> jax.Array:
        for weight in weights:
            x = x * weight
        return x

    names = _weights(to_onnx(program, [("B", 4)]))
    assert names[:50] == [f"weights.{index}" for index in range(50)]
    assert len(conversions) <= 4 * len(weights)


class _Double:
    def __call__(self, x: jax.Array) -> jax.Array:
        return x * 2


class _CallsAnObject(nnx.Module):
    __call__ = _Double()


def test_module_whose_call_is_an_object() -> None:
    doubles = [_CallsAnObject()]
    assert _nodes(to_onnx(lambda x: doubles[0](x), [(3,)])) == ["doubles.0/Mul_0"]


MEAN = np.asarray([0.1, 0.2, 0.3, 0.4], np.float32)
constants = ModuleType("constants")
constants.STD = np.asarray([1.0, 2.0, 3.0, 4.0], np.float32)  # type: ignore[attr-defined]


class _Normalized(nnx.Module):
    OFFSET = np.asarray([1.0, 3.0], np.float32)

    def __init__(self) -> None:
        self.head = nnx.Linear(4, 2, rngs=nnx.Rngs(0))

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.head(self.normalize(x)) + self.OFFSET

    def normalize(self, x: jax.Array) -> jax.Array:
        return (x - MEAN) / constants.STD


def test_global_variables_and_class_attributes() -> None:
    model = to_onnx(_Normalized(), [("B", 4)])
    assert _weights(model)[:5] == ["MEAN", "STD", "head.kernel", "head.bias", "OFFSET"]
    assert {"Sub_0", "Div_0", "head/Gemm_0", "Add_0"} <= set(_nodes(model))


def _shift_of_file(mean: np.ndarray) -> Callable[[jax.Array], jax.Array]:
    file = ModuleType("shift")
    file.MEAN = mean  # type: ignore[attr-defined]
    exec("def shift(x):\n    return x * 2 + MEAN", vars(file))
    return vars(file)["shift"]  # type: ignore[no-any-return]


def test_different_arrays_with_the_same_path() -> None:
    first, second = np.asarray([[1.0, 2.0]]), np.asarray([[30.0, 50.0]])
    params = {"a.b": first, "a": {"b": second}}
    shifts = [_shift_of_file(first), _shift_of_file(second)]

    def of_dictionary(x: jax.Array) -> jax.Array:
        return x * params["a.b"] + params["a"]["b"]

    def of_files(x: jax.Array) -> jax.Array:
        return shifts[1](shifts[0](x))

    x = np.asarray([[1.0, 2.0], [3.0, 4.0]], np.float32)
    for program, names in (
        (of_dictionary, {"a.b", "a.b_1"}),
        (of_files, {"MEAN", "MEAN_1"}),
    ):
        model = to_onnx(program, [("B", 2)])
        assert names <= set(_weights(model))
        session = ort.InferenceSession(model.SerializeToString())
        (result,) = session.run(None, {"in_0": x})
        np.testing.assert_allclose(result, np.asarray(program(x)), rtol=1e-6)


class _Options(dict[str, Any]):
    """A configuration that answers an unknown name with a KeyError."""

    def __getattr__(self, name: str) -> Any:
        return self[name]


class _Unloaded:
    """An object that raises an error for everything that is asked of it."""

    @property
    def __class__(self) -> Any:
        raise RuntimeError("not loaded")


def test_objects_that_cannot_be_inspected() -> None:
    options = _Options(weight=jnp.arange(4.0), unloaded=_Unloaded())
    unloaded = options.unloaded
    model = to_onnx(lambda x: (unloaded, x @ options.weight)[1], [("B", 4)])
    assert _weights(model)[0] == "options.weight"


def test_the_search_runs_no_code_of_the_program() -> None:
    calls: list[str] = []

    class ClassProperty:
        def __get__(self, instance: object, owner: type) -> Any:
            calls.append("class property")

    class Settings(dict[str, Any]):
        def items(self) -> Any:
            calls.append("items")
            return super().items()

        def __len__(self) -> int:
            calls.append("len")
            return super().__len__()

    class Remote(Mapping[str, Any]):
        table = ClassProperty()

        def __getattr__(self, name: str) -> Any:
            calls.append(name)

        def __getitem__(self, key: str) -> Any:
            calls.append(key)

        def __iter__(self) -> Iterator[str]:
            calls.append("iter")
            return iter(["weight"])

        def __len__(self) -> int:
            return 1

        def __call__(self) -> None:
            pass

    remote, settings = Remote(), Settings(weight=jnp.arange(4.0))
    weight = settings["weight"]
    model = to_onnx(lambda x: (remote, settings, x @ weight)[2], [("B", 4)])
    assert _weights(model)[0] in {"weight", "settings.weight"}
    assert calls == []


def test_internal_names_of_packages_are_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "site-packages"
    folder.mkdir()
    (folder / "installed_layers.py").write_text(
        "class Layer:\n"
        "    def __init__(self, first, second):\n"
        "        self.weight, self._weight = first, second\n"
        "    def __call__(self, x):\n"
        "        return x @ self.weight @ self._weight\n"
    )
    monkeypatch.syspath_prepend(str(folder))
    package = importlib.import_module("installed_layers")
    layer = package.Layer(jnp.eye(4), jnp.arange(4.0))
    assert _weights(to_onnx(lambda x: layer(x), [("B", 4)])) == [
        "layer.weight",
        "const_0",
    ]


def test_functions() -> None:
    rngs = nnx.Rngs(0)
    blocks = [_Function(rngs), _Function(rngs)]
    model = to_onnx(lambda x: blocks[1](blocks[0](x)), [("B", 4)])
    assert _nodes(model) == ["blocks.0", "blocks.1"]
    for function in model.functions:
        assert function.name == "_Function" and list(function.input) == ["x"]
        assert "linear/Gemm_0" in [node.name for node in function.node]
        outputs = {name for node in function.node for name in node.output}
        assert {"norm.scale", "linear.kernel"} <= outputs


def _graphs(graph: Any) -> Iterator[tuple[Any, list[str]]]:
    """Each graph with the names that it defines itself."""
    defined = [name for node in graph.node for name in node.output if name]
    if isinstance(graph, onnx.GraphProto):
        defined += [value.name for value in graph.input]
        inputs = {value.name for value in graph.input}
        defined += [t.name for t in graph.initializer if t.name not in inputs]
    yield graph, defined
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("g"):
                yield from _graphs(attribute.g)


def _loops(x: jax.Array) -> Any:
    def outer(carry: jax.Array, y: jax.Array) -> Any:
        inner, _ = jax.lax.scan(lambda c, _: (jnp.sin(c) + y, None), carry, None, 2)
        return jax.lax.cond(y[0] > 0, jnp.cos, jnp.sin, inner), y * 2

    return jax.lax.scan(outer, x[0], x)


@pytest.mark.parametrize("program", [_Net, lambda: _loops], ids=["model", "loops"])
def test_names_are_unique_and_repeatable(program: Callable[[], Any]) -> None:
    models = [to_onnx(program(), [("B", 4)]) for _ in range(2)]
    texts = [onnx.printer.to_text(model.graph) for model in models]
    assert re.sub(r"\d{10,}", "", texts[0]) == re.sub(r"\d{10,}", "", texts[1])
    everything: list[str] = []
    for graph, defined in _graphs(models[0].graph):
        names = [node.name for node in graph.node]
        assert max(Counter(names).values()) == 1
        for name, node in zip(names, graph.node):
            assert re.fullmatch(rf"(.+/)?{node.op_type}_[0-9]+", name)
        everything += defined
    # A body can read the values around it, so no name may occur twice.
    assert max(Counter(everything).values()) == 1
