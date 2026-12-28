# tests/extra_tests/converter/test_onnx_function_calls.py

"""Calls of ``@onnx_function`` targets behave as they do in JAX."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from contextvars import ContextVar
import functools
import gc
import sys
from typing import Any, NamedTuple
import weakref

import equinox as eqx
from flax import linen as nn
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import UnfaithfulExportError, onnx_function, to_onnx
from tests.extra_tests.helpers.runtime import assert_runs_match_jax
from jax2onnx.plugins import plugin_system
from jax2onnx.plugins.flax import _module_state
from jax2onnx.plugins.plugin_system import PLUGIN_REGISTRY

_X = np.asarray([0.5, 2.0], dtype=np.float32)


def _check(program: Callable[..., Any], *inputs: Any) -> onnx.ModelProto:
    """Export ``program`` and compare the model with JAX."""
    inputs = inputs or (_X,)
    copies = [jnp.asarray(value) for value in inputs]
    expected = [np.asarray(leaf) for leaf in jax.tree.leaves(program(*copies))]
    model = to_onnx(program, [value.shape for value in inputs], prng_mode="threefry")
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    used = {value.name for value in session.get_inputs()}
    feeds = {f"in_{index}": value for index, value in enumerate(inputs)}
    actual = session.run(None, {k: v for k, v in feeds.items() if k in used})
    assert len(actual) == len(expected)
    for ours, theirs in zip(actual, expected):
        assert ours.shape == theirs.shape and ours.dtype == theirs.dtype
        np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-6)
    return model


def _names(model: onnx.ModelProto) -> list[str]:
    return sorted(function.name for function in model.functions)


# ------------------------------------------------------------------ Which callable


@onnx_function
def _block(x: jax.Array) -> jax.Array:
    return jnp.sin(x) * 2


@onnx_function
def _loss(x: jax.Array) -> jax.Array:
    return jnp.sum(jnp.sin(x) ** 2)


_ALIAS = _block
_TABLE = {"block": _block}


class _Tool:
    def __init__(self, factor: float) -> None:
        self.factor = factor

    @onnx_function
    def step(self, x: jax.Array) -> jax.Array:
        return jnp.cos(x) * self.factor

    @staticmethod
    @onnx_function
    def fixed(x: jax.Array) -> jax.Array:
        return jnp.cos(x) + 3


def _plain(x: jax.Array) -> jax.Array:
    return jnp.tan(x) + 5


_LATER = onnx_function(_plain)


@pytest.mark.parametrize(
    "call, name",
    [
        (lambda x: _block(x), "_block"),
        (lambda x: _ALIAS(x), "_block"),
        (lambda x: _TABLE["block"](x), "_block"),
        (lambda x: functools.partial(_block)(x), "_block"),
        (lambda x: jax.jit(_block)(x), "_block"),
        (lambda x: _LATER(x), "_plain"),
        (lambda x: _Tool(3.0).step(x), "step"),
        (lambda x: _Tool.fixed(x), "fixed"),
        (jax.vmap(_loss), "_loss"),
    ],
    ids=[
        "name",
        "alias",
        "table",
        "partial",
        "jit",
        "later",
        "method",
        "static",
        "map",
    ],
)
def test_every_reference_to_a_function_keeps_its_boundary(
    call: Callable[[jax.Array], jax.Array], name: str
) -> None:
    assert _names(_check(call, _X.reshape(1, 2))) == [name]


def test_local_functions_and_lambdas_are_functions() -> None:
    def scaled(factor: float) -> Callable[[jax.Array], jax.Array]:
        @onnx_function
        def local(x: jax.Array) -> jax.Array:
            return jnp.sin(x) * factor

        return local

    twice, thrice = scaled(2.0), scaled(3.0)
    shifted = onnx_function(lambda x: jnp.cos(x) + 1)

    model = _check(lambda x: shifted(thrice(twice(x))))

    assert _names(model) == ["_lambda_", "local", "local"]
    # The names are not in any module. Earlier versions failed in every later export.
    assert _names(_check(lambda x: _block(x))) == ["_block"]


def test_a_class_that_is_defined_again_is_a_function_again() -> None:
    def define(factor: float) -> type[nnx.Module]:
        @onnx_function
        class Scale(nnx.Module):
            def __call__(self, x: jax.Array) -> jax.Array:
                return jnp.sin(x) * factor

        return Scale

    first, second = define(2.0)(), define(3.0)()
    assert _names(_check(lambda x: second(first(x)))) == ["Scale", "Scale"]


class _Tanh(nnx.Module):
    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.tanh(x)


@onnx_function
class _Shifted(_Tanh):
    def __call__(self, x: jax.Array) -> jax.Array:
        return super().__call__(x) + 1


@onnx_function
class _Inherits(_Tanh):
    pass


@pytest.mark.parametrize("kind", [_Shifted, _Inherits])
@pytest.mark.parametrize(
    "take",
    [
        lambda layer: layer.__call__,
        lambda layer: functools.partial(type(layer).__call__, layer),
        lambda layer: functools.partial(nnx.jit(type(layer).__call__), layer),
        lambda layer: functools.partial(nnx.remat(type(layer).__call__), layer),
        lambda layer: jax.vmap(layer.__call__),
    ],
    ids=["bound", "from the class", "jit", "remat", "vmap"],
)
def test_the_call_of_a_class_can_be_taken_before_the_export(
    kind: type[nnx.Module], take: Callable[[Any], Callable[[jax.Array], jax.Array]]
) -> None:
    call = take(kind())
    assert _names(_check(lambda x: call(x) * 2)) == [kind.__name__]


@pytest.mark.parametrize(
    "transform",
    [
        nn.remat,
        nn.jit,
        lambda kind: nn.vmap(
            kind, variable_axes={"params": None}, split_rngs={"params": False}
        ),
    ],
    ids=["remat", "jit", "vmap"],
)
def test_flax_linen_can_transform_a_class_that_inherits_its_call(
    transform: Callable[[type[nn.Module]], type[nn.Module]],
) -> None:
    class Layer(nn.Module):
        @nn.compact
        def __call__(self, x: jax.Array) -> jax.Array:
            return jnp.tanh(nn.Dense(2)(x))

    @onnx_function
    class First(Layer):
        pass

    @onnx_function
    class Second(First):
        pass

    x = np.ones((3, 2), np.float32)
    for kind in (First, Second):
        layer = transform(kind)()
        variables = layer.init(jax.random.key(0), x)
        model = _check(lambda x: layer.apply(variables, x) + 1, x)
        assert _names(model) == [kind.__name__]


def test_a_wrapper_of_a_decorated_call_keeps_its_effect() -> None:
    @onnx_function
    class Doubled(_Shifted):
        # The wrapper receives the attributes of what it wraps.
        @functools.wraps(_Shifted.__call__)
        def __call__(self, x: jax.Array) -> jax.Array:
            return super().__call__(x) * 2

    layer = Doubled()
    assert _names(_check(lambda x: layer(x))) == ["Doubled", "_Shifted"]


def test_functions_with_the_same_name_keep_their_own_settings() -> None:
    def define(namespace: str) -> Callable[[jax.Array], jax.Array]:
        return onnx_function(_named, unique=True, namespace=namespace)

    def _named(x: jax.Array) -> jax.Array:
        return jnp.sin(x)

    first = define("first")

    def _named(x: jax.Array) -> jax.Array:  # noqa: F811
        return jnp.sin(x)

    second = define("second")
    model = _check(lambda x: first(second(first(x))))
    assert sorted(function.domain for function in model.functions) == [
        "first._named.unique",
        "second._named.unique",
    ]


def test_a_function_that_every_call_decorates_again_is_forgotten() -> None:
    values: weakref.WeakSet[Any] = weakref.WeakSet()

    def layer(x: jax.Array) -> jax.Array:
        value = _Triple()
        values.add(value)

        @onnx_function(unique=True)
        def scaled(x: jax.Array) -> jax.Array:
            return value(x)

        return scaled(x)

    # Both calls have a function of their own, but the functions do the same.
    assert _names(_check(lambda x: layer(layer(x)))) == ["scaled"]
    entries = len(PLUGIN_REGISTRY)
    for _ in range(20):
        layer(_X)
    gc.collect()
    assert len(PLUGIN_REGISTRY) == entries and not values


def test_a_class_can_be_forgotten() -> None:
    layers = [onnx_function(type("Forgotten", (_Triple,), {}))()]
    reference = weakref.ref(type(layers[0]))
    assert _names(_check(lambda x: layers[0](x) + 1)) == ["Forgotten"]
    layers.clear()
    gc.collect()
    assert reference() is None
    assert _names(_check(lambda x: _block(x))) == ["_block"]


def test_a_function_can_be_forgotten_at_the_end_of_a_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    function = onnx_function(lambda x: x * 3)
    errors: list[Any] = []
    monkeypatch.setattr(sys, "unraisablehook", errors.append)
    # Python clears the globals of modules while some functions still exist.
    monkeypatch.setattr(plugin_system, "_DECORATED_TARGETS", None)
    del function
    gc.collect()
    assert not errors


class _Triple:
    def __call__(self, x: jax.Array) -> jax.Array:
        return x * 3


def _triple(x: jax.Array) -> jax.Array:
    return x * 3


@pytest.mark.parametrize(
    "call",
    [
        staticmethod(_triple),
        classmethod(lambda cls, x: x * 3),
        property(lambda self: _triple),
        nnx.jit(lambda self, x: x * 3),
        _Triple(),
    ],
    ids=["static method", "class method", "property", "jit", "object"],
)
def test_every_kind_of_method_can_be_the_call_of_a_class(call: Any) -> None:
    layer = onnx_function(type("Triple", (nnx.Module,), {"__call__": call}))()
    assert _names(_check(lambda x: layer(x) + 1)) == ["Triple"]
    np.testing.assert_allclose(layer(_X), _X * 3)  # The class is as it was before.


_KINDS = pytest.mark.parametrize("kind", [object, nnx.Module, eqx.Module])


@_KINDS
def test_an_inherited_call_is_one_function(kind: type) -> None:
    class Base(kind):
        def __call__(self, x: jax.Array) -> jax.Array:
            return x * 3

    class Child(Base):
        pass

    class Grandchild(Child):
        pass

    class Extended(Base):
        def __call__(self, x: jax.Array) -> jax.Array:
            return super().__call__(x) + 1

    # The base class is not the first one.
    layers = [onnx_function(marked)() for marked in (Grandchild, Child, Base, Extended)]
    names = [_names(_check(lambda x: layer(x) + 1)) for layer in layers]
    assert names == [["Grandchild"], ["Child"], ["Base"], ["Base", "Extended"]]


@_KINDS
def test_an_inherited_call_is_the_one_that_python_finds(kind: type) -> None:
    class Base(kind):
        def __call__(self, x: jax.Array) -> jax.Array:
            return x * 3

    @onnx_function
    class Marked(Base):
        pass

    class Extended(Base):
        def __call__(self, x: jax.Array) -> jax.Array:
            return super().__call__(x) + 1

    class Both(Marked, Extended):
        pass

    layer = Both()
    assert _names(_check(lambda x: layer(x) * 2)) == ["Marked"]


@_KINDS
def test_a_class_without_a_call_does_not_get_one(kind: type) -> None:
    @onnx_function
    class Marked(kind):
        pass

    class Base(kind):
        def __call__(self, x: jax.Array) -> jax.Array:
            return x * 3

    class Both(Marked, Base):
        pass

    assert "__call__" not in vars(Marked)
    layer = Both()
    assert not _names(_check(lambda x: layer(x) * 2))


def test_a_dropped_decorator_result_still_marks_the_function() -> None:
    onnx_function(_marked_by_a_statement)
    assert _names(_check(lambda x: _marked_by_a_statement(x))) == [
        "_marked_by_a_statement"
    ]


def _marked_by_a_statement(x: jax.Array) -> jax.Array:
    return jnp.sin(x) + 7


def test_the_exported_function_itself_is_the_main_graph() -> None:
    model = _check(_block)
    assert [node.op_type for node in model.graph.node] == ["Sin", "Mul"]
    assert not model.functions


def test_outside_of_an_export_a_function_is_plain_python() -> None:
    assert _plain.__doc__ == _LATER.__doc__ and _LATER.__name__ == "_plain"
    assert _LATER(_X).tolist() == _plain(_X).tolist()
    assert str(jax.make_jaxpr(_LATER)(_X)) == str(jax.make_jaxpr(_plain)(_X))


def test_wrong_targets_are_explained() -> None:
    with pytest.raises(TypeError, match="write it below @staticmethod"):
        onnx_function(staticmethod(_plain))
    with pytest.raises(TypeError, match="of type _Tool. Decorate its class"):
        onnx_function(_Tool(1.0))


# ------------------------------------------------------------ Arguments and results


class _Pair(NamedTuple):
    first: jax.Array
    second: jax.Array


@onnx_function
def _options(
    x: jax.Array,
    count: int,
    mode: str = "sin",
    scale: float = 2.0,
    function: Any = jnp.cos,
    extra: Any = None,
    *,
    shift: Any = None,
) -> jax.Array:
    y = jnp.sin(x) if mode == "sin" else function(x)
    y = sum([y] * count, start=y) * scale
    return y + (0 if shift is None else shift) + (0 if extra is None else 1)


@pytest.mark.parametrize(
    "call",
    [
        lambda x: _options(x, 1),
        lambda x: _options(x, 2, "cos", scale=3, extra="yes"),
        lambda x: _options(x, 0, mode="other", function=jnp.tan, shift=x),
        lambda x: _options(count=3, x=x),
        lambda x: _options(np.ones(2, np.float32), 1) + x,
    ],
)
def test_arguments_keep_their_python_values(
    call: Callable[[jax.Array], jax.Array],
) -> None:
    assert _names(_check(call)) == ["_options"]


@onnx_function
def _affine(weights: dict[str, Any], x: jax.Array) -> jax.Array:
    return x * weights["w"] + weights["b"][0]


def test_arrays_in_containers_are_inputs_of_a_shared_function() -> None:
    layers = [{"w": _X + step, "b": [_X * step]} for step in range(1, 4)]

    def program(x: jax.Array) -> jax.Array:
        for layer in layers:
            x = _affine(layer, x)
        return _affine({"w": x, "b": (x,)}, x)

    (function,) = _check(program).functions
    assert list(function.input) == ["weights.w", "weights.b.0", "x"]


def test_rules_for_derivatives_and_batches_do_not_separate_calls() -> None:
    batched = jax.custom_batching.custom_vmap(jnp.sin)
    batched.def_vmap(lambda _, axes, x: (jnp.sin(x), axes[0]))
    forward = jax.custom_jvp(jnp.cos)
    forward.defjvp(lambda x, dx: (jnp.cos(x[0]), dx[0]))
    reverse = jax.custom_vjp(jnp.tanh)
    reverse.defvjp(lambda x: (jnp.tanh(x), None), lambda _, dy: (dy,))

    @onnx_function
    def ruled(x: jax.Array) -> jax.Array:
        return batched(forward(reverse(x)))

    assert len(_check(lambda x: ruled(x) + ruled(x + 1)).functions) == 1


def _same_after_optimizations(x: jax.Array) -> dict[str, jax.Array]:
    values = {"sine": jnp.sin(x), "same": jnp.sin(x), "input": x, "cosine": jnp.cos(x)}
    return {
        name: value if name == "sine" else value.reshape(1, 2)[0]
        for name, value in values.items()
    }


@pytest.mark.parametrize(
    "result, names",
    [
        (lambda x: (jnp.sin(x), x + 1), ["out_0", "out_1"]),
        (lambda x: {"b": x + 1, "a": (x, x * 2)}, ["b", "a.0", "a.1"]),
        (lambda x: _Pair(x + 1, x * 2), ["first", "second"]),
        (lambda x: (x, x, jnp.ones(2)), ["out_0", "out_1", "out_2"]),
        (_same_after_optimizations, ["sine", "same", "input", "cosine"]),
        (lambda x: [x + 1, None, 3, "text"], ["out_0"]),
    ],
    ids=["tuple", "dictionary", "named", "unchanged", "optimized", "mixed"],
)
def test_results_keep_their_structure(
    result: Callable[[jax.Array], Any], names: list[str]
) -> None:
    returned: list[Any] = []

    @onnx_function
    def function(x: jax.Array) -> Any:
        return result(x)

    def program(x: jax.Array) -> Any:
        returned.append(function(x))
        return [leaf for leaf in jax.tree.leaves(returned[-1]) if leaf is not str]

    if names == ["out_0"]:
        _check(lambda x: function(x)[0] * function(x)[2])
        return
    model = _check(program)
    assert list(model.functions[0].output) == names
    assert jax.tree.structure(returned[-1]) == jax.tree.structure(result(_X))


def test_dictionaries_keep_the_order_of_their_entries() -> None:
    @onnx_function
    def weighted(parts: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return {key: part * index for index, (key, part) in enumerate(parts.items())}

    def program(x: jax.Array) -> jax.Array:
        results = weighted({"z": x, "a": x + 1, "m": x + 2})
        assert list(results) == ["z", "a", "m"]
        return sum(part * 10**index for index, part in enumerate(results.values()))

    _check(program)
    _check(lambda x: weighted(OrderedDict(z=x, a=x + 1))["a"])


@pytest.mark.parametrize(
    "change",
    [
        lambda cache: cache.update(x=cache["x"] * 2),
        lambda cache: cache["layers"].append(cache["x"]),
        lambda cache: cache["layers"][0][1].pop("key"),
    ],
)
def test_an_argument_that_changes_in_place_is_refused(
    change: Callable[[dict[str, Any]], Any],
) -> None:
    @onnx_function
    def function(x: jax.Array, cache: dict[str, Any]) -> jax.Array:
        change(cache)
        return x + 1

    def program(x: jax.Array) -> Any:
        cache = {"x": x, "layers": [(1, {"key": x})]}
        return function(x, cache), cache

    with pytest.raises(UnfaithfulExportError, match="its argument 'cache' in place"):
        to_onnx(program, [_X.shape])


def test_a_function_can_change_a_copy_of_its_argument() -> None:
    @onnx_function
    def function(cache: dict[str, Any]) -> dict[str, Any]:
        cache = dict(cache)
        cache["x"] = cache["x"] * 2
        return cache

    _check(lambda x: function(function({"x": x, "pair": (x + 1, [x, None])})))


@jax.tree_util.register_pytree_node_class
class _Node:
    """A part of a tree that also knows the part above it."""

    def __init__(self, weight: jax.Array, below: tuple[_Node, ...] = ()) -> None:
        self.weight, self.below = weight, below
        self.above: _Node | None = None
        for node in below:
            node.above = self

    def tree_flatten(self) -> tuple[Any, None]:
        return (self.weight, self.below), None

    @classmethod
    def tree_unflatten(cls, _: None, parts: Any) -> _Node:
        return cls(*parts)


def test_the_parts_of_an_argument_can_refer_to_each_other() -> None:
    @onnx_function
    def total(node: _Node, x: jax.Array) -> jax.Array:
        return sum((total(part, x) for part in node.below), node.weight * x)

    _check(lambda x: total(_Node(x + 1, (_Node(x * 2), _Node(x - 1))), x))


def test_a_function_without_an_array_result_adds_no_node() -> None:
    @onnx_function
    def report(x: jax.Array) -> None:
        assert x.shape == (2,)

    def program(x: jax.Array) -> jax.Array:
        assert report(x) is None
        return x + 1

    assert [node.op_type for node in _check(program).graph.node] == ["Add"]


# ---------------------------------------------------------------- Transformations


@onnx_function
class _Layer(nnx.Module):
    def __init__(self, factor: float = 2.0) -> None:
        self.w = nnx.Param(jnp.full((2,), factor))

    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.sin(x) * self.w[...]


@pytest.mark.parametrize(
    "program",
    [
        jax.grad(lambda x: _loss(x)),
        jax.value_and_grad(lambda x: _loss(x)),
        jax.grad(jax.checkpoint(lambda x: _loss(x))),
        jax.hessian(lambda x: _loss(x)),
        lambda x: jax.jvp(_block, (x,), (x,)),
        lambda x: jax.vjp(_block, x)[1](x),
        lambda x: jax.vmap(jax.grad(_loss))(jnp.stack([x, x + 1])),
        lambda x: jax.grad(lambda y: _Layer()(y).sum())(x),
        lambda x: jax.jvp(
            lambda y: _options(y, 1, shift=jnp.arange(2)).sum(), (x,), (x,)
        ),
    ],
)
def test_derivatives(program: Callable[[jax.Array], Any]) -> None:
    _check(program)


@jax.custom_jvp
def _halved_gradient(x: jax.Array) -> jax.Array:
    return jnp.sin(x)


@_halved_gradient.defjvp
def _halved_gradient_jvp(primals: Any, tangents: Any) -> tuple[jax.Array, jax.Array]:
    ((x,), (tangent,)) = primals, tangents
    return _halved_gradient(x), tangent * jnp.cos(x) * (jnp.ones(x.shape) / 2)


@jax.custom_vjp
def _clipped_gradient(x: jax.Array) -> jax.Array:
    return x


_clipped_gradient.defvjp(
    lambda x: (x, jnp.zeros(())),
    lambda offset, gradient: (jnp.clip(gradient, -0.1, 0.1) + offset,),
)


@pytest.mark.parametrize("operation", [_halved_gradient, _clipped_gradient])
def test_own_derivative_rules_keep_the_precision_of_the_program(operation: Any) -> None:
    function = onnx_function(lambda x: operation(x) ** 2)
    model = _check(jax.grad(lambda x: function(x).sum()))
    types = {value.type.tensor_type.elem_type for value in model.graph.value_info}
    assert onnx.TensorProto.DOUBLE not in types


def test_a_batch_keeps_the_function() -> None:
    layer = _Layer()

    def program(x: jax.Array, y: jax.Array) -> Any:
        batched = jax.vmap(lambda a, b: layer(a) + _affine({"w": b, "b": [y]}, a))
        return batched(x, x + 1), jax.vmap(_loss, in_axes=1)(x)

    batch = np.arange(6, dtype=np.float32).reshape(3, 2) / 4
    assert _names(_check(program, batch, _X)) == ["_Layer", "_affine", "_loss"]


def test_collectives_inside_a_mapped_function() -> None:
    @onnx_function
    def centered(x: jax.Array) -> jax.Array:
        return x - jax.lax.pmean(x, "batch")

    batch = np.arange(6, dtype=np.float32).reshape(3, 2)
    _check(jax.vmap(lambda x: centered(x), axis_name="batch"), batch)


@pytest.mark.parametrize(
    "program",
    [
        lambda x: jax.lax.scan(lambda c, y: (_block(c), _loss(y)), x, x),
        lambda x: jax.lax.cond(x[0] > 0, _block, lambda y: y, x),
        lambda x: jax.lax.while_loop(
            lambda c: c[1] < 3, lambda c: (_block(c[0]), c[1] + 1), (x, 0)
        ),
        lambda x: jnp.zeros(jax.eval_shape(_block, x).shape) + x,
    ],
)
def test_control_flow(program: Callable[[jax.Array], Any]) -> None:
    _check(program)


def test_functions_call_themselves() -> None:
    @onnx_function
    def repeated(x: jax.Array, count: int) -> jax.Array:
        return x if count == 0 else jnp.sin(repeated(x, count - 1))

    @onnx_function
    class Tree(nnx.Module):
        def __init__(self, depth: int) -> None:
            self.child = Tree(depth - 1) if depth else None

        def __call__(self, x: jax.Array) -> jax.Array:
            return jnp.sin(x) if self.child is None else self.child(x) + x

    tree = Tree(2)
    assert _names(_check(lambda x: repeated(x, 2))) == ["repeated"] * 3
    assert _names(_check(lambda x: tree(x))) == ["Tree"] * 3


# ------------------------------------------------------- The moment of the call counts


_SETTINGS: dict[str, Any] = {"scale": 2.0}


@onnx_function
def _reads_settings(x: jax.Array) -> jax.Array:
    return x * _SETTINGS["scale"]


def test_an_exported_module_is_released() -> None:
    layers = [_Layer()]
    reference = weakref.ref(layers[0])
    assert to_onnx(lambda x: layers[0](x) + 1, [(2,)]).functions

    layers.clear()
    gc.collect()
    assert reference() is None


def test_a_call_uses_the_values_of_its_moment() -> None:
    layer = _Layer()
    original = layer.w[...]

    def program(x: jax.Array) -> Any:
        results = [layer(x), layer(x)]
        for weights in (np.asarray([5.0, 6.0], np.float32), original):
            layer.w.set_value(weights)
            results.append(layer(x))
        arrays = [np.asarray([4.0, last], np.float32) for last in (5.0, 5.0, 6.0)]
        for scale in (2.0, 3.0, *arrays):
            _SETTINGS["scale"] = scale
            results.append(_reads_settings(x))
        return results

    # Equal weights and equal arrays give the same function again.
    assert _names(_check(program)) == ["_Layer"] * 2 + ["_reads_settings"] * 4


@onnx_function
class _EquinoxLayer(eqx.Module):
    w: jax.Array

    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.sin(x) * self.w


def test_weights_can_be_results_of_the_program() -> None:
    def program(x: jax.Array) -> Any:
        layer = _Layer()
        layer.w[...] = x * 2

        @onnx_function
        def closure(y: jax.Array) -> jax.Array:
            return y + x

        return layer(x), _EquinoxLayer(x + 1)(x), closure(x * 3)

    functions = {function.name: function for function in _check(program).functions}
    assert list(functions["_Layer"].input) == ["x", "w"]
    assert list(functions["_EquinoxLayer"].input) == ["x", "w"]
    assert len(functions["closure"].input) == 2


def test_a_batch_of_models() -> None:
    def program(x: jax.Array) -> jax.Array:
        models = jax.vmap(lambda k: _EquinoxLayer(k * jnp.ones(2)))(x)
        return eqx.filter_vmap(lambda model, y: model(y), in_axes=(0, None))(models, x)

    assert _names(_check(program)) == ["_EquinoxLayer"]


def test_a_function_can_create_modules_and_variables() -> None:
    linear = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
    definition, state = nnx.split(linear)
    equinox_linear = eqx.nn.Linear(2, 2, key=jax.random.key(0))

    class Scaled(nnx.Module):
        def __init__(self, inner: nnx.Module, scale: Any) -> None:
            self.inner, self.scale = inner, nnx.Param(scale)

        def __call__(self, x: jax.Array) -> jax.Array:
            return self.inner(x) * self.scale[...]

    @onnx_function
    def variable(x: jax.Array) -> Any:
        return {"scale": nnx.Param(x * 2)}

    @onnx_function
    def new_state(x: jax.Array) -> Any:
        return jax.tree.map(lambda weight: weight * x[0], state)

    @onnx_function
    def around_a_known_module(x: jax.Array) -> Any:
        return Scaled(linear, x + 1)

    @onnx_function
    def equinox_module(x: jax.Array) -> Any:
        weight = equinox_linear.weight * x[0]
        return eqx.tree_at(lambda layer: layer.weight, equinox_linear, weight)

    def program(x: jax.Array) -> Any:
        scale = variable(x)["scale"]
        scale[...] = scale[...] + x  # The surrounding code can change it.
        scaled = around_a_known_module(x)
        assert scaled.inner is linear
        return (
            scale[...],
            nnx.merge(definition, new_state(x))(x),
            scaled(x),
            equinox_module(x)(x),
        )

    model = _check(program)
    assert {function.name: list(function.output) for function in model.functions} == {
        "variable": ["scale"],
        "new_state": ["bias", "kernel"],
        "around_a_known_module": ["scale"],
        "equinox_module": ["weight"],
    }


def test_a_function_can_return_a_module_that_it_changes() -> None:
    @onnx_function
    def updated(memory: _Memory, x: jax.Array) -> Any:
        return memory(x), memory, memory.cache

    def program(x: jax.Array) -> Any:
        memory = _Memory()
        y, same, cache = updated(memory, x)
        assert same is memory and cache is memory.cache
        return y, cache[...]

    _check(program, np.arange(8, dtype=np.float32).reshape(4, 2) / 3)


# -------------------------------------------------------------------- Module state


@onnx_function
class _Normalized(nnx.Module):
    def __init__(self) -> None:
        self.linear = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
        # Another axis than the last one uses the implementation of Flax.
        self.norm = nnx.BatchNorm(4, axis=0, rngs=nnx.Rngs(0))

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.norm(self.linear(x))


@onnx_function
class _Memory(nnx.Module):
    def __init__(self) -> None:
        self.cache = nnx.Cache(jnp.zeros(2))
        self.calls = 0

    def __call__(self, x: jax.Array) -> jax.Array:
        self.cache[...] = self.cache[...] * 0.5 + x[0]
        self.calls += 1
        return x * self.cache[...] + self.calls


@onnx_function
class _Noisy(nnx.Module):
    def __init__(self) -> None:
        self.rngs = nnx.Rngs(0)

    def __call__(self, x: jax.Array) -> jax.Array:
        return x * jax.random.bernoulli(self.rngs.noise(), 0.5, x.shape)


@onnx_function
class _Everything(nnx.Module):
    def __init__(self) -> None:
        self.block, self.memory, self.noise = _Normalized(), _Memory(), _Noisy()

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.noise(self.memory(self.block(x)) + self.memory(x))


@pytest.mark.parametrize("module", [_Normalized, _Memory, _Noisy, _Everything])
def test_functional_state_passes_through_functions(module: type[nnx.Module]) -> None:
    def program(x: jax.Array) -> Any:
        graph, state = nnx.split(module())
        model = nnx.merge(graph, state)
        first = model(x)
        second = model(x + 1)
        changing = nnx.All(
            nnx.Not(nnx.RngKey), nnx.Any(nnx.BatchStat, nnx.Cache, nnx.RngCount)
        )
        return first, second, jax.tree.leaves(nnx.state(model, changing))

    _check(program, np.arange(8, dtype=np.float32).reshape(4, 2) / 3)


@pytest.mark.parametrize("module", [_Normalized, _Memory, _Noisy, _Everything])
def test_new_state_goes_through_functions_to_the_next_run(
    module: type[nnx.Module],
) -> None:
    generator = np.random.default_rng(0)
    inputs = [generator.normal(size=(4, 2)).astype(np.float32) for _ in range(3)]
    model = assert_runs_match_jax(
        module, inputs, prng_mode="threefry", rtol=1e-4, atol=1e-4
    )
    assert len(model.graph.input) > 1


def test_unread_state_is_not_a_result_of_the_function() -> None:
    @onnx_function
    class Recorder(nnx.Module):
        def __call__(self, x: jax.Array) -> jax.Array:
            y = jnp.sin(x)
            self.sow(nnx.Intermediate, "features", jnp.exp(y))
            return y * 2

    stored = Recorder()
    (function,) = _check(lambda x: stored(x)).functions
    assert [node.op_type for node in function.node if node.op_type != "Constant"] == [
        "Sin",
        "Mul",
    ]

    def reads_it(x: jax.Array) -> Any:
        model = Recorder()
        return model(x), nnx.pop(model, nnx.Intermediate)["features"][0]

    (function,) = _check(reads_it).functions
    assert len(function.output) == 2


_CURRENT_MEMORY: ContextVar[_Memory] = ContextVar("current_memory")


@onnx_function
def _uses_current_memory(x: jax.Array) -> jax.Array:
    return _CURRENT_MEMORY.get()(x)


def test_a_function_can_change_a_module_that_it_does_not_hold() -> None:
    def create() -> Callable[[jax.Array], Any]:
        stored = _Memory()

        def stored_result(x: jax.Array) -> jax.Array:
            token = _CURRENT_MEMORY.set(stored)
            try:
                return _uses_current_memory(x)
            finally:
                _CURRENT_MEMORY.reset(token)

        return lambda x: (nnx.clone(stored)(x), stored_result(x))

    # The exported function holds the module, so its new state is not lost.
    model = assert_runs_match_jax(create, [_X, _X + 1, _X])
    assert len(model.graph.output) == 4


def test_the_export_time_grows_with_the_number_of_calls_only() -> None:
    @onnx_function
    class Block(nnx.Module):
        def __init__(self, rngs: nnx.Rngs) -> None:
            self.linear = nnx.Linear(2, 2, rngs=rngs)
            self.dropout = nnx.Dropout(0.5, rngs=rngs)

        def __call__(self, x: jax.Array) -> jax.Array:
            return self.dropout(self.linear(x))

    rngs = nnx.Rngs(0)
    blocks = [Block(rngs) for _ in range(12)]
    for block in blocks:
        block.eval()
    watched: list[int] = []
    original = _module_state.StateChanges.watch

    def watch(changes: Any, names: Any) -> None:
        original(changes, names)
        watched.append(len(changes._variables))

    def program(x: jax.Array) -> jax.Array:
        for block in blocks:
            x = block(x)
        return x

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_module_state.StateChanges, "watch", watch)
        model = to_onnx(program, [(4, 2)])
    assert len(model.functions) == 12
    # Every call looks at the variables of its own block.
    assert len(watched) == 13 and max(watched[1:]) == 4
