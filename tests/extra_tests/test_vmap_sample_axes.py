# tests/extra_tests/test_vmap_sample_axes.py

"""Batching rules must keep the mapped axis apart from each sample's own axes."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx

_FLOAT, _INT, _BOOL = np.float32, np.int32, np.bool_


def _values(rng, shape, dtype):
    if dtype is _FLOAT:
        return rng.uniform(0.5, 2.0, size=shape).astype(np.float32)
    if dtype is _INT:
        return rng.integers(1, 5, size=shape).astype(np.int32)
    return np.asarray(rng.random(size=shape) > 0.5)


def _batched(rng, sample_shapes, dtypes, in_axes, batch=3):
    inputs = []
    for shape, dtype, axis in zip(sample_shapes, dtypes, in_axes):
        shape = list(shape)
        if axis is not None:
            shape.insert(axis % (len(shape) + 1), batch)
        inputs.append(_values(rng, shape, dtype))
    return inputs


def _check(source, inputs):
    expected = np.asarray(source(*[jnp.asarray(x) for x in inputs]))
    model = to_onnx(source, [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in inputs])
    onnx.checker.check_model(model, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    declared = [tuple(value.shape) for value in session.get_inputs()]
    assert declared == [x.shape for x in inputs]
    (actual,) = session.run(
        None, dict(zip([value.name for value in session.get_inputs()], inputs))
    )
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    return model


_BINARY = {
    "add": (_FLOAT, _FLOAT),
    "divide": (_FLOAT, _FLOAT),
    "maximum": (_FLOAT, _FLOAT),
    "minimum": (_FLOAT, _FLOAT),
    "power": (_FLOAT, _FLOAT),
    "arctan2": (_FLOAT, _FLOAT),
    "copysign": (_FLOAT, _FLOAT),
    "fmod": (_FLOAT, _FLOAT),
    "floor_divide": (_FLOAT, _FLOAT),
    "ldexp": (_FLOAT, _INT),
    "equal": (_INT, _INT),
    "greater": (_FLOAT, _FLOAT),
    "greater_equal": (_FLOAT, _FLOAT),
    "less": (_FLOAT, _FLOAT),
    "less_equal": (_FLOAT, _FLOAT),
    "bitwise_and": (_INT, _INT),
    "bitwise_or": (_INT, _INT),
    "bitwise_xor": (_INT, _INT),
    "left_shift": (_INT, _INT),
    "right_shift": (_INT, _INT),
}


@pytest.mark.parametrize("api", sorted(_BINARY))
def test_lower_rank_operand_aligns_with_trailing_sample_axes(api):
    # A vector sample broadcasts against the last axis of a matrix sample. With
    # equal sizes a vector placed on the wrong axis still has a valid shape.
    inputs = _batched(
        np.random.default_rng(0), [(3,), (3, 3)], _BINARY[api], in_axes=(0, 0)
    )

    def source(a, b):
        return jax.vmap(lambda x, y: getattr(jnp, api)(x, y))(a, b)

    _check(source, inputs)


@pytest.mark.parametrize(
    "sample_shapes", [((4,), (2, 4)), ((2, 4), (4,)), ((), (2, 4)), ((3,), (3, 3))]
)
@pytest.mark.parametrize("in_axes", [(0, 0), (0, None), (None, 0), (-1, 0)])
def test_add_operand_ranks_and_mapped_operands(sample_shapes, in_axes):
    inputs = _batched(
        np.random.default_rng(1), sample_shapes, (_FLOAT, _FLOAT), in_axes
    )

    def source(a, b):
        return jax.vmap(lambda x, y: jnp.add(x, y), in_axes=in_axes)(a, b)

    _check(source, inputs)


@pytest.mark.parametrize("api", ["where", "clip", "select"])
@pytest.mark.parametrize(
    "sample_shapes", [((2, 4), (4,), (4,)), ((4,), (2, 4), (2, 4)), ((), (2, 4), (4,))]
)
@pytest.mark.parametrize("in_axes", [(0, 0, 0), (0, None, None), (None, None, 0)])
def test_three_operands_with_different_ranks(api, sample_shapes, in_axes):
    dtypes = (_FLOAT if api == "clip" else _BOOL, _FLOAT, _FLOAT)
    inputs = _batched(np.random.default_rng(2), sample_shapes, dtypes, in_axes)

    def sample(a, b, c):
        if api == "select":
            return jnp.select([a], [b], c)
        return getattr(jnp, api)(a, b, c)

    def source(a, b, c):
        return jax.vmap(sample, in_axes=in_axes)(a, b, c)

    _check(source, inputs)


def test_add_keeps_the_shape_of_a_lower_rank_input():
    # Without vmap: the operand of lower rank must not take over axis 0 of the
    # other one, which would change the declared shape of a model input.
    rng = np.random.default_rng(3)
    inputs = [_values(rng, (3, 4), _FLOAT), _values(rng, (2, 4), _FLOAT)]
    _check(lambda a, b: jnp.add(a[:, None, :], b), inputs)


def test_select_default_is_positional_and_optional():
    rng = np.random.default_rng(4)
    inputs = [_values(rng, (2, 4), dtype) for dtype in (_BOOL, _FLOAT, _FLOAT)]
    _check(lambda c, a, b: jnp.select([c], [a], b), inputs)
    _check(lambda c, a: jnp.select([c], [a]), inputs[:2])


def test_clip_broadcasts_a_scalar_against_array_bounds():
    rng = np.random.default_rng(5)
    bounds = _values(rng, (3, 2, 4), _FLOAT)
    inputs = [np.asarray(1.3, np.float32), bounds - 1, bounds + 1]
    _check(lambda x, lo, hi: jax.vmap(lambda h: jnp.clip(x, lo[0], h))(hi), inputs)


def _layer(name):
    key = jax.random.PRNGKey(0)
    if name == "linear":
        return eqx.nn.Linear(4, 4, key=key)
    scale, shift = jax.random.normal(key, (2, 4))
    layer = getattr(eqx.nn, {"layer_norm": "LayerNorm", "rms_norm": "RMSNorm"}[name])(4)
    return eqx.tree_at(lambda m: (m.weight, m.bias), layer, (1 + scale, shift))


@pytest.mark.parametrize("name", ["linear", "layer_norm", "rms_norm"])
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("batch", [4, 5])
def test_equinox_layer_with_mapped_axis(name, axis, batch):
    # Batch size 4 equals the feature size: a layer applied along the mapped
    # axis then returns the expected shape with other values.
    layer = _layer(name)
    (x,) = _batched(np.random.default_rng(6), [(4,)], (_FLOAT,), (axis,), batch)

    def source(a):
        return jax.vmap(layer, in_axes=axis)(a)

    _check(source, [x])


@pytest.mark.parametrize("axis", [-1, 0, (0, 1), None])
@pytest.mark.parametrize("in_axis", [0, 1, 2])
def test_standardize_reduces_sample_axes_only(axis, in_axis):
    (x,) = _batched(np.random.default_rng(7), [(3, 4)], (_FLOAT,), (in_axis,))

    def source(a):
        return jax.vmap(
            lambda sample: jax.nn.standardize(sample, axis=axis, epsilon=0.0),
            in_axes=in_axis,
        )(a)

    _check(source, [x])


@pytest.mark.parametrize("api", ["dot_general", "tensordot", "multiply_outer"])
@pytest.mark.parametrize("in_axes", [(0, 0), (1, 0), (0, None), (None, 0)])
def test_outer_product_keeps_the_mapped_axis(api, in_axes):
    # Without a contraction the mapped axis is the only one both operands share.
    inputs = _batched(
        np.random.default_rng(10), [(4,), (5,)], (_FLOAT, _FLOAT), in_axes
    )

    def sample(a, b):
        if api == "dot_general":
            return jax.lax.dot_general(a, b, (((), ()), ((), ())))
        if api == "tensordot":
            return jnp.tensordot(a, b, axes=0)
        return jnp.multiply.outer(a, b)

    def source(a, b):
        return jax.vmap(sample, in_axes=in_axes)(a, b)

    _check(source, inputs)


def _convolve(image, kernel):
    return jax.lax.conv_general_dilated(
        image, kernel, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )


@pytest.mark.parametrize("in_axes", [(None, 0), (0, 0), (0, 4), (4, None)])
def test_convolution_with_mapped_kernels_and_images(in_axes):
    # JAX merges a mapped kernel axis into the feature axis with
    # ``lax.reshape(..., dimensions=...)``.
    inputs = _batched(
        np.random.default_rng(8),
        [(1, 5, 5, 3), (3, 3, 3, 2)],
        (_FLOAT, _FLOAT),
        in_axes,
        batch=4,
    )

    def source(images, kernels):
        return jax.vmap(_convolve, in_axes=in_axes)(images, kernels)

    _check(source, inputs)


@pytest.mark.parametrize(
    "reshape",
    [
        lambda x: jnp.ravel(x, order="F"),
        lambda x: x.flatten(order="F"),
        lambda x: x.reshape((5, 6), order="F"),
    ],
)
def test_fortran_order_reshape(reshape):
    _check(reshape, [_values(np.random.default_rng(9), (2, 3, 5), _FLOAT)])


def test_vmap_nested_cond_uses_a_boolean_predicate_per_sample():
    def choose(x, y, flag):
        return jax.lax.cond(
            x > 5,
            lambda value: jax.lax.cond(flag, lambda z: z * 10, lambda z: z - 10, value),
            lambda value: value + 100,
            y,
        )

    # Exercise both inner arms and the outer fallback in the same batch.
    inputs = [
        np.array([6, 8, 2], dtype=_INT),
        np.array([1.5, 2.5, 3.5], dtype=_FLOAT),
        np.array([True, False, True]),
    ]
    _check(jax.vmap(choose), inputs)


@pytest.mark.parametrize("apply_updates", [True, False])
def test_vmap_cond_scatter_add_captures_transposed_operands(apply_updates):
    def update(x, delta, flag):
        def scatter(operand, values):
            return jax.lax.scatter_add(
                operand,
                jnp.array([[1], [3]], dtype=jnp.int32),
                values,
                jax.lax.ScatterDimensionNumbers(
                    update_window_dims=(1,),
                    inserted_window_dims=(0,),
                    scatter_dims_to_operand_dims=(0,),
                ),
            )

        return jax.lax.cond(flag, scatter, lambda operand, _: operand, x, delta)

    # Map the last axis. The branch must capture both transposed arrays.
    inputs = [
        np.arange(45, dtype=_FLOAT).reshape(5, 3, 3),
        np.arange(18, dtype=_FLOAT).reshape(2, 3, 3) + 1,
        np.asarray(apply_updates),
    ]
    _check(jax.vmap(update, in_axes=(2, 2, None)), inputs)


@pytest.mark.parametrize("integer_selector", [False, True])
def test_vmap_select_n_preserves_boolean_values(integer_selector):
    inputs = [
        np.array([False, True, True]),
        np.array([True, False, True]),
        np.array([False, True, False]),
    ]
    if integer_selector:
        inputs[0] = np.array([0, 1, 2], dtype=_INT)
        inputs.append(np.array([True, False, False]))
    model = _check(jax.vmap(jax.lax.select_n), inputs)
    types = {v.name: v.type.tensor_type.elem_type for v in model.graph.value_info}
    selections = [n for n in model.graph.node if n.op_type == "Where"]
    assert selections
    assert all(types[n.output[0]] == onnx.TensorProto.INT32 for n in selections)
    assert model.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.BOOL


@pytest.mark.parametrize("batch", [1, 5])
def test_vmap_depthwise_kernel_per_example_follows_a_symbolic_batch(batch):
    source = jax.vmap(
        lambda image, kernel: jax.lax.conv_general_dilated(
            image[None],
            kernel,
            window_strides=(1, 2),
            padding=((1, 1), (0, 2)),
            feature_group_count=3,
        )[0]
    )
    rng = np.random.default_rng(batch)
    image = rng.normal(size=(batch, 3, 5, 8)).astype(_FLOAT)
    kernel = rng.normal(size=(batch, 3, 1, 3, 2)).astype(_FLOAT)
    model = to_onnx(source, [("B", 3, 5, 8), ("B", 3, 1, 3, 2)])
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    names = [value.name for value in session.get_inputs()]
    (actual,) = session.run(None, dict(zip(names, (image, kernel))))
    np.testing.assert_allclose(actual, source(image, kernel), rtol=1e-5, atol=1e-5)


def test_vmap_kernel_per_example_with_several_channels_per_group_is_rejected():
    source = jax.vmap(
        lambda image, kernel: jax.lax.conv_general_dilated(
            image[None], kernel, window_strides=(1, 1), padding="VALID"
        )[0]
    )
    with pytest.raises(NotImplementedError, match="one real input and output channel"):
        to_onnx(source, [("B", 4, 6, 6), ("B", 2, 4, 3, 3)])
