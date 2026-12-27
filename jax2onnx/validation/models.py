# jax2onnx/validation/models.py

"""Models that represent what users export.

They are written like the code of an application. Their weights and inputs come
from fixed seeds, so every run of the validation sees the same numbers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from types import MappingProxyType
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

Function = Callable[..., Any]
Builder = Callable[[Any], tuple[Function, Sequence[Any], Callable[[int], list[Any]]]]


@dataclass(frozen=True)
class Tolerance:
    """The permitted difference: ``atol + rtol * abs(value)``."""

    rtol: float
    atol: float


TOLERANCES: Final[Mapping[str, Tolerance]] = MappingProxyType(
    {
        "float16": Tolerance(rtol=1e-2, atol=5e-3),
        "float32": Tolerance(rtol=1e-4, atol=1e-5),
        "float64": Tolerance(rtol=1e-9, atol=1e-10),
    }
)


@dataclass(frozen=True)
class ValidationModel:
    """A model with its precisions and the sizes of its symbolic dimensions.

    ``build`` takes a dtype. It returns the function, the inputs for ``to_onnx``
    and a function that makes the arguments for a size. ``note`` explains every
    entry of ``tolerances``, which replace those of ``TOLERANCES``.
    """

    name: str
    library: str
    covers: str
    build: Builder
    dtypes: tuple[str, ...] = ("float32",)
    sizes: tuple[int, ...] = (1, 3)
    options: Mapping[str, Any] = field(default_factory=dict)
    tolerances: Mapping[str, Tolerance] = field(default_factory=dict)
    note: str = ""


def _normal(dtype: Any, *shape: int) -> np.ndarray:
    values: np.ndarray = np.random.default_rng(shape).standard_normal(shape)
    return values.astype(dtype)


def _specification(dtype: Any, *shape: int | str) -> Any:
    return jax.ShapeDtypeStruct(shape, dtype)


# --- JAX ---------------------------------------------------------------------


def _jax_mlp(dtype: Any) -> Any:
    sizes = (8, 32, 32, 3)
    keys = jax.random.split(jax.random.key(0), len(sizes) - 1)
    parameters = [
        {
            "kernel": jax.random.normal(key, (inputs, outputs), dtype) / inputs**0.5,
            "bias": jnp.zeros((outputs,), dtype),
        }
        for key, inputs, outputs in zip(keys, sizes, sizes[1:])
    ]

    def predict(x: jax.Array) -> jax.Array:
        *hidden, last = parameters
        for layer in hidden:
            x = jnp.tanh(x @ layer["kernel"] + layer["bias"])
        return jax.nn.softmax(x @ last["kernel"] + last["bias"])

    return (
        predict,
        [_specification(dtype, "batch", 8)],
        lambda size: [_normal(dtype, size, 8)],
    )


def _jax_decoder_step(dtype: Any) -> Any:
    width, heads, length, vocabulary = 32, 4, 16, 50
    keys = jax.random.split(jax.random.key(1), 4)
    embedding = jax.random.normal(keys[0], (vocabulary, width), dtype)
    projection = jax.random.normal(keys[1], (3, width, heads, width // heads), dtype)
    projection /= width**0.5
    output = jax.random.normal(keys[2], (heads, width // heads, width), dtype)
    output /= width**0.5

    def step(
        token: jax.Array, position: jax.Array, cache: dict[str, jax.Array]
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        x = embedding[token][:, None]
        query, key, value = jnp.einsum("btd,pdhe->pbthe", x, projection)
        cache = {
            name: jax.lax.dynamic_update_slice_in_dim(cache[name], new, position, 1)
            for name, new in (("key", key), ("value", value))
        }
        scores = jnp.einsum("bthe,bshe->bhts", query, cache["key"])
        scores = scores / (width // heads) ** 0.5
        visible = jnp.arange(length) <= position
        scores = jnp.where(visible, scores, jnp.finfo(dtype).min)
        weights = jax.nn.softmax(scores)
        mixed = jnp.einsum("bhts,bshe->bthe", weights, cache["value"])
        x = x + jnp.einsum("bthe,hed->btd", mixed, output)
        return x[:, 0] @ embedding.T, cache

    def cache_of(make: Callable[..., Any], batch: int | str) -> dict[str, Any]:
        shape = (batch, length, heads, width // heads)
        return {"key": make(dtype, *shape), "value": make(dtype, *shape)}

    return (
        step,
        [
            _specification(jnp.int32, "batch"),
            _specification(jnp.int32),
            cache_of(_specification, "batch"),
        ],
        lambda size: [
            np.arange(size, dtype=np.int32) + 7,
            np.int32(5),
            cache_of(_normal, size),
        ],
    )


def _jax_sampling(dtype: Any) -> Any:
    def sample(key: jax.Array, logits: jax.Array) -> tuple[jax.Array, jax.Array]:
        next_key, key = jax.random.split(key)
        values, tokens = jax.lax.top_k(logits, 10)
        choice = jax.random.categorical(key, values / 0.8)
        chosen = jnp.take_along_axis(tokens, choice[:, None], axis=1)[:, 0]
        return chosen, next_key

    return (
        sample,
        [jax.random.key(0), _specification(dtype, "batch", 50)],
        lambda size: [jax.random.key(size), 3 * _normal(dtype, size, 50)],
    )


def _jax_kalman_filter(dtype: Any) -> Any:
    transition = jnp.asarray([[1.0, 0.1], [0.0, 1.0]], dtype)
    process_noise = jnp.asarray([[1e-3, 0.0], [0.0, 1e-2]], dtype)
    observation = jnp.asarray([[1.0, 0.0], [0.5, 0.5]], dtype)
    measurement_noise = jnp.eye(2, dtype=dtype) * 0.1

    def update(
        state: tuple[jax.Array, jax.Array], measured: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        mean, covariance = state
        mean = transition @ mean
        covariance = transition @ covariance @ transition.T + process_noise
        innovation = observation @ covariance @ observation.T + measurement_noise
        gain = jnp.linalg.solve(innovation, observation @ covariance).T
        mean = mean + gain @ (measured - observation @ mean)
        covariance = covariance - gain @ observation @ covariance
        return (mean, covariance), mean

    def filter_measurements(measurements: jax.Array) -> tuple[jax.Array, jax.Array]:
        start = jnp.zeros(2, dtype), jnp.eye(2, dtype=dtype)
        (_, covariance), means = jax.lax.scan(update, start, measurements)
        return means, covariance

    return (
        filter_measurements,
        [_specification(dtype, "time", 2)],
        lambda size: [_normal(dtype, size, 2)],
    )


def _jax_spectrogram(dtype: Any) -> Any:
    window, hop = 64, 32
    starts = np.arange(0, 512 - window + 1, hop)
    frames = starts[:, None] + np.arange(window)

    def spectrogram(audio: jax.Array) -> jax.Array:
        spectrum = jnp.fft.rfft(audio[:, frames] * jnp.hanning(window).astype(dtype))
        return jnp.log(jnp.square(jnp.abs(spectrum)) + jnp.asarray(1e-3, dtype))

    return (
        spectrogram,
        [_specification(dtype, "batch", 512)],
        lambda size: [_normal(dtype, size, 512)],
    )


def _jax_image_preprocessing(dtype: Any) -> Any:
    mean = np.asarray([0.485, 0.456, 0.406], dtype)
    deviation = np.asarray([0.229, 0.224, 0.225], dtype)

    def prepare(images: jax.Array) -> jax.Array:
        x = images.astype(dtype) / 255
        x = jax.image.resize(x, (x.shape[0], 24, 24, 3), "linear")
        x = x[:, 4:20, 4:20]
        return jnp.transpose((x - mean) / deviation, (0, 3, 1, 2))

    return (
        prepare,
        [_specification(jnp.uint8, "batch", 32, 40, 3)],
        lambda size: [
            np.random.default_rng(size).integers(
                0, 256, (size, 32, 40, 3), dtype=np.uint8
            )
        ],
    )


def _jax_control_flow(dtype: Any) -> Any:
    def cube_root(value: jax.Array) -> tuple[jax.Array, jax.Array]:
        def unfinished(state: tuple[jax.Array, jax.Array]) -> jax.Array:
            root, steps = state
            return (jnp.abs(root**3 - value) > 1e-3) & (steps < 50)

        def newton(state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            root, steps = state
            return root - (root**3 - value) / (3 * root**2), steps + 1

        state = value, jnp.int32(0)
        root, steps = jax.lax.while_loop(unfinished, newton, state)
        return root, steps

    def function(values: jax.Array, scale: jax.Array) -> tuple[jax.Array, jax.Array]:
        roots, steps = jax.vmap(cube_root)(values)
        return (
            jax.lax.cond(scale > 1, lambda x: x * scale, lambda x: x - 1, roots),
            steps,
        )

    return (
        function,
        [_specification(dtype, "count"), _specification(dtype)],
        lambda size: [
            np.linspace(1, 9, size).astype(dtype),
            np.asarray(size, dtype),
        ],
    )


# --- Flax NNX ------------------------------------------------------------------


def _nnx_cnn(dtype: Any) -> Any:
    from flax import nnx

    class ConvNet(nnx.Module):
        def __init__(self, rngs: nnx.Rngs) -> None:
            make = {"dtype": dtype, "param_dtype": dtype, "rngs": rngs}
            self.conv1 = nnx.Conv(3, 8, (3, 3), use_bias=False, **make)
            self.norm1 = nnx.BatchNorm(8, **make)
            self.conv2 = nnx.Conv(8, 16, (3, 3), strides=2, **make)
            self.norm2 = nnx.BatchNorm(16, **make)
            self.classifier = nnx.Linear(16, 5, **make)

        def __call__(self, x: jax.Array) -> jax.Array:
            x = nnx.relu(self.norm1(self.conv1(x)))
            x = nnx.max_pool(x, (2, 2), strides=(2, 2))
            x = nnx.relu(self.norm2(self.conv2(x)))
            return self.classifier(x.mean(axis=(1, 2)))

    model = ConvNet(nnx.Rngs(0))
    model.train()
    model(jnp.asarray(_normal(dtype, 8, 16, 16, 3)))  # updates the statistics
    model.eval()
    return (
        model,
        [_specification(dtype, "batch", 16, 16, 3)],
        lambda size: [_normal(dtype, size, 16, 16, 3)],
    )


def _nnx_transformer(dtype: Any) -> Any:
    from flax import nnx

    class Block(nnx.Module):
        def __init__(self, width: int, rngs: nnx.Rngs) -> None:
            make = {"dtype": dtype, "param_dtype": dtype, "rngs": rngs}
            self.norm1 = nnx.LayerNorm(width, **make)
            self.attention = nnx.MultiHeadAttention(4, width, decode=False, **make)
            self.norm2 = nnx.LayerNorm(width, **make)
            self.expand = nnx.Linear(width, 2 * width, **make)
            self.reduce = nnx.Linear(2 * width, width, **make)

        def __call__(self, x: jax.Array, mask: jax.Array) -> jax.Array:
            x = x + self.attention(self.norm1(x), mask=mask)
            return x + self.reduce(nnx.gelu(self.expand(self.norm2(x))))

    class Transformer(nnx.Module):
        def __init__(self, rngs: nnx.Rngs) -> None:
            make = {"dtype": dtype, "param_dtype": dtype, "rngs": rngs}
            self.tokens = nnx.Embed(50, 32, **make)
            self.positions = nnx.Embed(16, 32, **make)
            self.block1 = Block(32, rngs)
            self.block2 = Block(32, rngs)
            self.norm = nnx.LayerNorm(32, **make)

        def __call__(self, tokens: jax.Array) -> jax.Array:
            x = self.tokens(tokens) + self.positions(jnp.arange(tokens.shape[1]))
            mask = nnx.make_causal_mask(tokens)
            x = self.block2(self.block1(x, mask), mask)
            return self.tokens.attend(self.norm(x))

    return (
        Transformer(nnx.Rngs(0)),
        [_specification(jnp.int32, "batch", "time")],
        lambda size: [
            np.random.default_rng(size).integers(
                0, 50, (size, 4 + size), dtype=np.int32
            )
        ],
    )


def _nnx_lstm(dtype: Any) -> Any:
    from flax import nnx

    class Tagger(nnx.Module):
        def __init__(self, rngs: nnx.Rngs) -> None:
            make = {"dtype": dtype, "param_dtype": dtype, "rngs": rngs}
            self.recurrent = nnx.RNN(nnx.OptimizedLSTMCell(6, 12, **make))
            self.output = nnx.Linear(12, 4, **make)

        def __call__(self, x: jax.Array) -> jax.Array:
            return nnx.log_softmax(self.output(self.recurrent(x)))

    return (
        Tagger(nnx.Rngs(0)),
        [_specification(dtype, "batch", 7, 6)],
        lambda size: [_normal(dtype, size, 7, 6)],
    )


def _nnx_batch_norm_training(dtype: Any) -> Any:
    from flax import nnx

    def normalize(
        x: jax.Array, mean: jax.Array, variance: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        layer = nnx.BatchNorm(6, dtype=dtype, param_dtype=dtype, rngs=nnx.Rngs(0))
        layer.mean[...] = mean
        layer.var[...] = variance
        result = layer(x, use_running_average=False)
        return result, layer.mean[...], layer.var[...]

    return (
        normalize,
        [
            _specification(dtype, "batch", 6),
            _specification(dtype, 6),
            _specification(dtype, 6),
        ],
        lambda size: [
            _normal(dtype, size, 6),
            _normal(dtype, 6),
            np.square(_normal(dtype, 6)) + np.asarray(0.5, dtype),
        ],
    )


# --- Flax Linen ----------------------------------------------------------------


def _linen_cnn(dtype: Any) -> Any:
    from flax import linen as nn

    class ConvNet(nn.Module):
        @nn.compact
        def __call__(self, x: jax.Array) -> jax.Array:
            for features in (8, 16):
                x = nn.Conv(features, (3, 3), dtype=dtype, param_dtype=dtype)(x)
                x = nn.GroupNorm(num_groups=4, dtype=dtype, param_dtype=dtype)(x)
                x = nn.silu(x)
                x = nn.avg_pool(x, (2, 2), strides=(2, 2))
            x = x.reshape((x.shape[0], -1))
            return nn.Dense(5, dtype=dtype, param_dtype=dtype)(x)

    model = ConvNet()
    variables = model.init(jax.random.key(0), jnp.zeros((1, 16, 16, 3), dtype))
    return (
        partial(model.apply, variables),
        [_specification(dtype, "batch", 16, 16, 3)],
        lambda size: [_normal(dtype, size, 16, 16, 3)],
    )


def _linen_transformer(dtype: Any) -> Any:
    from flax import linen as nn

    make = {"dtype": dtype, "param_dtype": dtype}

    class Encoder(nn.Module):
        @nn.compact
        def __call__(self, x: jax.Array, padding: jax.Array) -> jax.Array:
            mask = nn.make_attention_mask(padding, padding, dtype=jnp.bool_)
            for _ in range(2):
                y = nn.LayerNorm(**make)(x)
                y = nn.MultiHeadDotProductAttention(num_heads=4, **make)(y, mask=mask)
                x = x + y
                y = nn.Dense(48, **make)(nn.LayerNorm(**make)(x))
                x = x + nn.Dense(24, **make)(nn.gelu(y))
            weights = padding[..., None].astype(dtype)
            return (x * weights).sum(axis=1) / weights.sum(axis=1)

    model = Encoder()
    variables = model.init(
        jax.random.key(0), jnp.zeros((1, 6, 24), dtype), jnp.ones((1, 6), jnp.bool_)
    )
    return (
        partial(model.apply, variables),
        [
            _specification(dtype, "batch", "time", 24),
            _specification(jnp.bool_, "batch", "time"),
        ],
        lambda size: [
            _normal(dtype, size, 4 + size, 24),
            np.arange(4 + size) < 3 + np.arange(size)[:, None],
        ],
    )


def _linen_gru(dtype: Any) -> Any:
    from flax import linen as nn

    make = {"dtype": dtype, "param_dtype": dtype}

    class Classifier(nn.Module):
        @nn.compact
        def __call__(self, x: jax.Array) -> jax.Array:
            carry, _ = nn.RNN(nn.GRUCell(12, **make), return_carry=True)(x)
            return nn.Dense(3, **make)(carry)

    model = Classifier()
    variables = model.init(jax.random.key(0), jnp.zeros((1, 7, 6), dtype))
    return (
        partial(model.apply, variables),
        [_specification(dtype, "batch", 7, 6)],
        lambda size: [_normal(dtype, size, 7, 6)],
    )


# --- Equinox -------------------------------------------------------------------


def _in_precision(model: Any, dtype: Any) -> Any:
    """Convert the floating-point arrays of an Equinox model."""
    import equinox as eqx

    return jax.tree.map(
        lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf, model
    )


def _equinox_mlp(dtype: Any) -> Any:
    import equinox as eqx

    model = _in_precision(
        eqx.nn.MLP(8, 3, 32, depth=2, activation=jax.nn.gelu, key=jax.random.key(0)),
        dtype,
    )
    return (
        jax.vmap(model),
        [_specification(dtype, "batch", 8)],
        lambda size: [_normal(dtype, size, 8)],
    )


def _equinox_transformer(dtype: Any) -> Any:
    import equinox as eqx

    class Block(eqx.Module):
        norm1: eqx.nn.LayerNorm
        attention: eqx.nn.MultiheadAttention
        norm2: eqx.nn.LayerNorm
        feed_forward: eqx.nn.MLP

        def __init__(self, width: int, key: jax.Array) -> None:
            attention_key, mlp_key = jax.random.split(key)
            self.norm1 = eqx.nn.LayerNorm(width)
            self.attention = eqx.nn.MultiheadAttention(4, width, key=attention_key)
            self.norm2 = eqx.nn.LayerNorm(width)
            self.feed_forward = eqx.nn.MLP(
                width, width, 2 * width, depth=1, activation=jax.nn.silu, key=mlp_key
            )

        def __call__(self, x: jax.Array) -> jax.Array:
            y = jax.vmap(self.norm1)(x)
            x = x + self.attention(y, y, y)
            return x + jax.vmap(self.feed_forward)(jax.vmap(self.norm2)(x))

    blocks = _in_precision(
        [Block(16, key) for key in jax.random.split(jax.random.key(0), 2)], dtype
    )

    def encode(x: jax.Array) -> jax.Array:
        for block in blocks:
            x = jax.vmap(block)(x)
        return x

    return (
        encode,
        [_specification(dtype, "batch", 6, 16)],
        lambda size: [_normal(dtype, size, 6, 16)],
    )


def _equinox_convnet(dtype: Any) -> Any:
    import equinox as eqx

    class ConvNet(eqx.Module):
        conv1: eqx.nn.Conv2d
        conv2: eqx.nn.Conv2d
        pool: eqx.nn.MaxPool2d
        output: eqx.nn.Linear

        def __init__(self, key: jax.Array) -> None:
            keys = jax.random.split(key, 3)
            self.conv1 = eqx.nn.Conv2d(3, 8, 3, padding=1, key=keys[0])
            self.conv2 = eqx.nn.Conv2d(8, 16, 3, stride=2, key=keys[1])
            self.pool = eqx.nn.MaxPool2d(2, 2)
            self.output = eqx.nn.Linear(16, 5, key=keys[2])

        def __call__(self, x: jax.Array) -> jax.Array:
            x = self.pool(jax.nn.relu(self.conv1(x)))
            x = jax.nn.relu(self.conv2(x))
            return self.output(x.mean(axis=(1, 2)))

    model = _in_precision(ConvNet(jax.random.key(0)), dtype)
    return (
        jax.vmap(model),
        [_specification(dtype, "batch", 3, 16, 16)],
        lambda size: [_normal(dtype, size, 3, 16, 16)],
    )


_ALL: Final[tuple[str, ...]] = ("float16", "float32", "float64")

MODELS: Final[tuple[ValidationModel, ...]] = (
    ValidationModel(
        "jax_mlp", "JAX", "Dense network with a list of parameters", _jax_mlp, _ALL
    ),
    ValidationModel(
        "jax_decoder_step",
        "JAX",
        "Decoder step that takes and returns a cache of keys and values",
        _jax_decoder_step,
        _ALL,
        tolerances={"float16": Tolerance(rtol=1e-2, atol=4e-2)},
        note="The logits reach 42, and `float16` numbers of this size are 0.03 apart.",
    ),
    ValidationModel(
        "jax_sampling",
        "JAX",
        "Top-k sampling with a random key as input",
        _jax_sampling,
    ),
    ValidationModel(
        "jax_kalman_filter",
        "JAX",
        "Scan over a sequence of any length with a linear solve",
        _jax_kalman_filter,
        ("float32", "float64"),
        sizes=(1, 12),
    ),
    ValidationModel(
        "jax_spectrogram",
        "JAX",
        "Overlapping frames, real Fourier transform, logarithm",
        _jax_spectrogram,
        ("float32", "float64"),
    ),
    ValidationModel(
        "jax_image_preprocessing",
        "JAX",
        "Resizing, cropping and normalizing of 8-bit images",
        _jax_image_preprocessing,
    ),
    ValidationModel(
        "jax_control_flow",
        "JAX",
        "While loop with a data-dependent count, condition",
        _jax_control_flow,
        ("float32", "float64"),
        sizes=(1, 5),
    ),
    ValidationModel(
        "nnx_cnn",
        "Flax NNX",
        "Convolutions, batch normalization in inference mode, pooling",
        _nnx_cnn,
        ("float16", "float32"),
    ),
    ValidationModel(
        "nnx_transformer",
        "Flax NNX",
        "Embeddings, causal attention, sequences of any length",
        _nnx_transformer,
        _ALL,
        tolerances={"float64": Tolerance(rtol=1e-6, atol=1e-6)},
        note="JAX computes the softmax of this attention in `float32` for all dtypes.",
    ),
    ValidationModel(
        "nnx_lstm", "Flax NNX", "Recurrent layer with an LSTM cell", _nnx_lstm
    ),
    ValidationModel(
        "nnx_batch_norm_training",
        "Flax NNX",
        "Training step that returns the updated statistics",
        _nnx_batch_norm_training,
        sizes=(2, 7),
    ),
    ValidationModel(
        "linen_cnn",
        "Flax Linen",
        "Convolutions, group normalization, average pooling",
        _linen_cnn,
        ("float16", "float32"),
    ),
    ValidationModel(
        "linen_transformer",
        "Flax Linen",
        "Encoder with a padding mask",
        _linen_transformer,
        _ALL,
    ),
    ValidationModel(
        "linen_gru", "Flax Linen", "Recurrent layer with a GRU cell", _linen_gru
    ),
    ValidationModel(
        "equinox_mlp", "Equinox", "Dense network under vmap", _equinox_mlp, _ALL
    ),
    ValidationModel(
        "equinox_transformer",
        "Equinox",
        "Attention and layer normalization under vmap",
        _equinox_transformer,
        _ALL,
    ),
    ValidationModel(
        "equinox_convnet",
        "Equinox",
        "Convolutions and pooling with channels first",
        _equinox_convnet,
    ),
)
