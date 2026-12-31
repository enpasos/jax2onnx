# API Reference

The package exports seven names:

| Name | Purpose |
| --- | --- |
| [`to_onnx`](#jax2onnx.user_interface.to_onnx) | Export a JAX function or model. |
| [`onnx_function`](#jax2onnx.user_interface.onnx_function) | Keep a function or module as a named [ONNX function](onnx_functions.md). |
| [`allclose`](#jax2onnx.user_interface.allclose) | Compare an ONNX file with JAX. |
| [`allclose_onnxruntime_web`](#jax2onnx.user_interface.allclose_onnxruntime_web) | Compare ONNX Runtime Web with ONNX Runtime. |
| [`StateInput`](state_inputs.md#reference) | Name a weight that becomes a [graph input](state_inputs.md). |
| [`StateCaptureError`](state_inputs.md#reference) | Raised when a declared weight cannot be exported as an input. |
| [`UnfaithfulExportError`](faithful_inference.md#if-the-export-stops) | Raised when the exported model would behave differently from the JAX function. |

## Export a model

```python
import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx import allclose, to_onnx


def model(x):
    return jnp.sin(x)


path = to_onnx(
    model,
    inputs=[("B", 128)],
    return_mode="file",
    output_path="model.onnx",
)
```

### Inputs

`inputs` holds one entry per positional argument of the function:

| Entry | Meaning |
| --- | --- |
| `("B", 128)` | Shape of a `float32` input. A string names a variable dimension; the same name stands for the same size. |
| `jax.ShapeDtypeStruct((2, 128), jnp.int32)` | Shape and dtype. |
| A JAX or NumPy array | Its shape and dtype. The values are not stored. |
| A key such as `jax.random.key(0)` | Its two `uint32` words; see [Random numbers](#random-numbers). |
| A dictionary or another pytree of these entries | One graph input for each array, named after its path, for example `in_0.encoder.mean`. |

`None` and `-1` are not accepted as sizes. Use a name instead. A name can also be
part of an expression such as `"4*H"`, if a model
[accepts only some sizes](known_limitations.md#models-that-accept-only-some-sizes).

### Result

`return_mode` selects what `to_onnx` returns:

| `return_mode` | Result |
| --- | --- |
| `"proto"` (default) | An `onnx.ModelProto` |
| `"ir"` | An `onnx_ir.Model` |
| `"file"` | The path of the file written to `output_path` |

With `return_mode="file"`, weights of 1 MiB or more go to a second file,
`model.onnx.data`. Keep both files together. A new export to the same path replaces
both. `export_mode="web"` writes a single file instead, which can hold at most 2 GB;
see [Browser/WASM Deployment](browser_wasm.md).

### Threads

You can export in one thread while others use JAX, for example for training. If two
threads export, the second one waits. A training step of Flax NNX changes the model
in place, so export a copy made between two steps with `nnx.clone(model)`.

### Options

| Option | Effect |
| --- | --- |
| `opset` | Target ONNX opset, 23 by default. Some functions need a [newer opset](known_limitations.md#minimum-opsets). |
| `input_params` | Keyword arguments for the function, such as `{"deterministic": True}`. They are fixed at export. Only a [flag](faithful_inference.md#a-flag-that-selects-the-mode-at-run-time) that a dropout layer or an ONNX function receives as an argument of the same name becomes a graph input. |
| `input_names`, `output_names` | Names of the graph inputs and outputs, instead of the [default names](#names-of-inputs-and-outputs). |
| `inputs_as_nchw`, `outputs_as_nchw` | Use [NCHW layout](layout_optimization.md) for the listed inputs or outputs. |
| `state`, `allow_unused_state` | Export weights as [named inputs](state_inputs.md). |
| `prng_mode` | How [random numbers](#random-numbers) are generated. |
| `normalization_mode` | Which form [normalization layers](#normalization-representation) take. |
| `model_name` | Name of the ONNX graph. |
| `record_primitive_calls_file` | Write each JAX primitive that the export meets to this file, for debugging. |

### Names of inputs and outputs

By default, the inputs are called `in_0`, `in_1`, and so on, or `in_0_nchw` for an input
listed in `inputs_as_nchw`. The names of the outputs follow from the result of the function:

| Result | Names |
| --- | --- |
| An array | `out_0` |
| A tuple or a list | `out_0`, `out_1`, … |
| A dictionary, a dataclass or a named tuple | The names of the keys or fields |
| A container in another one | The path, for example `out_1.mean` |

A change inside the function does not change these names. If a name is already taken, it
gets a counter, as in `mean_1`.

`input_names` and `output_names` hold one name per argument or returned value. If this is a
pytree, each of its arrays adds its path. With `input_names=["params", "x"]`, the arrays of
the first argument are called `params.encoder.kernel` and so on. `output_names` can also
hold one name per array.

[State that a Flax NNX model changes](faithful_inference.md#state-that-changes) follows
after the other inputs and outputs. The names contain its path in the model, for example
`state.cache_index` and `new_state.cache_index`. If the function uses several models, the
path starts with the name of the model, as in `state.encoder.cache_index`.

## Dtypes and precision

The export keeps the dtypes of the JAX computation. A shape tuple always means
`float32`, also when JAX x64 mode is on.

For `float64`, prepare the model and its inputs in x64 mode, and validate in the
same mode:

```python
with jax.enable_x64():
    path = to_onnx(
        model,
        inputs=[jax.ShapeDtypeStruct((2, 128), jnp.float64)],
        return_mode="file",
        output_path="model.f64.onnx",
    )
    x = np.linspace(-1.0, 1.0, 256).reshape(2, 128)
    matches, message = allclose(model, path, inputs=[x])
    assert matches, message
```

- **x64 mode permits `float64`; it does not convert anything.** Weights and
  operations with a fixed `float32` dtype stay `float32`. Casting such weights to
  `float64` later does not restore the digits they lost.
- **A part of a model can use 64 bits.** Calculate it inside the model in
  `with jax.enable_x64():`, for example `jnp.linalg.inv(x.astype(jnp.float64))`. You can
  export the model without x64 mode, and its other parts stay `float32`. Convert the
  result of the part to `float32`: after the part, only some JAX functions keep 64 bits.
- **Inputs are never narrowed silently.** A `float64` input outside x64 mode
  raises `ValueError`.
- **Python scalars stay weakly typed.** As in JAX, `x * 2.0` keeps the dtype of a
  `float16` array `x`, while multiplying by a `float32` array gives `float32`.
- **8-bit matrix products add up in `int32`.** This applies to `lax.dot_general`
  on `int8` or `uint8` operands with an `int32` result, which exports as
  `MatMulInteger`.
- **Conversion from a float type to `int8` or `uint8`** clamps to the integer
  range and maps NaN to zero, as in JAX. Conversion between integer types wraps
  around.

### Migration from v0.17.1

Version 0.18.0 removed the argument `enable_double_precision` from `to_onnx` and
`allclose`. Passing it raises `TypeError`. Since then, the export follows your
JAX configuration instead of overriding it:

| Before | Now |
| --- | --- |
| `enable_double_precision=True` | Prepare the model and its inputs in `jax.enable_x64()`, as shown above. |
| `enable_double_precision=False` or omitted | Use `float32` weights and inputs. If x64 mode is on globally, export inside `jax.enable_x64(False)`. |

`allclose` no longer sets `jax.default_matmul_precision`; it uses your setting.

## Random numbers

`prng_mode` selects how `jax.random` functions are exported:

| `prng_mode` | Samples | Key |
| --- | --- | --- |
| `"onnx"` (default) | ONNX random operators | Ignored; each run can give new samples |
| `"threefry"` | JAX's own generator | Same key, same random bits as in JAX |

From version 1.0, `"threefry"` is the default. Until then, the export gives a
`FutureWarning` if this changes the model. To choose now, pass `prng_mode`.

To draw other numbers with each call, make the key an input of the function. In the
model, a key consists of its two `uint32` words:

```python
import onnxruntime as ort


def sample(key):
    return jax.random.normal(key, (4,), dtype=jnp.float32)


key = jax.random.key(42)
sampler = to_onnx(sample, [key], input_names=["key"], prng_mode="threefry")
session = ort.InferenceSession(
    sampler.SerializeToString(), providers=["CPUExecutionProvider"]
)
words = np.asarray(jax.random.key_data(key))
(draw,) = session.run(None, {"key": words})
np.testing.assert_allclose(draw, sample(key), rtol=1e-6, atol=1e-6)
```

The random streams of a Flax NNX model change with each call. With `"threefry"`, the
exported model [passes them on](faithful_inference.md#state-that-changes) to its next run.
A bound Flax Linen model counts its draws in Python, so the exported model repeats the
numbers of the first call. Call `model.apply` in the exported function instead, with the
key as an argument.

The random bits match JAX exactly. Floating-point samples can differ by
rounding. [Random numbers](known_limitations.md#random-numbers) lists the
requirements of both modes.

## Normalization representation

ONNX has operators for LayerNorm, GroupNorm and RMSNorm, but runtimes do not
always compute them as accurately as the same formula written out in basic
operators. `normalization_mode` selects the form:

| `normalization_mode` | Exported form |
| --- | --- |
| `"auto"` (default) | The form jax2onnx prefers for its accuracy, currently always the basic operators |
| `"prefer_native"` | `LayerNormalization` from opset 17, `GroupNormalization` from opset 21, `RMSNormalization` from opset 23; basic operators where the native one does not fit |
| `"force_decomposed"` | Always the basic operators |

`"prefer_native"` gives smaller graphs and can be faster.
[Normalization](numerical_accuracy.md#normalization) compares the accuracy and
lists the cases without a native form.

```python
from flax import nnx

layer = nnx.LayerNorm(16, rngs=nnx.Rngs(0))
small_graph = to_onnx(layer, [("B", 16)], normalization_mode="prefer_native")
```

## Function signatures

::: jax2onnx.user_interface.to_onnx

::: jax2onnx.user_interface.onnx_function

::: jax2onnx.user_interface.allclose

::: jax2onnx.user_interface.allclose_onnxruntime_web
