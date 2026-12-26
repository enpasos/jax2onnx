# Quantized Models

A quantized model stores weights, and often activations, as small integers. A
scale `s` and a zero point `z` turn the integer `q` into the number
`(q - z) * s`.

jax2onnx exports models that were quantized with
[lignax](https://pypi.org/project/lignax/) as Q/DQ graphs, named after two ONNX
operators: `QuantizeLinear` turns numbers into integers, and `DequantizeLinear`
turns integers back into numbers. A runtime can compute this graph as written,
or recognize the pattern and calculate with the integers directly.

Lignax is optional. It needs Python 3.12 and JAX 0.11.1 or newer. The export is
tested with lignax 0.3.0:

```bash
pip install jax2onnx lignax
```

## Export a quantized layer

```python
import jax
import jax.numpy as jnp
import lignax
from lignax import export_ops, presets

from jax2onnx import StateInput, to_onnx

weights = jax.random.normal(jax.random.key(0), (8, 16))
kernel = lignax.quantize(weights, presets.w8_per_channel)
quantize_input = lignax.StaticQuantizer.from_range(
    jnp.float32(-3.0), jnp.float32(3.0), presets.a8_static_per_tensor
)


def dense(kernel, x):
    return quantize_input(x) @ kernel.dequantize().T


with export_ops.lowering_context(mode="qdq"):
    model = to_onnx(
        jax.tree_util.Partial(dense, kernel),
        inputs=[("B", 16)],
        state=[StateInput(kernel.values, "kernel", overridable=False)],
    )
```

Three parts matter:

- **`lowering_context(mode="qdq")` surrounds `to_onnx`.** Without it, lignax
  produces ordinary arithmetic, and no runtime recognizes the pattern. Entering
  the context inside the model is not enough for the body of an
  `@onnx_function`.
- **`Partial` passes the kernel as an argument.** `state=` can then find its
  arrays.
- **`StateInput` names the stored integers.** Without it, the export would
  convert them back to floating-point weights. `overridable=False` stores them
  as [fixed weights](state_inputs.md#fixed-inference-files).

The preset `w8_per_channel` uses one scale for each row. This suits a kernel with
the layout `(out, in)`, as here and in `eqx.nn.Linear`. A Flax `nnx.Linear`
stores its kernel as `(in, out)`. Quantize the transposed kernel,
`lignax.quantize(layer.kernel[...].T, spec)`, and transpose the dequantized
kernel back.

## Compare with JAX

Run the model without graph optimizations to check the export. Then run it with
the optimization level that you deploy:

```python
import numpy as np
import onnxruntime as ort

x = np.random.default_rng(0).uniform(-3, 3, (4, 16)).astype(np.float32)
expected = np.asarray(dense(kernel, x))

for level in ("ORT_DISABLE_ALL", "ORT_ENABLE_ALL"):
    options = ort.SessionOptions()
    options.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, {session.get_inputs()[0].name: x})
    print(level, "largest difference:", np.abs(actual - expected).max())
```

- **A difference of one integer step is normal.** A tiny difference before the
  rounding can change an integer by one.
- **A large difference in the optimized session only** points to an
  [x86 CPU without VNNI](#x86-cpus-without-vnni).
- **With 4-bit weights**, an optimized session can also quantize the activations;
  see [Fixed four-bit kernels](#fixed-four-bit-kernels).

## x86 CPUs without VNNI

On x86 CPUs with AVX2 or AVX-512 but without VNNI, ONNX Runtime adds two products
of an unsigned and a signed 8-bit integer in a signed 16-bit integer. The sum can
reach `2 * 255 * 127 = 64770`, but the largest signed 16-bit integer is 32767.
Larger sums are cut off, and the optimized session returns wrong values. On
Linux, `grep -c vnni /proc/cpuinfo` prints `0` on such a CPU.

This session entry selects exact kernels. It has no effect on other CPUs:

```python
options = ort.SessionOptions()
options.add_session_config_entry("session.x64quantprecision", "1")
```

The entry works for `int8` kernels that are fixed in the file. It has no effect on
a kernel that is a graph input (`overridable=True`), or that a `lax.map` or
`lax.scan` body uses from outside. In these cases, quantize the kernel to `uint8`
with a zero point of 128. Its products are exact on every CPU, also without the
entry.

## If the model does not load

With `int8` activations and opset 21 or newer, ONNX Runtime 1.27 to 1.32 can fail
with this message
([onnxruntime#34457](https://github.com/microsoft/onnxruntime/issues/34457)):

```text
[TypeInferenceError] output_dtype INT8 does not match y_zero_point type UINT8.
```

This happens if max pooling follows a quantized activation. The file itself is
valid. Either export with `opset=20`, if the [table](#minimum-opset) allows it, or
keep `int8` activations when you create the session:

```python
options = ort.SessionOptions()
options.add_session_config_entry("session.qdqisint8allowed", "1")
session = ort.InferenceSession(
    model.SerializeToString(), options, providers=["CPUExecutionProvider"]
)
```

## Which operations use integers

ONNX Runtime calculates with integers if it recognizes the pattern, and in
`float32` otherwise. Apart from rounding, the result is the same. To see which
operators it uses, save the optimized graph with
`SessionOptions.optimized_model_filepath` and open it in
[Netron](https://netron.app/). `QGemm`, `MatMulIntegerToFloat` and `QLinearConv`
calculate with integers.

These products are recognized:

- `x @ kernel`, `jnp.tensordot`, `eqx.nn.Linear` and Flax `nnx.Linear`, with or
  without a bias,
- `jnp.einsum`, if the equation is a matrix product such as
  `"bhqd,bhkd->bhqk"`.

These remain in `float32`:

- other `jnp.einsum` equations, for example with several summed axes,
- an `int8` kernel with one scale for each input feature, such as an
  `nnx.Linear` kernel that is quantized without the transpose described
  [above](#export-a-quantized-layer),
- an `int8` kernel with one scale for each block of features.

In a `lax.map` or `lax.scan` body, the pattern is recognized if the body uses the
dequantized array unchanged. An activation must have a single `float32` scale. A
weight must not be transposed or reshaped between `dequantize()` and the loop.

## Fixed four-bit kernels

ONNX Runtime has a fast operator for 4-bit weights, `MatMulNBits`. It is used if
the kernel is stored in the layout `(in, out)`. For
`x @ kernel.dequantize().T`, allow the export to reorder the stored integers:

```python
StateInput(kernel.values, "kernel", overridable=False, allow_layout_change=True)
```

This needs

- opset 21 or newer,
- a kernel that is used once, with fixed values and a known shape,
- one scale for the whole kernel, for each output, or for each block of input
  features.

Declare only the integers of the kernel, not its scales. Their values and dtype
do not change, only their order.

- **Check the accuracy.** By default, `MatMulNBits` also quantizes the
  activations, which causes visible differences. The session entry
  `session.qdq_matmulnbits_accuracy_level` with the value `"1"` keeps them in
  `float32`.
- **In a loop**, call `kernel.dequantize()` outside of the `lax.map` or
  `lax.scan` body. Otherwise, the product is computed in `float32`.
- **For blocks**, use 16, 32, 64, 128 or 256 input features. Larger blocks fail
  in ONNX Runtime 1.28.0, and older versions can
  [return wrong values](https://github.com/microsoft/onnxruntime/issues/28551).

The [optimized graph](#which-operations-use-integers) shows whether `MatMulNBits` is
used.

## Minimum opset

Below the opset in this table, the export raises `NotImplementedError`. The
default opset is 23.

| Feature | Opset |
| --- | ---: |
| `int8` and `uint8` with one scale for the whole array | 10 |
| One scale for each channel | 13 |
| 8-bit floating-point values; `float16` or `bfloat16` scales | 19 |
| `int4`, `uint4`, `int16` and `uint16`; one scale for each block | 21 |
| `FLOAT4E2M1` values | 23 |
| `FLOAT8E8M0` scales | 24 |
| `int2` and `uint2` | 25 |

## Limits

The export was checked with ONNX Runtime on the CPU only.

| Case | Effect | What to do |
| --- | --- | --- |
| `int8` weights on x86 CPUs without VNNI | Wrong values in an optimized session | [Set `session.x64quantprecision`](#x86-cpus-without-vnni) |
| Max pooling after an `int8` activation, from opset 21 | Fails to load in ONNX Runtime 1.27 to 1.32 | [Use opset 20 or a session entry](#if-the-model-does-not-load) |
| Unquantized convolution kernel between quantized activations | ONNX Runtime 1.32 quantizes the kernel itself, with one scale | Quantize the kernel in the model |
| `FLOAT4E2M1` values or `FLOAT8E8M0` scales | The file is valid, but ONNX Runtime has no CPU kernel | Use another type |
| Activation range smaller than its type, such as -127 to 127 for `int8` | The export raises `ValueError` | Use the full range |
| Infinite values in `FLOAT8E5M2` activations | Become ±57344, while lignax keeps them infinite | Avoid infinite values |
| `bfloat16` results | ONNX Runtime lacks most [`bfloat16` arithmetic](known_limitations.md#bfloat16) | Use `float32` |

## Other quantization libraries

The export of Q/DQ nodes does not depend on lignax. To support another library
with its own JAX primitives, see
[Primitives owned by another library](../developer_guide/plugin_system.md#primitives-owned-by-another-library).
