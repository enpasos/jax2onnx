# Quantized Models (Q/DQ)

A model quantized with [lignax](https://pypi.org/project/lignax/) exports as a
Q/DQ graph: weights are stored in their quantized type and read through
`DequantizeLinear`, and activations pass through a `QuantizeLinear` →
`DequantizeLinear` pair. A runtime can compute this graph as written, or
recognize the pattern and use integer kernels.

Lignax is optional and needs Python 3.12 and JAX 0.11.1 or newer:

```bash
pip install jax2onnx lignax
```

## Export a Quantized Layer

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

Three parts of this example matter:

* **`lowering_context(mode="qdq")` surrounds `to_onnx`.** Without it, lignax
  traces plain arithmetic, which no runtime turns into integer kernels. If the
  context is entered inside the model instead, `@onnx_function` bodies miss it,
  because they are traced later.
* **The kernel is an argument of the exported callable.** `Partial` binds it
  while keeping its arrays visible to `state=`.
* **`StateInput` names the stored codes.** Lignax requires this, so that the
  weights are not folded back to floats during tracing. `overridable=False`
  stores them as a fixed initializer, which ONNX Runtime needs to use its 4-bit
  kernel. See [Model State as Inputs](state_inputs.md).

## Minimum Opset

The export raises `NotImplementedError` and names the required opset when the
target is too old. The default opset 23 covers everything up to the last two
rows.

| Feature | Opset |
|:--|:--|
| INT8, UINT8 codes with one scale per tensor | 10 |
| One scale per channel | 13 |
| FP8 codes; FP16 or BF16 scales | 19 |
| INT4, UINT4, INT16, UINT16 codes; one scale per block | 21 |
| `FLOAT4E2M1` codes | 23 |
| `FLOAT8E8M0` scales | 24 |
| INT2, UINT2 codes | 25 |

## If the Model Does Not Load

With INT8 activations at opset 21 or later, ONNX Runtime 1.27 to 1.32 can fail
while it optimizes the graph
([microsoft/onnxruntime#34457](https://github.com/microsoft/onnxruntime/issues/34457)):

```text
[TypeInferenceError] output_dtype INT8 does not match y_zero_point type UINT8.
```

The runtime fails on a quantized activation that is followed by `Transpose`,
`Reshape`, `Squeeze`, `Unsqueeze`, `Slice` or `MaxPool`, for example when a
model quantizes an array and then splits it into attention heads. The export
applies the first five before the quantization, which gives the same values, so
only `MaxPool` remains. The file is valid in that case too. Use one of these
workarounds:

* Export with `opset=20`, if the [table above](#minimum-opset) allows it.
* Keep INT8 activations in INT8 when creating the session:

    ```python
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.add_session_config_entry("session.qdqisint8allowed", "1")
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    ```

## Compare with JAX

Compare once with `ORT_DISABLE_ALL` to check the export itself, then with the
optimization level you deploy. For 4-bit weights without quantized activations,
also set `session.qdq_matmulnbits_accuracy_level` to `"0"`. Otherwise ONNX
Runtime quantizes the activations too, and results move away from JAX. It also
quantizes a float convolution kernel between two quantized activations.

[Q/DQ Graphs](known_limitations.md#qdq-graphs) lists these cases, the layers
that reach integer kernels and the types without CPU kernels.

If the two sessions differ by more than rounding on an x86 CPU, see the next
section.

## x86 CPUs without VNNI

On x86 CPUs that have AVX2 or AVX-512 but not VNNI, the integer kernels of ONNX
Runtime add products of UINT8 activations and INT8 weights in 16 bits, and large
sums saturate. The file is valid and `ORT_DISABLE_ALL` returns the values of
JAX, but an optimized session can be far off. On Linux,
`grep -c vnni /proc/cpuinfo` prints `0` on such a CPU.

ONNX Runtime has exact kernels for these CPUs, which a session entry selects.
The entry has no effect on other CPUs:

```python
options = ort.SessionOptions()
options.add_session_config_entry("session.x64quantprecision", "1")
```

ONNX Runtime then converts the INT8 kernels that are fixed in the file to
UINT8. It cannot convert a kernel that reaches its product as an input: one
exported with `overridable=True`, or one that a `lax.map` or `lax.scan` body
closes over. A kernel whose codes are UINT8 with a zero point of 128 is
multiplied exactly on every CPU, in each of these positions and without the
entry.

## Other Quantization Libraries

The node emission does not depend on lignax. To support another library that
defines its own JAX primitives, see
[Primitives Owned by Another Library](../developer_guide/plugin_system.md#primitives-owned-by-another-library).
