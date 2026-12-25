# API Reference

`jax2onnx` exposes four public entry points:

- `to_onnx(...)` for export
- `@onnx_function` for reusable subgraphs
- `allclose(...)` for JAX-vs-ONNX validation
- `allclose_onnxruntime_web(...)` for ONNX Runtime Web/WASM parity checks

## Common Export Flow

```python
from jax2onnx import to_onnx


model_path = to_onnx(
    fn,
    inputs=[("B", 128)],
    return_mode="file",
    output_path="model.onnx",
)
```

Use string dimensions such as `"B"` when you want symbolic dynamic axes. `None` and
`-1` do not stand for an unknown size here and are refused. If a model accepts only some
sizes, for example multiples of 4, see
[Models that accept only some sizes](known_limitations.md#models-that-accept-only-some-sizes).

For direct file export, set `return_mode="file"` and provide `output_path`. Weights of at
least 1 MiB go to a second file beside the model, such as `model.onnx.data`. Keep both
files together. Another export to the same path replaces them. The second file also allows
models with more than 2 GB, the limit of a single ONNX file.

For a full export validation checklist, see
[Validation & Deployment Readiness](validation.md).

To expose selected weights and buffers as named ONNX inputs with saved defaults
and tensor metadata, pass `state=` to `to_onnx`; see
[Model State as Inputs](state_inputs.md).

For browser deployment with [`onnxruntime-web`](https://onnxruntime.ai/docs/tutorials/web/), use the Web export profile:

```python
model_path = to_onnx(
    fn,
    inputs=[("B", 128)],
    return_mode="file",
    output_path="model.web.onnx",
    export_mode="web",
)
```

`export_mode="web"` keeps the ONNX graph semantics unchanged, but serializes a
single self-contained `.onnx` file instead of spilling large initializers into a
`.onnx.data` sidecar. That is the easiest artifact shape to serve to
`onnxruntime-web/wasm`.

You can export in any thread, for example beside a training loop. Other threads use
JAX as usual in the meantime. If two threads export, the second one waits for the first.
A training step of Flax NNX changes the model in place, so export a copy that you make
between two steps with `nnx.clone(model)`.

## Parameters To Reach For First

- `inputs`: Positional input specs, either concrete arrays, `ShapeDtypeStruct` values, or shape tuples like `("B", 128)`.
- `input_params`: Keyword arguments supplied during tracing, normally fixed at
  export. Values required dynamically by ONNX Functions may become graph inputs;
  inspect the exported interface before treating a flag as a runtime input.
- `return_mode`: `"proto"` for an `onnx.ModelProto`, `"ir"` for the intermediate `onnx_ir.Model`, or `"file"` to serialize directly to disk.
- `export_mode`: `"standard"` for normal serialization, or `"web"` for single-file browser/WASM artifacts.
- `normalization_mode`: Export representation for Flax NNX and Linen GroupNorm,
  and Equinox, Flax NNX, and Linen RMSNorm and LayerNorm.
  `"auto"` (default) follows the plugin's current accuracy selection;
  `"prefer_native"` requests an eligible standard ONNX operator; and
  `"force_decomposed"` emits the explicit primitive graph. See
  [Normalization Representation](#normalization-representation) and
  [Known Limitations](known_limitations.md) for the selection rules and tested
  accuracy limits.
- `prng_mode` selects how the model generates [random numbers](#random-numbers).
  Choose `"threefry"` to reproduce JAX's random bits from a key. The default
  `"onnx"` uses ONNX random operators that ignore the key.
- `inputs_as_nchw` / `outputs_as_nchw`: Adapt the external ONNX interface to NCHW while keeping the traced JAX computation in its original layout.
- `input_names` / `output_names`: Apply stable user-facing names after conversion.
- `state` / `allow_unused_state`: Export chosen arrays of the model as named inputs
  with saved defaults instead of anonymous constants. See
  [Model State as Inputs](state_inputs.md).

## Random Numbers

To supply a different key at each inference call, expose the key's two
`uint32` words as a model input. Use `jax.random.wrap_key_data` inside the
function to reconstruct the typed key.

```python
import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort

from jax2onnx import to_onnx


def sample(words):
    key = jax.random.wrap_key_data(words)
    return jax.random.normal(key, (4,), dtype=jnp.float32)


model = to_onnx(
    sample,
    [jax.ShapeDtypeStruct((2,), jnp.uint32)],
    input_names=["key"],
    prng_mode="threefry",
    opset=26,
)
session = ort.InferenceSession(
    model.SerializeToString(), providers=["CPUExecutionProvider"]
)
words = np.asarray(jax.random.key_data(jax.random.key(42)))
(draw,) = session.run(None, {"key": words})
np.testing.assert_allclose(draw, sample(words), rtol=1e-6, atol=1e-6)
```

In Threefry mode, the same key gives the same random bits as JAX. Floating
samples can differ slightly due to rounding. `bits`, `split` and `fold_in`
need opset 18 or later, and so do samplers such as `normal` and `uniform`.
Both modes use Threefry for `split`. See
[Key-faithful random numbers](known_limitations.md#key-faithful-random-numbers)
for generator, shape and runtime requirements.

## Dtypes and Precision

`to_onnx(...)` exports the computation prepared in JAX. Input types, parameters,
explicit casts, and framework computation settings determine its precision.
Shape-only inputs such as `("B", 128)` default to FP32, even when JAX x64 is
enabled. Use arrays or `jax.ShapeDtypeStruct` to declare other input types.

For FP64, configure the model and typed inputs in an effective JAX x64 context,
and use the same context for `allclose(...)`:

```python
import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx import allclose, to_onnx


def configured_model(x):
    return jnp.sin(x)


with jax.enable_x64():
    model_path = to_onnx(
        configured_model,
        inputs=[jax.ShapeDtypeStruct((2, 128), jnp.float64)],
        return_mode="file",
        output_path="model.f64.onnx",
    )
    matches, message = allclose(
        configured_model,
        model_path,
        inputs=[np.ones((2, 128), dtype=np.float64)],
    )
    assert matches, message
```

The x64 context permits FP64; it does not rewrite explicit FP32 operations or
fixed framework dtype settings. Casting existing FP32 weights to FP64 preserves
their already-rounded values. A declared input type that JAX tracing would
narrow is rejected with a configuration diagnostic.

`enable_double_precision` has been removed from both `to_onnx` and `allclose`.
Passing it with any value, including `False` or `None`, raises `TypeError` before
export or validation. Remove the argument and prepare the model, inputs, and JAX
configuration explicitly.

JAX inputs retain their `weak_type` promotion behaviour, including when passed
through `@onnx_function` or captured by it. For example, a weak FP32 scalar can
combine with an explicitly typed FP16 value in FP16; a strong FP32 operand
instead requests FP32 promotion. NumPy inputs remain strongly typed.

`lax.dot_general` with INT8 or UINT8 operands and an INT32 result uses integer
accumulation through `MatMulInteger`. This also applies to ordinary JAX
computations emitted by optional quantization libraries. Preparing or training
a quantized model remains a separate step before `to_onnx`.
Conversion from FP16, BF16, FP32 or FP64 to INT8 or UINT8 preserves saturation
at the integer limits and maps NaN to zero; integer-to-integer conversions
retain wrapping behaviour.

### Migration from v0.17.1

In v0.17.1, omitting `enable_double_precision` or passing `False` disabled JAX
x64 during export; `True` enabled exporter-wide promotion. Since 0.18.0, export
preserves the caller's effective JAX configuration and the types chosen by the
prepared model. Removing the old argument alone may therefore change results.
To retain an explicitly FP32 computation, configure its parameters and inputs
as FP32, and use a caller-owned `jax.enable_x64(False)` context where needed.
For FP64, prepare the model and typed inputs in an enabled x64 context as above;
enabling x64 alone does not widen fixed FP32 weights or arithmetic.

`allclose` also preserves the caller's matrix-precision configuration instead
of temporarily forcing `jax.default_matmul_precision("float32")`. Use matching
JAX settings for model preparation, export and validation. NumPy reference
inputs whose dtype JAX would narrow are rejected rather than silently changed.
Validate representative inputs against your intended JAX computation when
migrating; portable ONNX floating-point execution is not a bitwise guarantee.

## Normalization Representation

For example, this opts a Fast-Variance GroupNorm into `GroupNormalization` with
opset 21+, while retaining an explicit compatibility artifact for runtimes or
inputs where the exported graph should retain the framework reduction layout:

```python
prefer_native_model = to_onnx(
    fn,
    inputs,
    opset=21,
    normalization_mode="prefer_native",
)
force_decomposed_model = to_onnx(
    fn,
    inputs,
    opset=21,
    normalization_mode="force_decomposed",
)
```

The `"auto"` policy has two steps: first, choose the implementation with the
best reproducible accuracy in a defined test environment and fix its
acceptance bounds; then prefer a native operator if it can replace that choice
while meeting the same bounds. This is a release qualification policy;
`to_onnx` does not benchmark each model. The current selection is an explicit
graph for Flax NNX and Linen GroupNorm, and Equinox, Flax NNX, and Linen
RMSNorm and LayerNorm. Fixed comparative bounds currently cover selected
float32 LayerNorm cases on ONNX Runtime CPU; equivalent bounds for GroupNorm
and RMSNorm have not yet been established.

`"prefer_native"` requests `LayerNormalization` at opset 17+, fast-variance
`GroupNormalization` at opset 21+, or `RMSNormalization` at opset 23+ when the
plugin can map the operation and the ONNX builder supports it. Ineligible
cases use the explicit graph, including slow-variance GroupNorm, statically
empty GroupNorm shapes, and requests below the relevant opset. Linen LayerNorm
with `use_fast_variance=False` traces the original JAX computation in every
mode. Native eligibility does not include a per-model accuracy check; The
selected native LayerNorm cases are tested against separate, looser limits
than `"auto"`, as documented in Known Limitations. Native operators can yield
smaller graphs but may have different runtime precision.

`"force_decomposed"` explicitly chooses the primitive graph at export. Runtime
graph optimization happens after export and may rewrite either graph; the
tested ONNX Runtime configuration preserves the explicit LayerNorm and RMSNorm
paths covered by the tests. See [Known
Limitations](known_limitations.md#scope-of-the-fixed-layernorm-limits) for the
fixed LayerNorm acceptance limits, test conditions, and deployment guidance.

## Browser/WASM Validation

The generated test harness can optionally validate exported models with
`onnxruntime-web/wasm` in Node.js or Chrome/Chromium:

```bash
npm install
JAX2ONNX_VALIDATE_ONNXRUNTIME_WEB=1 poetry run pytest -q tests/primitives/test_nn.py
```

For the browser runner, add:

```bash
npx playwright install chromium
JAX2ONNX_VALIDATE_ONNXRUNTIME_WEB=1 \
JAX2ONNX_ONNXRUNTIME_WEB_RUNNER=chrome \
poetry run pytest -q tests/primitives/test_nn.py
```

When this flag is enabled, generated tests export with `export_mode="web"`, keep
the existing JAX-vs-Python-ONNX-Runtime CPU check, then compare the same ONNX
model and inputs against `onnxruntime-web/wasm`.

For a smaller local smoke run that covers the Quickstart Web model plus
representative generated LAX/JAX NumPy examples, run the explicit smoke scripts:

```bash
scripts/run_onnxruntime_web_smoke.sh
scripts/run_onnxruntime_web_chrome_smoke.sh
```

When Web runtime validation is requested through the central repository check
runner, it runs the full pytest suite with `export_mode="web"` and the selected
runtime runner:

```bash
JAX2ONNX_RUN_ONNXRUNTIME_WEB=1 ./scripts/run_all_checks.sh
JAX2ONNX_RUN_ONNXRUNTIME_WEB_CHROME=1 ./scripts/run_all_checks.sh
```

For browser loading code, validation helpers, CI usage, and troubleshooting, see
[Browser/WASM Deployment](browser_wasm.md).

Use [`@onnx_function`](onnx_functions.md) when repeated callables should become
reusable ONNX functions, and `allclose(...)` when you want a quick numerical
check against ONNX Runtime after export.

::: jax2onnx.user_interface
