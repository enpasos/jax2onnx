# Browser/WASM Deployment

[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) runs ONNX models
in the browser and in Node.js. This page exports a model for it, loads the model
in JavaScript, and compares the results with JAX.

## Export for the web

```python
from jax2onnx import to_onnx
from jax2onnx.quickstart import build_quickstart_web_model

model = build_quickstart_web_model()

to_onnx(
    model,
    [("B", 8)],
    return_mode="file",
    output_path="web_mlp.onnx",
    export_mode="web",
)
```

`export_mode="web"` writes all weights into the `.onnx` file. The default mode
moves large weights to a second file, which is harder to serve and to cache. The
graph is the same in both modes.

## Run in the browser

Install the runtime in your web application:

```bash
npm install onnxruntime-web
```

Then load the file from your server:

```javascript
import * as ort from "onnxruntime-web/wasm";

const session = await ort.InferenceSession.create("/models/web_mlp.onnx", {
  executionProviders: ["wasm"],
});

const x = new ort.Tensor("float32", new Float32Array(2 * 8).fill(0.5), [2, 8]);
const results = await session.run({ in_0: x });
const output = results.out_0;
```

`in_0` and `out_0` are the default names. Choose others with `input_names` and
`output_names`. The model accepts any batch size, but each tensor needs a concrete
shape such as `[2, 8]`.

## Models that change their state

A model can [pass its state on to the next run](faithful_inference.md#state-that-changes),
for example the cache of an attention layer. The exported file stores the first state as
the default value of the inputs. ONNX Runtime Web cannot replace default values, so remove
them:

```python
from flax import nnx
import onnx

attention = nnx.MultiHeadAttention(2, 8, decode=True, rngs=nnx.Rngs(0))
attention.init_cache((1, 5, 8))
decoder = to_onnx(attention, [(1, 1, 8)], input_names=["token"], output_names=["y"])

inputs = {value.name for value in decoder.graph.input}
for tensor in list(decoder.graph.initializer):
    if tensor.name in inputs:
        decoder.graph.initializer.remove(tensor)
onnx.save(decoder, "decoder.onnx")
```

The first run then needs the state, too. An empty cache consists of zeros:

```javascript
let state = {
  "state.cache_index": new ort.Tensor("int32", [0], []),
  "state.cached_key": new ort.Tensor("float32", new Float32Array(40), [1, 5, 2, 4]),
  "state.cached_value": new ort.Tensor("float32", new Float32Array(40), [1, 5, 2, 4]),
};
for (const token of tokens) {
  const { y, ...changed } = await session.run({ token, ...state });
  state = Object.fromEntries(
    Object.entries(changed).map(([name, value]) => [name.replace("new_", ""), value]),
  );
}
```

## Compare with JAX

`allclose` can run the file in Node.js or in a browser. This needs Node.js 20 or newer
and two npm packages in the working directory. Without a browser, `onnxruntime-web` is
enough:

```bash
npm install onnxruntime-web playwright
npx playwright install --with-deps chromium firefox webkit
```

```python
import numpy as np

from jax2onnx import allclose

x = np.arange(16, dtype=np.float32).reshape(2, 8) / 8
matches, message = allclose(
    model,
    "web_mlp.onnx",
    [x],
    rtol=1e-5,
    atol=1e-5,
    runtime="node",  # or "chromium", "firefox", "webkit"
    optimize=True,  # as in the browser example above
)
assert matches, message
```

If you have only the file, use
[`allclose_onnxruntime_web`](api.md#jax2onnx.user_interface.allclose_onnxruntime_web).
It compares ONNX Runtime Web with ONNX Runtime in Python.

Every release is compared with JAX in Node.js, Chromium, Firefox and WebKit, the
engine of Safari. [Validation Results](../about/validation_results.md) lists the
models, dtypes and differences.

## Limits

- **Only the WebAssembly backend is tested.** Models may run with WebGPU or WebNN, but
  check the results yourself.
- **The model must fit into memory.** WebAssembly can use at most 4 GB, including the
  inputs and intermediate results.
- **Several threads** need a page that is
  [cross-origin isolated](https://developer.mozilla.org/en-US/docs/Web/API/Window/crossOriginIsolated).
- **Some dtypes need a special JavaScript array.** `int64` values are a `BigInt64Array`.
  `float16` values are a `Uint16Array` or, in recent browsers, a `Float16Array`.
- **The kernels are those of the CPU.** The
  [kernel gaps](../about/dependencies.md#onnx-runtime-kernel-gaps) of ONNX Runtime
  apply here, too.

## Troubleshooting

| Problem | Solution |
| --- | --- |
| The browser cannot find a `.wasm` file | Set `ort.env.wasm.wasmPaths` to the folder that serves the files of `onnxruntime-web`. |
| `Got invalid dimensions` | Pass a tensor with the shape that the model declares. Only a named dimension such as `"B"` accepts any size. |
| `Cannot find package 'onnxruntime-web'` | Run `npm install onnxruntime-web` in the working directory. |
| `Executable doesn't exist` | Playwright has no browser yet. Run `npx playwright install --with-deps chromium`. |

## Checks for contributors

A pull request runs a small Node.js check in CI. A nightly workflow runs all
generated tests in Node.js and Chromium. To run them locally, install the packages
with `npm ci` first:

| Check | Command |
| --- | --- |
| Small, Node.js | `scripts/run_onnxruntime_web_smoke.sh` |
| Small, Chromium | `scripts/run_onnxruntime_web_chrome_smoke.sh` |
| All tests, Node.js | `JAX2ONNX_RUN_ONNXRUNTIME_WEB=1 ./scripts/run_all_checks.sh` |
| All tests, Chromium | `JAX2ONNX_RUN_ONNXRUNTIME_WEB_CHROME=1 ./scripts/run_all_checks.sh` |

To add the comparison to selected generated tests, set a variable for pytest:

```bash
JAX2ONNX_VALIDATE_ONNXRUNTIME_WEB=1 poetry run pytest -q tests/primitives/test_nn.py
```

`JAX2ONNX_ONNXRUNTIME_WEB_RUNNER` selects `node`, `chromium`, `firefox` or `webkit`.
