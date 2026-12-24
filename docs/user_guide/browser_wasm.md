# Browser/WASM Deployment

An exported model can run in a web page with
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/). The data of the
user stays in the browser, and no server has to compute anything. The runtime also
works in Node.js, where `InferenceSession.create` takes the bytes of the file.

## Export

Use `export_mode="web"` to get a single `.onnx` file:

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

The graph is the same as in a normal export. Weights never go to a separate
`.onnx.data` file, which a browser would have to load as well. A symbolic size
such as `"B"` stays variable, so the page can run any batch size.

## Run

Install the runtime in your web application:

```bash
npm install onnxruntime-web
```

Load the model and run it with the WebAssembly backend:

```javascript
import * as ort from "onnxruntime-web/wasm";

ort.env.wasm.numThreads = 1;

const session = await ort.InferenceSession.create("/models/web_mlp.onnx", {
  executionProviders: ["wasm"],
});

const values = Float32Array.from({ length: 16 }, (_, index) => index / 8);
const input = new ort.Tensor("float32", values, [2, 8]);
const results = await session.run({ in_0: input });
const output = results.out_0;
console.log(output.dims, output.data);
```

`in_0` and `out_0` are the default names. Choose your own with `input_names` and
`output_names`. More than one thread needs a page that is
[cross-origin isolated](https://developer.mozilla.org/en-US/docs/Web/API/Window/crossOriginIsolated).

Your bundler or web server must also serve the `.wasm` file of the runtime. If it
is not next to the script, set `ort.env.wasm.wasmPaths`.

## Compare with JAX

`allclose` can run the exported file in Node.js or in a browser and compare the
result with JAX. This needs Node.js 20 or later and these npm packages in the
working directory:

```bash
npm install onnxruntime-web playwright
npx playwright install --with-deps chromium firefox webkit
```

Node.js alone needs only `onnxruntime-web`.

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
    optimize=True,  # as in the page above
)
assert matches, message
```

If the packages are in another directory, pass it as `npm_directory`. To check a
file without its JAX function, use `allclose_onnxruntime_web`. It compares ONNX
Runtime Web with ONNX Runtime in Python.

Every release is compared with JAX in Node.js, Chromium, Firefox and WebKit, the
engine of Safari. See [Validation Results](../about/validation_results.md) for the
models, types and differences.

## Limits

- **Only the WebAssembly backend is tested.** Models may run with WebGPU or WebNN,
  but check the results yourself.
- **The model must fit into memory.** WebAssembly can address at most 4 GB,
  including inputs and intermediate results.
- **Some types have no JavaScript array.** The values of a float16 tensor are a
  `Uint16Array` or, in recent browsers, a `Float16Array`. Tensors of int64 use a
  `BigInt64Array`. Complex numbers are pairs of real numbers in a last axis.
- **Operators are those of the CPU.** The
  [kernel gaps](../about/dependencies.md#onnx-runtime-kernel-gaps) of ONNX Runtime
  apply here too.

## Troubleshooting

- **`Cannot find package 'onnxruntime-web'`:** Run `npm install onnxruntime-web` in
  the working directory, or pass `npm_directory`.
- **`Executable doesn't exist`:** Playwright has no browser yet. Run
  `npx playwright install --with-deps chromium`.
- **The page does not find a `.wasm` file:** Set `ort.env.wasm.wasmPaths` to the
  directory from which your server delivers it.
- **`Got invalid dimensions`:** The array has another shape than the model expects.
  `"B"` accepts any batch size, but all other sizes are fixed.

## Checks for contributors

The tests of the repository can run in ONNX Runtime Web too. Install the packages
with `npm ci`, and then use one of these commands:

```bash
scripts/run_onnxruntime_web_smoke.sh
scripts/run_onnxruntime_web_chrome_smoke.sh
JAX2ONNX_VALIDATE_ONNXRUNTIME_WEB=1 poetry run pytest -q tests/primitives/test_nn.py
JAX2ONNX_RUN_ONNXRUNTIME_WEB=1 ./scripts/run_all_checks.sh
```

The variable `JAX2ONNX_ONNXRUNTIME_WEB_RUNNER` selects `node`, `chromium`,
`firefox` or `webkit`. The full suite in Node.js and Chromium also runs every night
if there are new commits.
