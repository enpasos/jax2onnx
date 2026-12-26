# Browser/WASM Deployment

[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) runs ONNX models
in the browser and in Node.js. This page exports a model for it, loads the model
in JavaScript, and checks the results.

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
const results = await session.run({ [session.inputNames[0]]: x });
const output = results[session.outputNames[0]];
```

The model accepts any batch size, but each tensor needs a concrete shape such as
`[2, 8]`.

## Validate the export

`allclose_onnxruntime_web` runs the file with ONNX Runtime Web and with ONNX
Runtime in Python, and compares the outputs. It does not run JAX. Use
[`allclose`](validation.md) for the comparison with JAX.

The function needs Node.js and scripts that are not part of the pip package. Run
it in a [checkout of the repository](../about/contributing.md), after `npm ci`:

```python
import numpy as np

from jax2onnx import allclose_onnxruntime_web

x = np.arange(16, dtype=np.float32).reshape(2, 8) / 8
matches, message = allclose_onnxruntime_web(
    "web_mlp.onnx", [x], rtol=1e-5, atol=1e-5
)
assert matches, message
```

To test in a real browser, run `npx playwright install chromium` and pass
`runner="chrome"`.

## Troubleshooting

| Problem | Solution |
| --- | --- |
| The browser cannot find a `.wasm` file | Set `ort.env.wasm.wasmPaths` to the folder that serves the files of `onnxruntime-web`. |
| The shape or type of an input is wrong | Pass a tensor with the rank and dtype that the model declares. |
| `Node.js command not found` | Install Node.js. |
| `onnxruntime-web is not installed` | Run `npm ci` in the root of the repository. |
| Chromium does not start | Run `npx playwright install chromium`. To use an installed Google Chrome, set `JAX2ONNX_ONNXRUNTIME_WEB_BROWSER=chrome`. |

## Checks for contributors

A pull request runs a small Node.js check in CI. A nightly workflow runs all
generated tests in Node.js and Chromium. To run them locally:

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

`JAX2ONNX_ONNXRUNTIME_WEB_RUNNER=chrome` switches these tests from Node.js to
Chromium.
