# Validation

An exported model is ready for deployment when four checks pass:

1. The file is valid ONNX.
2. ONNX can infer the shapes in the graph.
3. The target runtime loads and runs the file.
4. The outputs match JAX within a tolerance that suits the model.

## Run the checks

```python
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort

from jax2onnx import allclose, to_onnx


def model(x):
    return jnp.sin(x) + 0.5 * x


path = to_onnx(
    model,
    inputs=[("B", 16)],
    return_mode="file",
    output_path="model.onnx",
)
x = np.random.default_rng(0).normal(size=(2, 16)).astype(np.float32)

# 1. Valid ONNX
onnx.checker.check_model(path, full_check=True)

# 2. Shape inference
onnx.shape_inference.infer_shapes(onnx.load(path), strict_mode=True)

# 3. Load and run
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
session.run(None, {session.get_inputs()[0].name: x})

# 4. Compare with JAX
matches, message = allclose(model, path, inputs=[x], rtol=1e-5, atol=1e-5)
assert matches, message
```

If the model has variable dimensions, repeat steps 3 and 4 with several sizes:

```python
for batch in (1, 3, 8):
    x = np.random.default_rng(batch).normal(size=(batch, 16)).astype(np.float32)
    matches, message = allclose(model, path, inputs=[x], rtol=1e-5, atol=1e-5)
    assert matches, message
```

## What `allclose` checks

`allclose` runs the file with ONNX Runtime on the CPU, with one thread and
without graph optimizations. For each output it checks that

- the shapes are equal,
- floating-point values satisfy `|jax - onnx| <= atol + rtol * |onnx|`, where
  NaN matches NaN,
- integers and booleans are equal.

The defaults are `rtol=1e-3` and `atol=1e-5`. If a dtype is different, `allclose` gives a
warning. From version 1.0, it will return `False` then.

Two options select what your application uses:

| Option | Effect |
| --- | --- |
| `optimize=True` | ONNX Runtime optimizes the graph, as it does by default. It then replaces operators. |
| `runtime="node"`, `"chromium"`, `"firefox"` or `"webkit"` | [ONNX Runtime Web](browser_wasm.md#compare-with-jax) runs the file in Node.js or in a browser. |

The result does not cover other execution providers, such as CUDA. Repeat the
comparison with the provider you use. `bfloat16` inputs and outputs need
[another way to pass arrays](known_limitations.md#bfloat16).

## Choose inputs and tolerances

- **Use typical inputs.** Zeros or constants hide errors, and they make
  normalization layers divide by almost zero.
- **Fit the tolerance to the dtype.** The relative spacing of numbers is about
  `1e-3` in `float16`, `1e-7` in `float32` and `2e-16` in `float64`. Rounding
  errors grow with the depth of the model.
- **Treat quantized models separately.** A tiny difference before rounding can
  change an integer by one. See
  [Compare with JAX](quantization_qdq.md#compare-with-jax).

[Numerical Accuracy](numerical_accuracy.md) lists the functions for which
larger differences are known.

## Check an installation

This command exports 16 small JAX, Flax and Equinox models, runs them with several
input sizes and compares the results with JAX. It needs no checkout of the
repository:

```bash
python -m jax2onnx.validation
```

The models cover attention with a cache, recurrent layers, control flow and random
numbers. On the CPU, the command runs them with and without graph
optimizations. Options add other opsets and runtimes, and write a report:

```bash
python -m jax2onnx.validation --opset 18 --opset 23 \
  --target cpu --target node --target chromium \
  --markdown report.md --json report.json
```

[Validation Results](../about/validation_results.md) contains the reports of the
releases.

## Policies

[RL Policy Deployment](rl_policy_deployment.md) adds checks for the action of a
policy.

## Report a problem

Please include in an [issue](https://github.com/enpasos/jax2onnx/issues):

- a minimal JAX function or module and the `to_onnx(...)` call,
- the error message, and which of the four checks failed,
- the versions of jax2onnx, JAX, ONNX and ONNX Runtime.
