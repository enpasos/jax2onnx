# Getting Started

This page takes you from the installation to a checked ONNX file.

## Install

```bash
pip install jax2onnx
```

jax2onnx needs Python 3.11 or newer. The installation includes JAX, Flax,
Equinox, ONNX and ONNX Runtime; [Dependencies](../about/dependencies.md) lists
the tested versions.

## Export a function

```python
import jax.numpy as jnp

from jax2onnx import to_onnx


def scale_and_shift(x):
    return 2.0 * jnp.tanh(x) + 1.0


to_onnx(
    scale_and_shift,
    [("B", 32)],
    return_mode="file",
    output_path="function.onnx",
)
```

The second argument lists one entry per function argument. A tuple is the shape
of a `float32` input. A name such as `"B"` keeps that dimension variable, so the
exported model accepts any batch size.

## Export a model

A model is exported like a function. This is a small Flax NNX network:

```python
from flax import nnx


class MLP(nnx.Module):
    def __init__(self, din, dmid, dout, *, rngs):
        self.linear1 = nnx.Linear(din, dmid, rngs=rngs)
        self.bn = nnx.BatchNorm(dmid, use_running_average=True, rngs=rngs)
        self.dropout = nnx.Dropout(rate=0.1, deterministic=True, rngs=rngs)
        self.linear2 = nnx.Linear(dmid, dout, rngs=rngs)

    def __call__(self, x):
        x = nnx.gelu(self.dropout(self.bn(self.linear1(x))))
        return self.linear2(x)


model = MLP(din=30, dmid=20, dout=10, rngs=nnx.Rngs(0))
to_onnx(model, [("B", 30)], return_mode="file", output_path="mlp.onnx")
```

The file records what the model computes at the time of the export. Select
inference behavior first, as `use_running_average=True` and
`deterministic=True` do here, or call `model.eval()`; see
[Faithful Inference](faithful_inference.md).

[Open this model in Netron](https://netron.app/?url=https://huggingface.co/enpasos/jax2onnx-models/resolve/main/my_callable.onnx)
to see the resulting graph.

For **Equinox**, pass the model, or `jax.vmap(model)` if it handles one sample at
a time. For **Flax Linen**, pass a function that applies the module to its
variables:

```python
import jax
from flax import linen as nn

module = nn.Dense(4)
variables = module.init(jax.random.key(0), jnp.ones((1, 30)))
to_onnx(
    lambda x: module.apply(variables, x),
    [("B", 30)],
    return_mode="file",
    output_path="dense.onnx",
)
```

## Check the result

`allclose` runs the JAX model and the ONNX file on the same input and compares
the outputs:

```python
import numpy as np

from jax2onnx import allclose

x = np.random.default_rng(0).normal(size=(4, 30)).astype(np.float32)
matches, message = allclose(model, "mlp.onnx", inputs=[x])
assert matches, message
```

[Validation](validation.md) describes the full check before a deployment.

## Next steps

- [ONNX Functions](onnx_functions.md) keep the module structure visible in the
  exported graph.
- [Model State as Inputs](state_inputs.md) gives weights stable names.
- [Browser/WASM Deployment](browser_wasm.md) runs a model in the browser.
- [API Reference](api.md) lists all options of `to_onnx`.

## Troubleshooting

**`No plugins registered for primitive '...'`.** The function uses a JAX
primitive that jax2onnx does not support. Check
[Supported Components](supported_components.md), then
[open an issue](https://github.com/enpasos/jax2onnx/issues) with a minimal
example or write a [plugin](../developer_guide/plugin_system.md).

**`NotImplementedError` that names an opset.** Export with that opset, for
example `to_onnx(..., opset=26)`, if your runtime supports it. See
[Known Limitations](known_limitations.md#minimum-opsets).

**A function such as `jax.nn.gelu` exports as many small nodes.** During the
export, jax2onnx replaces some JAX functions by versions it recognizes. A
reference that was stored earlier, also by `from jax.nn import gelu`, still
points to the original, so the export contains JAX's decomposition. The result
is the same, but the graph is larger. Look the function up when it is called:

```python
fn = lambda x: jax.nn.gelu(x)  # exports as one Gelu node
stored = jax.nn.gelu  # to_onnx(stored, ...) exports the decomposition
```

**The file does not load in ONNX Runtime.** See
[limits of ONNX Runtime](known_limitations.md#limits-of-onnx-runtime). To see
which line of the model produced a node, use
[Stacktrace Metadata](stacktrace_metadata.md).
