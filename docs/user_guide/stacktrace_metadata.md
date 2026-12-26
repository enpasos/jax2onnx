# Stacktrace Metadata

jax2onnx can record for each ONNX node where it comes from. This helps to find
the line of your model behind a node.

Set an environment variable for the export:

```bash
JAX2ONNX_ENABLE_STACKTRACE_METADATA=1 python export_model.py
```

Netron then shows the origin among the properties of a node:

![Origin of a node in Netron](https://github.com/user-attachments/assets/87201dae-d91b-45be-ab4c-610080a1acad)

For complete call stacks, add `JAX2ONNX_STACKTRACE_DETAIL=full`:

```bash
JAX2ONNX_ENABLE_STACKTRACE_METADATA=1 JAX2ONNX_STACKTRACE_DETAIL=full \
  python export_model.py
```

![Call stacks of a node in Netron](https://github.com/user-attachments/assets/5e6c027c-e063-4e8d-a541-8195af585562)

| Key | Content | Detail |
| --- | --- | --- |
| `pkg.jax2onnx.callsite` | Function and line that called the JAX operation | Default |
| `pkg.jax2onnx.plugin` | Plugin and line that created the node | Default |
| `pkg.jax2onnx.jax_traceback` | Call stack in your model | `full` |
| `pkg.jax2onnx.stacktrace` | Call stack in jax2onnx | `full` |

Some JAX functions, such as `jnp.sin`, are replaced during the export. For them,
`callsite` names the replacement in jax2onnx. Use `jax_traceback` to find the
line in your model.

To read the entries in Python:

```python
import os

import jax.numpy as jnp

from jax2onnx import to_onnx

os.environ["JAX2ONNX_ENABLE_STACKTRACE_METADATA"] = "1"
os.environ["JAX2ONNX_STACKTRACE_DETAIL"] = "full"


def model(x):
    return jnp.sin(x) + 1.0


exported = to_onnx(model, [(2,)])
for node in exported.graph.node:
    metadata = {entry.key: entry.value for entry in node.metadata_props}
    print(node.op_type, metadata["pkg.jax2onnx.jax_traceback"], sep="\n")
```
