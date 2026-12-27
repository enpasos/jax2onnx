# ONNX Functions

`@onnx_function` turns a Python function or module class into a named ONNX
function. The exported graph then shows one node for each call instead of all
operations inside it. This keeps large models readable in tools such as
[Netron](https://netron.app/).

## Example

```python
from flax import nnx

from jax2onnx import onnx_function, to_onnx


@onnx_function
class MLPBlock(nnx.Module):
    def __init__(self, dim, *, rngs):
        self.linear1 = nnx.Linear(dim, dim, rngs=rngs)
        self.linear2 = nnx.Linear(dim, dim, rngs=rngs)
        self.batchnorm = nnx.BatchNorm(dim, use_running_average=True, rngs=rngs)

    def __call__(self, x):
        return nnx.gelu(self.linear2(self.batchnorm(nnx.gelu(self.linear1(x)))))


class MyModel(nnx.Module):
    def __init__(self, dim, *, rngs):
        self.block1 = MLPBlock(dim, rngs=rngs)
        self.block2 = MLPBlock(dim, rngs=rngs)

    def __call__(self, x):
        return self.block2(self.block1(x))


model = to_onnx(MyModel(256, rngs=nnx.Rngs(0)), [(100, 256)])
print([(node.op_type, node.domain) for node in model.graph.node])
# [('MLPBlock', 'custom.MLPBlock.1'), ('MLPBlock', 'custom.MLPBlock.2')]
```

[Open this model in Netron](https://netron.app/?url=https://huggingface.co/enpasos/jax2onnx-models/resolve/main/model_with_function.onnx).
The [example models](examples.md) contain further ones, such as the
`onnx_functions_*` rows.

A decorated function works in the same way:

```python
import jax.numpy as jnp


@onnx_function
def block(x):
    return jnp.tanh(x) + 1.0


two_calls = to_onnx(lambda x: block(block(x)), [("B", 4)])
print(len(two_calls.functions))  # 1: both calls share one definition
```

## Options

| Option | Default | Effect |
| --- | --- | --- |
| `type` | Name of the class or function | Name of the ONNX function. `name` is an alias. |
| `namespace` | `"custom"` | First part of the domain |
| `unique` | `False` | Let modules with equal weights share one definition |

```python
@onnx_function(type="Scale", namespace="my.model", unique=True)
def scale(x, factor):
    return x * factor
```

An ONNX function is identified by its name and its domain. jax2onnx numbers the
domains, so that different definitions of one name can coexist:

| `unique` | First definition | Second definition |
| --- | --- | --- |
| `False` | `custom.MLPBlock.1` | `custom.MLPBlock.2` |
| `True` | `custom.MLPBlock.unique` | `custom.MLPBlock.unique.2` |

## Arguments and results

Arguments and results can be any pytree. Arrays become inputs and outputs of the
function, [named](readable_models.md) after the parameters, dictionary keys and
fields. Other arguments, such as Python numbers and strings, become part of the
definition.

## When calls share a definition

Two calls share one definition if they

- use the same function or module instance (with `unique=True`, an instance with
  equal weights is enough),
- compute the same. This includes the weights at the time of the call, the shapes
  and dtypes, Python arguments such as a flag, and the precision settings of JAX.

Otherwise, each call gets its own definition.

## JAX transformations

- **`jax.vmap`** keeps the function. Its definition computes the whole batch.
- **`jax.grad`**, `jax.vjp` and `jax.jvp` export the operations of the derivative
  without a function node.

## Limits

- **Decorating twice** with a different `type` or `namespace` raises an error.
- **Methods:** write `@onnx_function` below `@staticmethod`, `@classmethod` and
  `@property`.
