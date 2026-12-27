# Readable Models

Tools such as [Netron](https://netron.app/) show the names of nodes, weights and values.
jax2onnx takes these names from your program, so that you can find a layer in the graph:

```python
from flax import nnx
import jax

from jax2onnx import to_onnx


class MLP(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.encoder = nnx.Linear(4, 8, rngs=rngs)
        self.head = nnx.Linear(8, 2, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.head(nnx.relu(self.encoder(x)))


model = to_onnx(MLP(nnx.Rngs(0)), [("B", 4)])
print([node.name for node in model.graph.node])
# ['encoder/Gemm_0', 'Relu_0', 'head/Gemm_0']
print([weight.name for weight in model.graph.initializer])
# ['encoder.kernel', 'encoder.bias', 'head.kernel', 'head.bias']
```

## Where names come from

| In the graph | Name | Example |
| --- | --- | --- |
| Weight | Path from the model to the array | `blocks.0.linear.kernel` |
| Node | Module or scope, operator and a number | `blocks.0/linear/Gemm_0` |
| Value between nodes | Module or scope, and the operation | `blocks.0/add_out_0` |
| Call of an ONNX function | Path of the module, or scope and name of the function | `blocks.0`, `encoder/attend` |
| Result of a call | Name of the call, and the output of the function | `blocks.0/out_0` |
| Body of a loop or branch | The body, in the scope of the loop | `scan_loop_0/Tanh_0` |
| ONNX function | Name of the class or function | `Block` |
| Input of an ONNX function | Name of the parameter, or path of the weight | `x`, `w` |
| Input and output of the model | See [Names of inputs and outputs](api.md#names-of-inputs-and-outputs) | `in_0`, `out_0` |
| Size of an axis | The name in your input shape, or the formula of JAX for a calculated size | `B`, `H*W` |

A name occurs only once in each graph; the number at the end separates equal names. A
second export of the same program gives the same names.

A path follows attributes, list positions and dictionary keys. This works for Flax and
Equinox modules, dictionaries of weights, your own Python objects, and arrays that a
function reads from outside. An array in a global variable or a class attribute has the
name of this variable, for example `MEAN`.

The path starts at the innermost object that contains all layers. An object or a function
that only wraps the model adds nothing: `wrapper.model.head.kernel` becomes `head.kernel`.
Flax Linen collections such as `params` and the class name of a Linen model are left out
too. If a Linen module calls one of its methods, the scope contains the name of this
method, for example `encoder/attend/Gemm_0`. Private helpers, whose names begin with an
underscore, do not appear.

Transformations such as `jax.jit`, `nnx.remat` and `eqx.filter_vmap` do not change the
names. A function under `jax.jit` that reads no weights adds its own name, for example
`activation/Tanh_0`.

## Give your own names

JAX does not record the names of variables. After `y = jnp.exp(x)`, the node is called
`Exp_0`. These functions set a name:

| Function | Names |
| --- | --- |
| `input_names` and `output_names` of `to_onnx` | The inputs and outputs of the model |
| `jax.named_scope("attention")` | All nodes in the block, for example `attention/Exp_0` |
| `jax.ad_checkpoint.checkpoint_name(y, "logits")` | One value |
| `@onnx_function(type="Encoder")` | The ONNX function |
| `model_name` of `to_onnx` | The graph |

```python
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp


def score(query: jax.Array, keys: jax.Array) -> jax.Array:
    with jax.named_scope("attention"):
        logits = checkpoint_name(keys @ query, "logits")
        return jnp.exp(logits) / 2


model = to_onnx(score, [(4,), ("B", 4)], input_names=["query", "keys"])
for node in model.graph.node:
    print(node.name, list(node.input), list(node.output))
```

```text
attention/Einsum_0 ['keys', 'query'] ['attention/logits']
attention/Exp_0 ['attention/logits'] ['attention/jnp_exp_out_0']
attention/Div_0 ['attention/jnp_exp_out_0', 'attention/const_1'] ['out_0']
```

An array that the program creates while it runs has no path. It is called `const_0`, for
example.

Names inside a graph are made for people and can change between versions. If another
program must find a weight, declare it as [state](state_inputs.md).
