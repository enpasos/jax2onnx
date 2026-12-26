# Readable Models

Tools such as [Netron](https://netron.app) show the names of nodes, weights and
values. jax2onnx takes these names from your program, so you can find a layer of
the model in the graph.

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
print([weight.name for weight in model.graph.initializer])
```

```text
['encoder/Gemm_0', 'Relu_0', 'head/Gemm_0']
['encoder.kernel', 'encoder.bias', 'head.kernel', 'head.bias']
```

## Where names come from

| In the graph | Name | Example |
| --- | --- | --- |
| Weight | Path from the exported function to the array | `blocks.0.linear.kernel` |
| Node | Module or scope, operator and a number | `blocks.0/linear/Gemm_0` |
| Value between nodes | Module or scope, and the operation | `blocks.0/add_out_0` |
| Call of an ONNX function | Path of the module, or scope and name of the function | `blocks.0`, `encoder/attend` |
| Result of a call | Name of the call, and the output of the function | `blocks.0/out_0` |
| Loop or branch body | The body, inside the scope of the loop | `scan_loop_0/Tanh_0` |
| ONNX function | Name of the class or function | `Block` |
| Input of a function | Name of the parameter, or path of the weight | `x`, `w` |
| Input and output of the model | See [Compatibility](../about/compatibility.md#the-exported-model) | `in_0`, `out_0` |
| Size of an axis | The name in your input shape, or the formula of JAX for a calculated size | `B`, `H*W` |

The numbers count equal names within one scope. A name occurs only once in each
graph, and a second export of the same program gives the same names.

Paths follow attributes, list positions and dictionary keys. This works for Flax
NNX, Flax Linen and Equinox modules, for dictionaries of weights, for your own
Python objects, and for arrays that a function reads from its surroundings. An
array in a global variable or in a class attribute has the name of that variable,
such as `MEAN`.

## Give your own names

JAX does not record the names of variables. `y = jnp.exp(x)` therefore appears as
`Exp_0`. These functions add a name:

| Function | Names |
| --- | --- |
| `input_names=` and `output_names=` of `to_onnx` | the inputs and outputs of the model |
| `jax.named_scope("attention")` | all nodes in the block: `attention/Exp_0` |
| `jax.ad_checkpoint.checkpoint_name(y, "logits")` | one value |
| `@onnx_function(type="Encoder")` | the ONNX function |
| `model_name=` of `to_onnx` | the graph |

```python
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp

from jax2onnx import to_onnx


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

A weight that the program creates while it runs has no path. It is called
`const_0`, for example.

Names inside a graph help people to read it, but can change between releases. To
address a weight from another program, declare it as
[state](state_inputs.md).
