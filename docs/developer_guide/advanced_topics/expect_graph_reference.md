# Expected Graph Reference

`expect_graph` checks the structure of an exported model: which operators follow
each other, how often they occur, and which shapes they produce.
[Test cases](../plugin_system.md#test-cases) use it as `post_check_onnx_graph`.

```python
from flax import nnx

from jax2onnx import to_onnx
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG


class MLP(nnx.Module):
    def __init__(self, rngs):
        self.first = nnx.Linear(4, 8, rngs=rngs)
        self.second = nnx.Linear(8, 2, rngs=rngs)

    def __call__(self, x):
        return self.second(nnx.relu(self.first(x)))


model = to_onnx(MLP(nnx.Rngs(0)), [("B", 4)])

check = EG(["Gemm:Bx8 -> Relu:Bx8 -> Gemm:Bx2"], no_unused_inputs=True)
assert check(model)
```

`expect_graph` returns a function that takes a model and returns `True` or
`False`. If a check fails, it prints the reason.

## Patterns

- **Order.** `Gemm -> Relu` means that `Relu` uses an output of `Gemm`. The pattern
  can describe any part of the graph.
- **Shapes.** `Gemm:Bx8` also checks the shape of the first output:

| Size | Matches |
| --- | --- |
| `8` | Only this size |
| `B` | Any known size. The same letter means the same size within the pattern. |
| `?` | Everything, also an unknown size |

- **Operators in between.** `Reshape`, `Squeeze`, `Unsqueeze`, `Flatten`, `Cast`,
  `CastLike`, `Identity`, `Shape`, `Gather`, `Concat`, `Where` and `Add` can occur
  between two operators of the pattern without being named.
- **Numbers at the end** of an operator name are ignored: `block_1` matches `block`.

## Options of a pattern

A pattern can have options:

```python
check = EG([("Gemm -> Relu", {"counts": {"Gemm": 2, "MatMul": 0}})])
assert check(model)
```

| Option | Checks |
| --- | --- |
| `counts` | Exact number of nodes per operator |
| `must_absent` | Operators that must not occur |
| `attrs` | Attributes, for example `{"Softmax": {"axis": -1}}`. They must be set in all nodes of this operator. A default value that is not in the file does not match. |
| `inputs` | Inputs of the **last** operator in the pattern, by position; see below |
| `graph` | Search only in `"top"` (the main graph) or in one [function](#functions) |
| `symbols` | Fix the size of a letter, for example `{"B": 3}` |

Unknown options are ignored without a message, so check the spelling.

| Condition in `inputs` | Meaning |
| --- | --- |
| `{1: {"const": 2.0}}` | Input 1 is a constant with this value |
| `{1: {"const_bool": True}}` | Input 1 is a constant with this boolean value |
| `{1: {"initializer_name": "ratio"}}` | Input 1 has this name |
| `{1: {"absent": True}}` | Input 1 is not used |

## Options of `expect_graph`

| Option | Effect |
| --- | --- |
| `no_unused_inputs=True` | Every input of the model must be used |
| `must_absent=["Not"]` | These operators must not occur |
| `mode="any"` | One matching pattern is enough. `must_absent` and `no_unused_inputs` have no effect in this mode. |
| `symbols={"B": 3}` | Fix the size of a letter in all patterns |
| `search_functions=True` | Search ONNX Functions, too |
| `no_unused_function_inputs=True` | Every input of a function must be used. Requires `search_functions=True`. |
| `explain_on_fail=False` | Do not print the reason |

## Functions

To check a function, use its domain and its name, separated by a colon:

```python
import jax.numpy as jnp

from jax2onnx import onnx_function


@onnx_function
def block(x):
    return jnp.tanh(x) * 2.0


model = to_onnx(lambda x: block(x) + 1.0, [("B", 4)])

check = EG(
    ["block -> Add", ("Tanh -> Mul", {"graph": "custom.block.1:block"})],
    search_functions=True,
)
assert check(model)
```

## Different graphs for float64

ONNX Runtime has no `float64` kernel for some operators, so a model can have other
nodes in `float64` than in `float32`:

- `expect_by_precision(check32, check64)` selects one of two checks by the dtype of
  the model inputs.
- `float64_gelu(shape)` returns the pattern of the approximate `gelu` for the second
  check.
- A `float64` matrix product with a transposed operand is an `Einsum`. The pattern
  `MatMul` matches it, too.

## Limits

- The search does not include the bodies of `If` and `Loop`; see
  [Subgraph Inputs](subgraph_input_handling.md#tests).
- Only the structure is checked. The comparison with the results of JAX is a
  separate part of each test.

## Write an expectation

This command prints a draft for a test case:

```bash
poetry run python scripts/emit_expect_graph.py simple_cnn_dynamic
```

Shorten the draft to what the plugin is responsible for: its operators, and the
shapes where the layout or the number of dimensions changes. A pattern for the
whole graph fails with every unrelated change.

If the test runs with `JAX2ONNX_ENABLE_STACKTRACE_METADATA=1`, also set this
variable for the command. The export then keeps unused nodes.
