# IR Optimizer

The optimizer simplifies the graph after all plugins have run. A plugin can
therefore add the nodes that are correct for its own operation, for example a
`Transpose` before and after a convolution. The optimizer removes those that
cancel out between two layers.

A pass must not change what the model computes. At most, the rounding in ONNX
Runtime may differ.

## Passes

The passes run in this order. Each one finishes on the main graph, on all ONNX
Functions and on the bodies of loops and branches before the next one starts. The list
is `_OPTIMIZER_PASSES` in `converter/ir_optimizations.py`.

| Pass | Effect |
| --- | --- |
| `name_fix` ¹ | Gives every value a unique name |
| `remove_identities` ¹ | Removes `Identity` nodes. One stays if a graph or a body returns an input, a constant or a value from outside. |
| `store_known_shapes` ¹ | Replaces a calculated shape of `Reshape` or `Expand` by a constant such as `[0, 196, 768]`, and a `Reshape` that only adds or removes axes of size 1 by `Unsqueeze` or `Squeeze`. Runs early, because the passes below do not change the layout of a value while a `Shape` node reads it. |
| `store_empty_results` ¹ | Writes the result of `Add`, `Sub`, `Mul` and `Div` as a constant if it has no elements |
| `remove_redundant_casts` | Removes a `Cast` to the same dtype, and a pair of casts that returns to the first dtype without loss |
| `remove_redundant_transpose_reduce` | Removes inverse `Transpose` nodes around `ReduceMean` |
| `remove_redundant_transpose_add_forests` | Removes inverse `Transpose` nodes around a group of additions |
| `remove_redundant_transpose_pairs` | Removes inverse `Transpose` nodes around elementwise operators |
| `remove_redundant_reshape_pairs` | Does the same for `Reshape`, if at most one size is unknown |
| `merge_layout_changes` ¹ | Lets one `Reshape` do the work of several `Reshape`, `Squeeze` and `Unsqueeze` nodes in a row |
| `read_single_positions` ¹ | Reads one position of an axis, as in `x[:, 0]`, with a `Gather` instead of a `Slice` and a `Squeeze` |
| `remove_identity_reshapes` | Removes `Reshape`, `Squeeze` and `Unsqueeze` nodes that lead back to an earlier shape |
| `dequantize_in_loop_bodies` | Moves dequantization into loops; see [quantized models](#quantized-models) |
| `move_dequantize_below_layout_ops` | Moves `DequantizeLinear` behind operators such as `Transpose` |
| `dequantize_unfusable_operands_apart` | Protects products that ONNX Runtime would compute incorrectly |
| `carry_sub_byte_loop_state_as_bytes` | Passes 2-bit and 4-bit integers through loops as 8-bit integers |
| `common_subexpression_elimination` ¹ | Computes equal expressions only once |
| `lift_constants_to_initializers` ¹ | Turns `Constant` nodes into initializers |
| `fold_conv_transpose_constant_bias` | Turns the addition after a `ConvTranspose` into its bias input |
| `rewrite_mul_sigmoid_as_swish` | Replaces `x * Sigmoid(x)` with `Swish` in opset 24. ONNX Runtime cannot load `Swish` in newer opsets. |
| `rewrite_mul_rsqrt_as_div` | Replaces `x * (1 / y)` with `x / y` if `y` is a square root. Off by default, because the results of some models changed. `JAX2ONNX_ENABLE_REWRITE_MUL_RSQRT=1` turns it on. |
| `inline_dropout_training_mode_constants` | Omits the `training_mode` of a `Dropout` if it is always false |
| `complete_value_metadata` | Adds missing dtypes and shapes |
| `broadcast_in_operators` | Removes an `Expand` if the operator behind it broadcasts to the same shape |
| `remove_redundant_casts_again` | Runs `remove_redundant_casts` again |
| `remove_dead_nodes` ¹ | Removes nodes whose results are not used. Off if [stack traces](../../user_guide/stacktrace_metadata.md) are stored. |
| `remove_orphan_transposes` | Removes unused `Transpose` nodes |
| `prune_unused_graph_inputs` ² | Removes unused inputs of the model, except the arguments of the function |
| `separate_nested_value_names` | Renames values in a body if a value outside has the [same name](../../about/dependencies.md#names-shared-between-a-body-and-its-enclosing-graph) |

¹ Runs once for the whole model.
² Runs only on the main graph, because the inputs of functions and bodies must not
change.

An error in a pass stops the export, and the message names the pass. The passes change
the model in place, so after an error it could compute something else.

## Quantized models

ONNX Runtime computes with integers only if `DequantizeLinear` is directly in front
of the operator. These passes establish this order. They are exact.
`converter/dequantize_placement.py` explains all conditions.

**Loops.** A loop would receive the dequantized `float32` array. The pass
`dequantize_in_loop_bodies` moves the dequantization into the body:

- For a weight, the loop receives the integers instead.
- An activation is quantized and dequantized a second time in the body. The second
  quantization returns the same integers, so the values do not change.

This requires a value that the body only reads, constant scales and zero points,
and integers with 8 or 16 bits. An activation needs one `float32` scale for the
whole array.

**Layout operators.** `move_dequantize_below_layout_ops` changes
`DequantizeLinear → Transpose → MatMul` to
`Transpose → DequantizeLinear → MatMul`. The same applies to `Reshape`, `Squeeze`,
`Unsqueeze`, `Slice` and `Gather`.

- For an activation, `QuantizeLinear` and `DequantizeLinear` move together.
- With one scale per channel, only `Transpose` is possible.
- If the pair has several readers or quantizes the result of a convolution, it
  stays where it is. The layout operator then gets a second pair behind it. ONNX
  Runtime can compute a convolution with integers only if `QuantizeLinear` is the
  only reader of its result.

**Incorrect fusions.** With some arrangements of scales, ONNX Runtime computes a
quantized matrix product incorrectly. `dequantize_unfusable_operands_apart` writes
the dequantization of such an operand as a subtraction and a multiplication, which
ONNX Runtime does not fuse. The
[list of kernel gaps](../../about/dependencies.md#gaps-that-the-export-avoids) names
the affected versions.

<a id="graph-rewrite-reference"></a>

## Write a pass

This pass uses |−*x*| = |*x*| and removes a negation in front of `Abs`:

```python
import jax.numpy as jnp
import onnx_ir as ir
from onnx_ir.passes.common import RemoveUnusedNodesPass

from jax2onnx import to_onnx
from jax2onnx.converter.optimizer_graph_utils import producer_in_graph


def remove_negation_before_abs(graph: ir.Graph) -> None:
    for node in list(graph):
        if node.op_type != "Abs" or node.domain != "":
            continue
        negation = producer_in_graph(graph, node.inputs[0])
        if negation is None or negation.op_type != "Neg" or negation.domain != "":
            continue
        node.replace_input_with(0, negation.inputs[0])


model = to_onnx(lambda x: jnp.abs(-x), [("B", 4)], return_mode="ir")
remove_negation_before_abs(model.graph)
RemoveUnusedNodesPass()(model)
assert [node.op_type for node in model.graph] == ["Abs"]
```

The pass does not delete the `Neg` node itself, because another node may read its
result. If there is no other reader, `remove_dead_nodes` removes it.

- **Check the whole pattern:** operator and domain, attributes, dtypes and shapes.
  If something is unknown, do not change anything.
- **Find neighbors** with `producer_in_graph` and `consumers_in_graph`. They return
  only nodes of the given graph. `value.consumers()` also returns readers in the
  bodies of loops and branches.
- **Iterate over a copy**, `list(graph)`, while you add or remove nodes.
- **Include loops and branches.** With `_graph_pass(..., nested_graphs=True)`, the
  optimizer also runs the pass on every body. Leave the option out if the pass visits
  the bodies itself.
- **Keep the outputs.** If you replace a node, its new output needs the name, dtype,
  shape and metadata of the old one. Redirect the readers with
  `ir.convenience.replace_all_uses_with(old, new, replace_graph_outputs=True)`.
  `rewrite_mul_sigmoid_as_swish_ir` is an example.
- **Keep the scope.** Give every node that you add the `name` of the node that it
  replaces. Several nodes may have the same name, because the export
  [numbers them](../architecture.md#5-export) at the end.
- **Do not change a value that is read elsewhere.** Before you change its shape, axis
  order or dtype, check `is_read_outside(graph, value)`. It is true if the value is an
  output of the graph, or if the body of a loop or branch reads it. Also check that it
  has no other reader in the graph.

Then add the pass to `_OPTIMIZER_PASSES`, a row to the table above, and tests to
`tests/extra_tests/framework/test_ir_optimizations.py`. The tests should also
contain cases that the pass must not change.

## Debugging

Set these variables before you start Python:

| Variable | Effect |
| --- | --- |
| `JAX2ONNX_IROPT_DEBUG=1` | Prints each pass and some of its decisions |
| `JAX2ONNX_TRN_DEBUG=1`, `JAX2ONNX_RSH_DEBUG=1` | Prints more about `Transpose` and `Reshape` pairs |
| `JAX2ONNX_TM_DEBUG=1` | Prints more about `Dropout` |
| `JAX2ONNX_DCE_DEBUG=1` | Together with `JAX2ONNX_IROPT_DEBUG=1`: prints removed `Transpose` nodes |
