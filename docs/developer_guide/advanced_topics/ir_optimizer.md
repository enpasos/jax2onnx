# IR Optimizer Passes

The converter runs a lightweight, IR-only optimization sweep after lowering and before serialization. Passes must be structure-only (no op-specific math) and safe across `onnx_ir` variants. This guide documents the current canon and the invariants each pass must respect.

## Pipeline Placement

The optimizer runs as **Step 2** in the conversion pipeline (see [architecture.md](../architecture.md#conversion-pipeline-detailed)):

1. Build raw IR (`to_onnx`)
2. **`optimize_graph`** ← runs here
3. Types and patterns that the target opset or ONNX Runtime does not support
4. Finalize shapes
5. Return from `conversion_api`
6. Post-process (shape loosening, export prep)

This placement ensures:
- Optimization sees the raw, unpatched graph for maximum benefit.
- Legalization sees the final nodes, and no pass removes its casts. A
  float32 → bfloat16 → float32 pair between two legalized operators is a
  rounding step, not a redundant cast.
- Shape finalization operates on an already-optimized graph.

Step 3 is no optimization and not part of the pass registry. Four modules share the
work:

- `converter/bfloat16_legalization.py` keeps bfloat16 inside the ONNX schemas.
- `converter/runtime_types.py` runs an operator in another type where ONNX
  Runtime has no kernel for integers, booleans or float16.
- `converter/unsupported_fusions.py` rewrites patterns that ONNX Runtime would fuse
  into an operator that rejects them or returns other values.
- `converter/int64_extrema.py` replaces INT64 extrema that ONNX Runtime before 1.32
  computes wrongly.

See [Model Finalization](../architecture.md#4-model-finalization).

A failing pass stops the export, and the error names the pass. The passes change
the model in place, so it can compute something else after a failure.

---

## Pass Registry

`optimize_graph` executes the `_OPTIMIZER_PASSES` registry in order. A pass
finishes on the main graph and on all function bodies before the next one
starts, so the removal of unused nodes also sees what the passes before it left
behind in functions. Each entry declares its name and whether it runs on the
model, on the main graph, on function bodies or on nested graphs.

A nested graph is the body of a `Loop`, `Scan` or `If`. Most passes know nothing about
them: `optimize_graph` runs such a pass on every body in turn (`nested_graphs=True`).
A body must return results of its own nodes. For the time of the pass, its outputs are
therefore `Identity` copies, so that a rewrite can also lead back to an input of the body
or to a value around it.

Current order:

1. `name_fix`
2. `remove_identities`
3. `store_known_shapes`
4. `remove_redundant_casts`
5. `remove_redundant_transpose_reduce`
6. `remove_redundant_transpose_add_forests`
7. `remove_redundant_transpose_pairs`
8. `remove_redundant_reshape_pairs`
9. `merge_layout_changes`
10. `read_single_positions`
11. `remove_identity_reshapes`
12. `dequantize_in_loop_bodies`
13. `move_dequantize_below_layout_ops`
14. `dequantize_unfusable_operands_apart`
15. `carry_sub_byte_loop_state_as_bytes`
16. `common_subexpression_elimination`
17. `lift_constants_to_initializers`
18. `fold_conv_transpose_constant_bias`
19. `rewrite_mul_sigmoid_as_swish`
20. `rewrite_mul_rsqrt_as_div`
21. `inline_dropout_training_mode_constants`
22. `complete_value_metadata`
23. `broadcast_in_operators`
24. `remove_redundant_casts_again`
25. `remove_dead_nodes`
26. `remove_orphan_transposes`
27. `prune_unused_graph_inputs`
28. `separate_nested_value_names`

`prune_unused_graph_inputs` runs on the main graph only: the inputs of an ONNX
Function are its signature. The model passes (`name_fix`, CSE, constant lifting
and dead-node removal) come from `onnx_ir`, which handles functions itself; the
constants of a function stay `Constant` nodes, because a function has no
initializers.

## Graph Scope and Value Ownership

Passes receive an `ir.Graph` and traverse real `ir.Value` objects. Use the
shared functions in `converter/optimizer_graph_utils.py` for discovery:

```python
producer = producer_in_graph(graph, value)
consumers = consumers_in_graph(graph, value)
belongs_here = node_in_graph(graph, node)
observed = is_read_outside(graph, value)
```

These functions use `Value.producer()`, `Value.consumers()`, and `Node.graph`.
They match object identity within the supplied graph. A captured outer value
can have consumers in a child graph while its producer belongs to the parent.
Consumer discovery therefore checks each consumer's ownership rather than
assuming that `value.graph` equals the consumer graph.

`consumers_in_graph` does not list all readers of a value. The caller reads the
outputs of the graph, and the body of an `If`, `Loop` or `Scan` can read any value
around it. A pass that changes the shape, the axis order or the type of a value must
ask `is_read_outside(graph, value)` first and leave the value alone if it returns true.

Keep `list(graph)` snapshots when a pass removes or inserts nodes during
iteration. Pass the live graph to discovery functions: a snapshot records an
iteration order, not current membership. Removed nodes may remain referenced
by their output values, so a producer reference alone does not prove that the
node is still in the graph.

The explicit `legacy_producer_node`, `legacy_consumer_nodes`, and
`legacy_node_in_sequence` adapters accept detached node sequences. The first
two retain historical name matching for raw names and disconnected value
wrappers; sequence membership always tests exact identity. Existing private
imports remain aliases for these adapters. New passes use the graph-scoped
functions so equal names in different scopes cannot create false edges.
An `ir.Graph` also implements the node-sequence interface, so legacy helpers can
receive the live graph as well as a detached list. Their historical name fallback
applies in both cases; a sequence snapshot cannot supply current graph ownership.
This compatibility rule does not change the stricter native graph helpers.

Read shape and dtype metadata directly from `ir.Value.shape` and
`ir.Value.dtype`. Missing metadata and symbolic dimensions still require
semantic checks; alternate object layouts do not. Register new initializers
with `graph.register_initializer(value)`.

## Graph Rewrite Reference

`rewrite_mul_sigmoid_as_swish_ir` in `converter/ir_optimizations.py` is a
complete executable reference. It matches `x * Sigmoid(x)` within the live
graph, requires opset 24, and replaces the pair with `Swish`. This example
builds typed values, runs that production pass, and checks the output contract:

```python
import onnx_ir as ir
from onnx_ir.tape import Tape

from jax2onnx.converter.ir_optimizations import rewrite_mul_sigmoid_as_swish_ir
from jax2onnx.converter.optimizer_graph_utils import producer_in_graph


def graph_rewrite_reference() -> ir.Graph:
    x = ir.val("x", dtype=ir.DataType.FLOAT, shape=[3])
    output = ir.val("y", dtype=ir.DataType.FLOAT, shape=[3])
    output.metadata_props["example"] = "output metadata"
    graph = ir.Graph([x], [output], nodes=[], opset_imports={"": 24})
    tape = Tape(graph)
    sigmoid = tape.op(
        "Sigmoid",
        [x],
        output=ir.val("sigmoid", dtype=ir.DataType.FLOAT, shape=[3]),
    )
    tape.op(
        "Mul",
        [x, sigmoid],
        output=output,
        metadata_props={"example": "node metadata"},
    )

    rewrite_mul_sigmoid_as_swish_ir(graph)

    rewritten = graph.outputs[0]
    producer = producer_in_graph(graph, rewritten)
    assert producer is not None and producer.op_type == "Swish"
    assert producer.graph is graph and producer.inputs[0] is x
    assert rewritten.name == "y"
    assert rewritten.dtype == ir.DataType.FLOAT
    assert rewritten.shape == ir.Shape([3])
    assert rewritten.metadata_props["example"] == "output metadata"
    assert producer.metadata_props["example"] == "node metadata"
    assert producer_in_graph(graph, output) is None
    assert [node.op_type for node in graph] == ["Swish"]
    return graph


graph = graph_rewrite_reference()
```

The pass creates a replacement output with the original name, type, shape,
and value metadata, and copies node metadata to the replacement node. It uses
`graph.insert_before`, `ir.convenience.replace_all_uses_with` with
`replace_graph_outputs=True`, and `graph.remove` to keep use-def links and
outputs connected. A shared or observable Sigmoid output retains its node.
Discovery receives the live graph even while mutation iterates over a snapshot.
An IR rewrite operates on graph values directly; the JAX-var binding pattern
belongs to the [canonical plugin example](../plugin_system.md#primitive-plugins).

## Pass Summary

| Pass | Scope | Purpose |
| --- | --- | --- |
| `name_fix` | model | Normalize generated names with `onnx_ir.passes.common.NameFixPass`. |
| `remove_identities` | model | Remove `Identity` nodes with `onnx_ir.passes.common.IdentityEliminationPass`. One stays if a graph, a branch or a loop body returns an input, a constant or a value of the graph around it. |
| `store_known_shapes` | model + nested graphs | Replace the calculated target of a `Reshape` or `Expand` by a constant, such as `[0, 196, 768]`. `Reshape` copies a size for 0 and calculates one for -1; `Expand` keeps a size for 1. `Unsqueeze` and `Squeeze` replace a `Reshape` that only adds or removes axes of size 1. Runs early, because a value that is read to know its size keeps its layout. |
| `remove_redundant_casts` | graph + functions + nested graphs | Drop casts whose input already has the target dtype, and fold immediate cast pairs with no net dtype change. |
| `remove_redundant_transpose_reduce` | graph + functions + nested graphs | Remove transpose/reduce patterns where axes and shapes prove the transpose has no semantic effect. |
| `remove_redundant_transpose_add_forests` | graph + functions + nested graphs | Collapse broadcast-add forests introduced by layout conversions when every branch can be safely rewired. |
| `remove_redundant_transpose_pairs` | graph + functions + nested graphs | Fold inverse transpose pairs across shape-preserving elementwise chains. |
| `remove_redundant_reshape_pairs` | graph + functions + nested graphs | Fold flatten/unflatten pairs across shape-preserving elementwise chains. At most one size may be unknown: `(B, 4)` and `(4, B)` have as many elements but differ. |
| `merge_layout_changes` | model + nested graphs | Let one `Reshape` do what several `Reshape`, `Squeeze` and `Unsqueeze` nodes in a row do. An axis of size 1 that the positions of a `Gather` or `GatherND` add only for a `Squeeze` to remove is not added. |
| `read_single_positions` | model + nested graphs | Read one position of an axis, as in `x[:, 0]`, with a `Gather` in place of a `Slice` and a `Squeeze`. |
| `remove_identity_reshapes` | graph + functions + nested graphs | Drop `Reshape`, `Squeeze` and `Unsqueeze` nodes that lead back to a shape the elements had before. |
| `dequantize_in_loop_bodies` | graph + functions + nested graphs | Dequantize inside a `Loop` body what was dequantized before the loop and what the body hands on unchanged: the body receives the codes of a weight, and it repeats `QuantizeLinear` → `DequantizeLinear` for an activation. Constant scales and zero points that a body receives as loop inputs become constants of the body, so loops nested in it are covered. |
| `move_dequantize_below_layout_ops` | graph + functions + nested graphs | Apply layout operators before a `QuantizeLinear` → `DequantizeLinear` pair, or on the codes of a weight, so that `DequantizeLinear` feeds its consumer directly. |
| `common_subexpression_elimination` | model | Merge equivalent computations with `onnx_ir.passes.common.CommonSubexpressionEliminationPass`, preserving [signed zero attributes and independent Dropout calls](../../about/dependencies.md#why-jax2onnx-requires-onnx-ir-120). |
| `lift_constants_to_initializers` | model | Lift eligible `Constant` nodes to graph initializers. |
| `fold_conv_transpose_constant_bias` | graph + functions + nested graphs | Attach a direct immutable channel bias as an absent ConvTranspose bias input. |
| `rewrite_mul_sigmoid_as_swish` | graph + functions + nested graphs | Replace an exact input-times-sigmoid pattern with Swish in opset 24. ONNX Runtime cannot load the operator in later opsets. |
| `rewrite_mul_rsqrt_as_div` | graph + functions + nested graphs | Rewrite multiplication by reciprocal square root into direct division where the producer chain is exact. |
| `inline_dropout_training_mode_constants` | graph + functions + nested graphs | Omit a Dropout `training_mode` computed as `Not(True)`; ONNX treats the missing input as False. Dynamic flags and direct constants stay unchanged. |
| `complete_value_metadata` | graph + functions + nested graphs | Give the results of common operators the type and the shape that a lowering left out. Known types and shapes come from JAX and are never replaced. |
| `broadcast_in_operators` | graph + functions + nested graphs | Pass an array to an elementwise operator as it is before an `Expand`, if the operator broadcasts it to the same shape. |
| `remove_redundant_casts_again` | graph + functions + nested graphs | Repeat the cast cleanup, because the types that `complete_value_metadata` adds can show that more casts do nothing. |
| `remove_dead_nodes` | model | Remove nodes that are unreachable from graph outputs, and initializers that nothing reads, in `Loop`, `Scan` and `If` bodies too. |
| `remove_orphan_transposes` | graph + functions + nested graphs | Remove layout transposes whose outputs no longer feed live consumers. |
| `prune_unused_graph_inputs` | graph only | Remove unused top-level graph inputs while preserving ONNX Function signatures. |
| `separate_nested_value_names` | graph + functions + nested graphs | Rename a value of a `Loop`, `Scan` or `If` body whose name an enclosing graph also defines, wherever that definition is; see [names shared with a body](../../about/dependencies.md#names-shared-between-a-body-and-its-enclosing-graph). Runs last so that it covers values the other passes create. |

---

## ConvTranspose Constant Bias Folding

**Pattern:** `ConvTranspose(x, weights) → Add(channel_bias)`.

The pass attaches an immutable float32 or float64 channel bias as the third
ConvTranspose input. The convolution must have no existing bias, and its raw
output must have exactly one use and must not be a graph output. The Add must
broadcast only across the NCHW channel dimension without changing the output
shape. Constant reshape, squeeze, unsqueeze, identity, and transpose views of
the bias can be unwrapped when their shapes prove that vector order is unchanged.

The equivalent layout pattern
`ConvTranspose → Transpose → Add(channel_bias) → inverse Transpose` is also
folded when the permutations are explicitly inverse, all intermediate shapes
and dtypes agree, and none of the intermediate outputs is shared or observable.
This exposes the native NCHW pair emitted by channels-last NNX models without
moving across an activation or padding operation.

The pass preserves the Add's output value, public name, dtype, and shape. Shared
initializers remain unchanged, and function/subgraph constants remain in their
own scope. It performs no parameter arithmetic, combines no existing bias, and
does not cross a Pad or another intervening operator. FP16/BF16 are excluded
because integrating the bias can change intermediate rounding.

This structure exposes eligible `ConvTranspose → BatchNormalization` pairs to
[ONNX Runtime 1.31's BatchNorm fusion](https://github.com/microsoft/onnxruntime/pull/29542).
The rewrite itself uses standard ONNX inputs and does not depend on the installed
runtime. Runtime results can still differ slightly through floating-point
evaluation order; regression tests check dtype-appropriate numerical parity.

---

## Transpose Pair Folding

**Pattern**
`Transpose → [pure elementwise]* → Transpose`

**Condition**
The composed permutation of the Transpose nodes equals identity.

**Allowed middle ops**
Elementwise operators that do not reorder elements, including:
`Relu`, `Gelu`, `Elu`, `Sigmoid`, `Tanh`, `LeakyRelu`, `Cast`, `CastLike`, `Identity`, `Not`, etc.

`Max` and `Min` require the traversal that proves every operand's layout; the
fallback that follows only the first input does not cross them.

**Not folded**
Anything that crosses non-elementwise operators such as `AveragePool`, `Conv`, or similar layout-sensitive ops.

### Matching heuristics

- Follow the consumer chain by value identity within the current `ir.Graph`.
- Skip helper nodes on side branches (`Const`, `Shape`, etc.) that do not consume the current tensor.
- Require **single consumer** at each hop (no branching rewires), and no value that
  is a graph output or that a nested graph reads: folding changes its axis order.
- Read permutations from the `perm` attribute when available.
- When `perm` is missing, treat the pair as cancellable only if the input and output shapes match and the middle segment is strictly elementwise.

### Rewiring and deletion

- Use `Node.replace_input_with(index, value)` to update individual inputs.
- Rewire all uses of the second transpose's output with
  `ir.convenience.replace_all_uses_with(..., replace_graph_outputs=True)`.
- Update graph/model outputs and the var→value map so no reference points at removed nodes.
- Remove replaced nodes through `graph.remove(...)`; IR maintains ownership
  and its internal node containers.

This pass is intentionally conservative, portable across `onnx_ir` variants, and oblivious to specific operator semantics.

---

## DequantizeLinear next to Its Consumer

An engine runs a quantized operator on integers only when `DequantizeLinear`
feeds it directly. A traced JAX program separates the two in two ways, and
`converter/dequantize_placement.py` holds one pass for each. Both are exact.
Unlike the other graph passes, they also rewrite `Loop`, `Scan` and `If`
bodies. Values they create there get explicit names: serialization names
unnamed values per graph, which would collide with the parent graph.

### Across a Loop boundary: `dequantize_in_loop_bodies`

**Pattern:** `DequantizeLinear → Loop`, where the body hands the input on
unchanged, as it does for a scanned sequence and for an array it closes over.

The body receives a float, and no engine fuses across the boundary. The pass
dequantizes that body input in the body, with its own `Constant` scale and zero
point, which must be constants above the loop. The codes must be INT8, UINT8,
INT16 or UINT16.

**An activation** (`x → QuantizeLinear → DequantizeLinear → Loop`) is quantized
again: the pass inserts `QuantizeLinear → DequantizeLinear` on the body input.
The second quantization returns the codes of the first, so the values do not
change.

- The input may reach the loop through layout operators and a `Pad` with zeros;
  `dequantized_source(...)` follows them.
- The scale must be one float32 value for the whole tensor. The rounding error
  of the first dequantization then stays far below half a code.

**A weight** (`codes → DequantizeLinear → Loop`) enters the body as its codes:
the loop input, the body input and the matching outputs become integers, and
the `DequantizeLinear` moves into the body with its attributes. Nothing is
computed twice, and a scale per channel is supported.

- `DequantizeLinear` must feed the loop directly, and the final state must not
  be a graph output. Nodes after the loop that read the final state read the
  value above the loop instead.
- The body input takes the static shape of the codes. The converter relaxes
  loop state to its rank, and ONNX Runtime runs a `Gemm` on integers only when
  it knows the shape of the kernel.
- A `Gemm` in the body that reads the kernel adds its bias in a separate `Add`
  when its activation is dequantized too. A plugin lowers the body before the
  kernel is dequantized there, so it cannot choose
  `dense_on_dequantized_kernel(...)`; see "ONNX Runtime kernel gaps" in the
  dependency guide for the reason.

**Quantizer parameters of a body.** A quantizer that runs inside a traced body
closes over its scale and zero point, so they reach the body as loop inputs and
are not constants there. The rewrites above could then not apply to a loop
inside that body, such as chunked attention under `lax.map` over the batch. The
pass first gives each body the constant parameters it receives as `Constant`
nodes, read by its `QuantizeLinear` and `DequantizeLinear` nodes and handed to
the loops it contains. A loop is visited before the loops in its body, so this
reaches any depth. Graph inputs, which a caller can override, stay loop inputs.

The pass runs before the next one, which moves the `Gather` that selects the
current element of a scanned sequence above the new pair.

### Below layout operators: `move_dequantize_below_layout_ops`

**Pattern:** `DequantizeLinear → Transpose | Reshape | Squeeze | Unsqueeze | Slice | Gather`.

ONNX Runtime reorders such nodes itself for all but `Gather`, and that
reordering rejects INT8 models at opset 21 and later on ONNX Runtime 1.27 to
1.32; see the [kernel gaps](../../about/dependencies.md#onnx-runtime-kernel-gaps).
The pass therefore does the reordering during export:

- For an activation, `x → Q → DQ → layout` becomes `x → layout → Q → DQ`. The
  two nodes stay adjacent because ONNX Runtime converts only adjacent INT8
  pairs to the UINT8 form that its default integer kernels require.
- For a weight, whose codes have no `QuantizeLinear` in the same graph,
  `codes → DQ → layout` becomes `codes → layout → DQ`.

Both forms are exact with one scale per tensor. A scale per channel follows its
axis through a `Transpose` and blocks every other operator. Only INT8, UINT8,
INT16 and UINT16 codes move, because every version of the layout operators
accepts them. Chains of layout operators move one after the other.

An activation pair that several operators read stays where it is:
`x → Q → DQ → {layout, other}` becomes `x → Q → DQ → {layout → Q → DQ, other}`.
Above the pair, the layout operator would read `x` next to `QuantizeLinear`.
ONNX Runtime selects `QLinearConv` for the convolution that produced `x` only
while `QuantizeLinear` is the single reader of `x`, so a normalization layer
that reshapes the quantized result and also reads its shape or its mean would
turn the convolution back into a float one. Quantizing the dequantized values
again returns the same codes under the conditions of the loop rewrite above
(one float32 scale for the whole tensor); other pairs with several readers move
as before, and a weight's `DequantizeLinear` stays for its other consumers.

The pair that quantizes a convolution result stays too, even with one reader,
and a result that reaches its `QuantizeLinear` through layout operators gets
such a pair first: `Conv → Transpose → Reshape → Q → DQ` becomes
`Conv → Q → DQ → Transpose → Reshape → Q → DQ`. JAX emits the first form when it
maps a convolution over a batch axis and restores the axis order before the
result is quantized. The rewrite needs the same one-scale-per-tensor condition,
and every operator between the convolution and `QuantizeLinear` must be a layout
operator with no other reader.

Layer plugins rely on this pass. `is_dequantized(...)` in
`plugins/_qdq_utils.py` looks through the same operators when it decides
whether a kernel is quantized.

## Identity Reshape Removal

**Pattern**
`[Reshape | Squeeze | Unsqueeze]+` where the last result has the shape of an earlier
value of the chain.

**Condition**
- Every dimension of both shapes has a size or a name, and they agree.
- For a `Reshape` without shape metadata, its constant `shape` input takes the place
  of the metadata.

**Effect**
Consumers of the last result read the earlier value, and the last node is dropped.
Dead-node removal takes the nodes in between if nothing else reads them. An index
array that JAX extends by an axis, for example, reaches `Gather` as it was.

---

## Known Shapes

**Pattern**
`Shape → Gather → Concat → Reshape`, or the same before `Expand`: a target that the
model calculates from the sizes of its inputs.

**Condition**
- `Reshape`: every symbolic size of the result is the size of the same input axis, or
  the result has exactly one symbolic size.
- `Expand`: every symbolic size of the result is already a size of the input.

**Effect**
A constant replaces the target. It uses 0 or -1 for the symbolic sizes of a `Reshape`,
and 1 for those of an `Expand`. A target never combines 0 and -1, because ONNX Runtime
could then not reshape an empty batch.

---

## Broadcasting in Operators

**Pattern**
`Expand → elementwise operator`, for example `Expand → Where`.

**Condition**
The shapes are known, and the operator returns the same shape if it gets the array
from before the `Expand`.

**Effect**
The operator reads that array. The `Expand` is unused and copies nothing.

---

## Redundant Cast Removal

**Patterns**
1. `Cast(x, to=T)` where `x` already has dtype `T`.
2. `Cast(x, to=T) → Cast(y, to=S)` where `S` equals the original dtype of `x`.

**Effect**
The Cast node(s) are removed and consumers are rewired to the original input `x`, assuming the net effect on dtype is identity.

---

## Reshape Pair Folding

**Pattern**
`Reshape(A) → [elementwise]* → Reshape(B)`

**Condition**
- The allowed elementwise ops are the same as in Transpose folding (shape-preserving).
- The input shape of the first Reshape matches the output shape of the second Reshape.
- The first Reshape output and every middle elementwise output are neither
  graph outputs nor inputs to consumers outside the chain. The final Reshape
  may be a graph output.
- `Max` and `Min` are excluded: reshaping only one operand can change the
  broadcast mapping of the others even when the resulting shapes are valid.

**Effect**
Both Reshape nodes are removed. The elementwise ops are rewired to consume `A` directly, and the consumers of `B` are rewired to the output of the last elementwise op. This eliminates redundant flatten/unflatten pairs often emitted by high-level frameworks.

---

## Authoring new passes

- Keep logic IR-only—never import ONNX protobuf utilities.
- Prefer `ir.Value` ownership helpers (`producer()`, `consumers()`,
  `ir.convenience.replace_all_uses_with`, `graph.remove(...)`) over private
  mirror mutation.
- Preserve graph outputs and function signatures explicitly when rewiring.
- Use shared optimizer utilities before adding new local graph-walking helpers.
- Add focused regression tests under `tests/extra_tests/framework/`.
- Document the new rule here and reference the guide from `architecture.md`.
