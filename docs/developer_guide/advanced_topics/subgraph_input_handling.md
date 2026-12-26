# Subgraph Inputs

Besides its main graph, an ONNX model can contain the branches of `If`, the bodies
of `Loop`, and ONNX Functions. This page describes how these graphs get values
from outside.

| Graph | JAX source | Values from outside |
| --- | --- | --- |
| Branch of `If` | `lax.cond` | Read directly. A branch has no inputs. |
| Body of `Loop` | `lax.scan`, `lax.while_loop`, `lax.fori_loop` | Only through inputs |
| ONNX Function | [`@onnx_function`](../../user_guide/onnx_functions.md) | Only through inputs |

ONNX also allows a `Loop` body to read values from outside directly. jax2onnx does
not use this. The inputs of the node therefore show everything the loop depends on.

## Inputs of a loop body

The inputs and outputs of a body have a fixed order:

| Inputs of the body | Outputs of the body |
| --- | --- |
| Number of the step | – |
| Condition | Condition for the next step |
| Values from outside that the body only reads | The same values |
| Carried values | New carried values |
| Arrays that `lax.scan` goes through | The same arrays |
| – | Result of the step. `Loop` stacks the results of all steps. |

- `lax.scan` becomes a `Loop`, not an ONNX `Scan`. Each step reads its slice of the
  arrays with `Gather`.
- `lax.while_loop` evaluates its condition before the loop for the first step, and
  at the end of the body for the next one. The nodes of the condition therefore
  occur twice.
- After the conversion, a value in a loop body has a number of dimensions, but no
  sizes. Tests cannot check the sizes there. Only the result of a step keeps them.
  ONNX Runtime needs them for the shape of the stacked result if the loop runs no step.

## Build a body

The helpers are in `plugins/jax/lax/_control_flow_utils.py`. The shortest examples
are `cond.py` and `fori_loop.py` in the same folder.

1. Create a context: `body = make_subgraph_context(ctx, prefix="my_loop")`. For a
   branch of `If`, add `implicit_captures=True`.
2. Connect the inputs of the JAXPR with values:
    - Loop: create the inputs with `create_loop_header_inputs` and
      `clone_input_for_subgraph`, then call `body.bind_value_for_var`.
    - Branch: pass each value from outside through an `Identity` node, then call
      `body.bind_value_for_var`.
3. Bind the constants: `body.bind_captured_arrays(jaxpr.constvars, consts)`.
4. Add the nodes: `lower_jaxpr_eqns(body, jaxpr)`.
5. Set `body.builder.outputs` and copy the graph with
   `body.builder.graph.clone(allow_outer_scope_values=True)`. Pass the copy to the
   node as `ir.AttrGraph`.

## Constants in bodies

- Create constants with the [builder](onnx_ir_builder.md#add-a-constant). In a
  body, it adds `Constant` nodes, because an ONNX Function cannot have
  initializers. For `If` and `Loop`, the optimizer turns them into initializers of
  the body.
- Bind the constants of a JAXPR with `bind_captured_arrays`, not one by one. This
  method raises an error if an array was declared with `to_onnx(state=...)`: such
  an array must be an input and not a constant. A test checks that all plugins use
  this method.

## Functions

`FunctionPlugin` in `plugins/plugin_system.py` handles each call of a decorated
function:

1. It looks for an existing definition. The [user guide](../../user_guide/onnx_functions.md#when-calls-share-a-definition)
   lists what must be equal.
2. If there is none, it traces the function again and converts the result in a new
   context (`FunctionScope`). The patches of all plugins are active during this
   step, too.
3. It adds a node that calls the definition.

All arrays of a call are inputs of the function, even if the body does not use
them. Random keys are passed as `uint32` data, because ONNX has no dtype for them.

## Flags from `input_params`

`to_onnx(..., input_params={"deterministic": False})` turns a Python argument into
an input of the model. During tracing, this argument is a Python value, so the
JAXPR of a body does not contain it. It is added where a nested function needs it:

- A branch of `If` reads it from the enclosing graph.
- A `Loop` body gets it as an additional input after all others and returns it
  unchanged (`LoopCallParameters`).
- A function gets it as an additional input.

This applies to functions that the model calls directly or in a loop or branch.
If a decorated function calls another one, a Python value such as `True` stays a
constant, and an omitted argument has its default value.

## Tests

[`expect_graph`](expect_graph_reference.md) checks the main graph and functions, but
not the bodies of `If` and `Loop`. To check these, read the graph from the attribute
of the node, as in `tests/extra_tests/scan/` and `tests/extra_tests/loop/`.

Tests for functions are in `tests/extra_tests/converter/test_onnx_function_*.py`.
