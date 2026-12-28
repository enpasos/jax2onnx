# Architecture

jax2onnx converts a JAX function to ONNX in three steps:

1. **Trace.** JAX runs the function with placeholders instead of numbers and
   records a JAXPR: a list of equations such as `c = add a b`.
2. **Lower.** For each equation, a plugin adds ONNX nodes to a graph.
3. **Finish.** The converter optimizes the graph and returns it as an ONNX model.

The graph is built with [ONNX IR](https://onnx.ai/ir-py/), the Python package
`onnx_ir`. ONNX protobuf objects are created only at the very end.

## Converter and plugins

| | Converter | Plugins |
| --- | --- | --- |
| Folder | `jax2onnx/converter/` | `jax2onnx/plugins/` |
| Task | Builds graphs: tracing, names, values, bodies of functions and loops, optimization | Each translates one JAX primitive or layer |
| Knows | JAXPR and ONNX graphs | What the primitive means, and which ONNX operators compute it |

These rules keep both parts separate and the exports correct:

- **Knowledge about a JAX primitive belongs in its plugin.** The optimizer may
  look for ONNX operators, but not for the JAX primitives behind them.
- **The JAX program determines the dtypes.** If an ONNX operator needs another
  dtype, its plugin casts the inputs of this operator and casts the result back.
  Shared values do not change.
- **Every JAX variable is bound to a value of the current graph.** The converter
  checks this before and after each equation.
- **Neither part imports `onnx`.** Both use `onnx_ir`. A test checks this.

## Reasons for the main decisions

- **Whole functions and layers become one equation.** During tracing, functions such as
  `jax.nn.gelu` and layers such as `nnx.LayerNorm` are replaced by one primitive each.
  The model then contains `Gelu` instead of many small nodes. People can read it, and
  runtimes have fast kernels for it. A replacement must accept every argument of the
  original and compute the same. If it cannot, it calls the original, and JAX
  decomposes it.
- **Missing operators are written in JAX.** If ONNX or ONNX Runtime has no accurate
  operator for a dtype, the plugin states the formula as a JAX function
  (`plugins/jax/lax/_formulas.py`). The formula can be tested without an export.
- **The target opset decides, not the installed runtime.** A model is often exported on
  one machine and run on another.
- **State that a module changes becomes an input and an output.** An ONNX model has no
  memory. If an update cannot be passed on, the export stops: an error is better than a
  model that computes something else.
- **A call of an `@onnx_function` is recorded when it happens.** Python code can change
  weights between two calls. If the function was traced later, both calls would use the
  last weights.

## Modules

| Module in `jax2onnx/` | Task |
| --- | --- |
| `user_interface.py` | Public functions: checks the arguments, saves the file |
| `converter/conversion_api.py` | Runs the steps of a conversion |
| `converter/pytree_io.py` | Turns arguments and results that are pytrees into inputs and outputs |
| `converter/interface_names.py`, `source_names.py`, `name_scopes.py` | Names inputs and outputs, weights, nodes and values |
| `converter/faithfulness.py` | Contains `UnfaithfulExportError`, for exports that would change the behavior of the program |
| `converter/lowering_dispatch.py` | Calls the plugin of each equation |
| `converter/lowering_registry.py` | Stores the registered plugins |
| `converter/output_binding.py` | Checks that the inputs and outputs of an equation are bound |
| `converter/ir_context.py` | State of a conversion: values of the JAX variables, constants, origins of variable dimensions |
| `converter/ir_builder.py` | Adds nodes and constants to a graph |
| `converter/index_calculations.py` | Calculates positions that do not depend on an input |
| `converter/function_scope.py` | Builds the bodies of ONNX Functions |
| `converter/state_inputs.py` | Turns weights into inputs for `state=` |
| `converter/ir_optimizations.py` | Lists and runs the optimizer passes |
| `converter/bfloat16_legalization.py` | Computes in `float32` where the opset does not allow `bfloat16` |
| `converter/runtime_types.py` | Uses a wider type where ONNX Runtime has no kernel for a small integer or boolean type |
| `converter/int64_extrema.py`, `unsupported_fusions.py`, `branch_outputs.py`, `random_seeds.py` | Avoid errors of ONNX Runtime |
| `converter/ir_postprocess.py` | Removes shape details that could be wrong at run time |
| `plugins/plugin_system.py` | Registers plugins, activates their patches, implements `@onnx_function` |
| `plugins/_function_calls.py` | Records the calls of decorated functions |
| `plugins/_module_state.py`, `plugins/flax/_module_state.py`, `_carried_state.py` | Find the arrays that a call changes in Flax modules, and turn them into inputs and outputs |
| `plugins/_announcements.py` | Contains the warnings about what version 1.0 will do differently |
| `_comparison.py`, `validation/` | Compares exported models with JAX |
| `_web/` | Runs models with ONNX Runtime Web |
| `_compat/jax.py` | Contains everything that differs between JAX versions |

<a id="conversion-pipeline-detailed"></a>

## Conversion pipeline

### 1. Tracing

- Every array in `inputs` becomes a `jax.ShapeDtypeStruct`. A name such as `"B"`
  becomes a symbolic dimension of JAX, the same one in all inputs.
- The [patches](plugin_system.md#patch-a-public-function) of the plugins become
  active. A patched function such as `jnp.concatenate` or `nnx.Linear.__call__`
  appears as one equation in the JAXPR, instead of the many primitives inside it.
- `jax.make_jaxpr` records the function. A call of a decorated function
  [records a JAXPR of its own](advanced_topics/subgraph_input_handling.md#functions).
  Then the patches are removed.
- The first trace also shows which arrays the function changes in Flax modules. In the
  next trace, these are [inputs and outputs](../user_guide/faithful_inference.md#state-that-changes).
  This is repeated until no other array changes.
- Typed PRNG keys are replaced by their `uint32` data, because ONNX has no dtype
  for them.

### 2. Inputs and constants

An `IRContext` is created. The inputs and the constants of the JAXPR are added to
the graph. A constant is named after the attribute or variable that holds it. Each
input listed in `inputs_as_nchw` gets a `Transpose`.

### 3. Lowering

For each equation, the converter

1. finds the plugin by the name of the primitive,
2. checks that all inputs are bound,
3. calls `lower(ctx, eqn)` of the plugin,
4. checks that every output is bound to a value of the current graph.

Some equations contain a body: loops, branches and functions decorated with
`@onnx_function`. Their plugins lower the body in the same way, but into a graph
of its own. [Subgraph Inputs](advanced_topics/subgraph_input_handling.md)
describes how values get into such a graph.

### 4. Model finalization

1. The ONNX Functions are attached to the model.
2. The [optimizer](advanced_topics/ir_optimizer.md) simplifies the graph.
3. `bfloat16` operators that the target opset
   [does not allow](../about/dependencies.md#bfloat16-and-the-onnx-operator-schemas)
   are computed in `float32`. Plugins do not have to consider this.
4. Patterns that ONNX Runtime does not support or computes incorrectly are replaced:
   missing kernels for integers and booleans, some `int64` comparisons, wrong fusions,
   repeated outputs of a branch, and random operators without a seed. The
   [list of gaps](../about/dependencies.md#gaps-that-the-export-avoids) names the
   modules.
5. The [IR version](../about/dependencies.md#ir-version-of-exported-models) is
   raised if a dtype requires it.
6. The inputs and outputs get their final names. An internal value with such a name is
   renamed.

An error in the optimizer does not stop the export. It is logged, and the graph
keeps the changes made before the error. An error in step 3 or 4 stops the export,
because the model could be invalid or wrong.

### 5. Export

1. Shapes of intermediate values are relaxed. In the body of a loop, only the
   number of dimensions remains.
2. State inputs get their default values.
3. 4-bit weights are reordered, if the user allows it.
4. The nodes of each scope are numbered from 0.
5. The model is converted to protobuf and saved, depending on `return_mode`.

## Where to make a change

| Goal | Place |
| --- | --- |
| Support a JAX primitive or a layer | A [plugin](plugin_system.md) |
| Correct the result of one operation | Its plugin |
| Simplify a pattern that several plugins produce | An [optimizer pass](advanced_topics/ir_optimizer.md) |
| Adapt to a new JAX version | `_compat/jax.py` |
| Work around a missing kernel of ONNX Runtime | The plugin, or a module of step 4 above if many plugins are affected, with a new row in the [list of gaps](../about/dependencies.md#gaps-that-the-export-avoids) |
| Change the names of inputs or outputs | `converter/interface_names.py` |
| Change arguments or the file format | `user_interface.py` |

## Debugging

| Setting | Effect |
| --- | --- |
| `J2O_PRINT_JAXPR=1` | Prints the JAXPR |
| `to_onnx(..., record_primitive_calls_file="calls.json")` | Writes all equations and their plugins to this file |
| `JAX2ONNX_ENABLE_STACKTRACE_METADATA=1` | [Stores in each node](../user_guide/stacktrace_metadata.md) which plugin and which line of your code created it |
| `JAX2ONNX_STRICT_OPTIMIZER_FAILURES=1` | Raises errors of the optimizer |
| `JAX2ONNX_IROPT_DEBUG=1` | Prints the optimizer passes and their changes |
