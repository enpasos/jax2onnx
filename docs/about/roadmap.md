# Roadmap

This page describes the goals for version 1.0.0, what is already done for it, and the
changes in the upcoming and the current version.

<a id="towards-jax2onnx-100"></a>

## Goals for version 1.0.0

Version 1.0.0 makes ONNX export a dependable part of deploying JAX models. Users
can verify a model on their target runtime, inspect how it works, and upgrade
without surprises.

### For users

- **Faithful inference.** The export keeps the model's state, precision and
  random numbers as they are in JAX. If it would change this behavior, it names
  the operation, explains the difference and requires an explicit choice.
- **Reproducible results.** For each release, the installed package exports
  representative JAX, Flax and Equinox models. A report shows which models are
  valid, run on each target and [match JAX](../user_guide/validation.md) within
  given tolerances. It names the tested versions, opsets, dtypes and shapes, so
  that users can repeat the checks.
- **Readable models.** The names of variables, parameters and
  [functions](../user_guide/onnx_functions.md) survive the conversion. Users can
  supply names that JAX loses during tracing. All other values get unique,
  meaningful names.
- **Inference in the browser.** The
  [validation with ONNX Runtime Web](../user_guide/browser_wasm.md) works with the
  installed package. Every release is tested in real browsers with different
  input sizes. The documentation lists the limits of browsers.
- **Predictable upgrades.** The documentation states which parts of the
  [Python API](../user_guide/api.md) and of the exported models stay compatible in
  all 1.x versions. Tests check these guarantees. Each breaking change comes with
  instructions for the migration.

### For contributors

- **One way to build graphs.** The converter and the plugins use the public,
  [typed API of ONNX IR](../developer_guide/advanced_topics/onnx_ir_builder.md).
  Changes to a graph keep names, metadata and the signatures of functions.
  Workarounds for single versions are isolated and tested.
- **Useful types.** The package contains type information, and the examples are
  checked against the installed version. Editors and type checkers infer the return
  type of `to_onnx` from its arguments. The converter uses
  [precise types](../developer_guide/advanced_topics/onnx_ir_typing_how_to.md) and
  explains where `Any` is necessary.

## Version 1.0.0 (in development)

Version 1.0.0 contains all changes of [version 0.24.1](#upcoming-version-0241). This
section lists what else changes. [Migrating to 1.0](migration.md) shows what to change in
your code.

### Faithful inference

- **Training mode is no longer exported as inference.** BatchNorm and Dropout layers in
  training mode compute what they compute in JAX. For Flax NNX, a warning says how to
  select [inference mode](../user_guide/faithful_inference.md#inference-or-training-mode).
- **Every model passes its state on to the next run,** also a bound Flax Linen model, and a
  Flax NNX model that version 0.23.0 could already export. What a call changes
  [becomes an input and an output](../user_guide/faithful_inference.md#state-that-changes)
  of the exported model.
- **Random numbers follow the key by default.** `prng_mode` is now `"threefry"`. Use
  `prng_mode="onnx"` for the ONNX random operators, which ignore the key.
- **Dropout masks match JAX.** With `prng_mode="onnx"`, a layer draws a mask of its own.
- **Flags reach every dropout.** A flag from `input_params` becomes an
  [input of the model](migration.md#flags-for-dropout) also for the dropout of an attention
  layer, and for an `nnx.Dropout` layer whose call passes `rngs`. Before, its value was
  fixed during the export.
- **`nnx.dot_product_attention` applies its dropout.** The export left it out before.

### Stricter checks

- **Invalid models are refused.** Every node is compared with the operators of the target
  opset. The error explains what is missing.
- **An internal error stops the export.** If a graph optimization failed, the model was
  returned half changed, with a warning in the log.
- **`allclose` compares the dtypes.** It returns `False` if one is different. Earlier
  versions only give a warning, or none before 0.23.0.

### Predictable upgrades

- **[Compatibility](compatibility.md)** states what stays the same in all 1.x releases:
  the Python interface, and the inputs and outputs of an exported model.

## Upcoming version: 0.24.1

- **No warning about `np.append` with NumPy 2.6.** It appeared during the export of
  `jnp.linalg.inv`, `solve`, `det` and other functions that use an LU decomposition. The
  exported models were correct.

<a id="upcoming-version-0240"></a>

## Current version: 0.24.0

Existing calls of `to_onnx` keep working. The inputs and outputs of an exported model keep
their names and dtypes.

### Models to export again

Earlier versions exported the following programs without an error, but the models return
other results than JAX. If you use a model that contains one of these programs, export it
again.

| The program contains | Wrong since |
| --- | --- |
| An update of more than 200,000 values at positions that can repeat, for example `x.at[i].add(y)`, `jax.ops.segment_sum` or the gradient of `x[i]`. ONNX Runtime [loses some of the values](../user_guide/known_limitations.md#repeated-positions) if it uses several threads, as it does by default. | 0.6.0 |
| A class with two base classes: the first has `@onnx_function` and inherits its `__call__`, the second overrides this method | 0.9.0 |
| A [part in 64 bits](../user_guide/api.md#dtypes-and-precision) in a program without x64 mode, if later parts use its 64-bit results, or if `jax.vmap` maps a `jax.jit`, `lax.scan` or `lax.cond` that contains it. The model can round to 32 bits there, and large `int64` values are wrong. | 0.18.0 |

### Models with state

- **The exported model passes its state on to the next run.** If a call changes arrays of
  a Flax NNX module, such as the cache of an attention layer, a counter or the random
  state, these arrays [become inputs and outputs](../user_guide/faithful_inference.md#state-that-changes),
  for example `state.cache_index` and `new_state.cache_index`. Before, the export stopped
  with an `UnfaithfulExportError`. This error now appears only for state that a model
  cannot pass on, for example a cache that grows.
- **`allclose` also compares the new state.** It starts the exported model with the state
  that the JAX model has at this moment.
- **A bound Flax Linen model survives its export** if it changes its variables, as in
  `net.bind(variables, mutable=["cache"])`. Before, the next call of this model in JAX
  failed with an `UnexpectedTracerError`.

### ONNX functions

- **Flax Linen modules can write to their variables,** for example to the cache of an
  attention layer, to a counter or with `sow`. The new values are further outputs of the
  ONNX function. Before, the export failed if a module with `@onnx_function` did this.
- **Functions under `jax.vmap` can return a value that the whole batch shares,** such as
  the new state of an Equinox `BatchNorm` with `out_axes=(0, None)`. Before, the export
  failed with the message `vmap has mapped output but out_axes is None`.
- **A class with `@onnx_function` can inherit its `__call__`,** and the program can take
  the method from the class before the export, as `nn.remat(Block)` and `block.__call__`
  do. Before, such a class lost its ONNX function.
- **A decorated class that only derives from a layer of Flax or Equinox,** as in
  `class Drop(nnx.Dropout)`, is exported like this layer. In version 0.23.0, the model lost
  the input `deterministic`, and an active dropout or a `BatchNorm` in training mode
  stopped the export.
- **Tools can inline the functions of a model.** `onnx.inliner` and the `InlinePass` of
  ONNX IR replace each call by the body of the function, for example to
  [change the opset](../user_guide/known_limitations.md#limits-of-the-onnx-tools).
  Before, `onnx.inliner` returned the model unchanged, and ONNX IR stopped with the
  message `Opset mismatch when inlining function`.

### Dtypes

- **A part of a model can calculate in 64 bits,** as in `with jax.enable_x64():` around
  `jnp.linalg.inv(x.astype(jnp.float64))`. The rest of the model
  [keeps its dtypes](../user_guide/api.md#dtypes-and-precision). Before, the export of many
  such parts failed with a message like
  `The decomposition of lu returns float32[3,3] instead of float64[3,3]`.

### Announcements for version 1.0

- **More models will pass on their state.** Models that version 0.23.0 could already export
  keep their inputs and outputs. If such a model does not return its new state, for example
  a bound Flax Linen model, a `FutureWarning` says how to
  [keep or change this](migration.md#models-that-change-their-state).
- **Another flag becomes an input.** If only an attention layer with dropout, or an
  `nnx.Dropout` whose call passes `rngs`, receives the flag `deterministic` from
  `input_params`, the exported model does not have this flag as an input. From version 1.0,
  it will. A `FutureWarning` now says how to
  [keep the current behavior](../user_guide/faithful_inference.md#a-flag-that-selects-the-mode-at-run-time).

### Installation

The documentation now says how to install jax2onnx
[without Flax and Equinox](dependencies.md#exports-without-flax-equinox-or-dm-pix), with
pip and with uv. `pip install jax2onnx` still installs both.

## Past versions

[Past Versions](past_versions.md) lists the changes of all earlier versions.
