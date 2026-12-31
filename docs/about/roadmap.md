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

Version 1.0.0 contains all changes of [version 0.24.0](#upcoming-version-0240). This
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

## Upcoming version: 0.24.0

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

<a id="upcoming-version-0230"></a>

## Current version: 0.23.0

Existing calls of `to_onnx` keep working. The inputs and outputs of an exported model keep
their names and dtypes. Inside a model, weights and nodes have
[new names](#readable-names), and [ONNX functions](#onnx-functions-0230) can appear that were
missing before.

### Models to export again

Earlier versions exported the following programs without an error, but the models return
other results than JAX. If you use a model that contains one of these programs, export it
again.

| The program contains | Wrong since |
| --- | --- |
| An `@onnx_function` that reads a weight, an attribute or a global that changes between two calls | 0.9.0 |
| A Flax Linen model with `capture_intermediates=True` or in a block of `nn.intercept_methods` | 0.11.0 |
| An `@onnx_function` that receives a number or a text from `input_params` by keyword | 0.18.0 |
| A model with `state=` that runs over the `values()` of a dictionary of layers | 0.19.0 |
| A function with `jax.jit` that the same process exported before with another `prng_mode` | 0.20.0 |

### Readable names

Weights and nodes have [the names of your program](../user_guide/readable_models.md).
They follow modules, attributes, dictionary keys, `jax.named_scope` and `checkpoint_name`:

| | 0.22.0 | 0.23.0 |
| --- | --- | --- |
| Weight | `const_0` | `encoder.kernel` |
| Node | `node_Gemm_0` | `encoder/Gemm_0` |
| Call of an ONNX function | `Block_1` | `blocks.0` |
| Input of an ONNX function | `f_in_0` | `x` |

Transformations such as `jax.jit` and `nnx.remat` do not change the names.

<a id="onnx-functions-0230"></a>

### ONNX functions

A call of an [`@onnx_function`](../user_guide/onnx_functions.md) is now recorded when it
happens. It computes what JAX computes at that moment.

- **Changed weights take effect.** If a program changed weights, attributes or globals
  between two calls, both calls used the same values, without an error.
- **Every reference works.** A function that was imported by name, stored in a table or
  wrapped in `functools.partial` lost its ONNX function. So did a class that a notebook
  defines again, or that was transformed before the export, as in
  `RematBlock = nn.remat(Block)`. A decorated lambda, local function or method made every
  later export in the process fail.
- **Arguments and results can be any pytree.** Functions can take dictionaries, `None` and
  strings, and return several arrays, a new Flax variable or a changed Equinox module. If
  a function changes a dictionary or list that it receives, the export stops with an error.
- **Flax Linen modules can compute arrays with JAX in `setup`,** such as a table of
  positions. If a decorated module or a module in one of its attributes did this, the
  export failed.
- **A Python number stays a number,** so a function can use it in an `if`. It is no longer
  an input of the ONNX function, and calls with different numbers have different
  functions. Pass an array to keep one function with an input.
- **`input_params` keep their values in a function.** If a function received a number or a
  text from `input_params` by keyword, the model had a Boolean input instead and gave wrong
  results. A flag that Python code reads, as in `if flag:`, stopped the export. Now only a
  flag that can change when the model runs becomes an input.
- **`jax.grad` and `jax.jvp` work,** and a function under `jax.vmap` stays a function. A
  derivative is part of the calling graph.
- **State passes through functions.** `nnx.split` and `nnx.merge` work with decorated
  modules, for example with a cache. A decorated module can read
  [declared state](../user_guide/state_inputs.md) from itself.
- **Exported models are released.** A model with decorated modules stayed in memory until
  the process ended.

### Models with state

- **Flax NNX transformations work inside a model:** `nnx.jit`, `nnx.remat`, `nnx.scan`,
  `nnx.vmap`, `nnx.grad`, `nnx.cond`, `nnx.while_loop` and `nnx.fori_loop`, and also
  `nnx.RNN`, `sow`, `nnx.capture` and draws from the `nnx.Rngs` of a module. Before, they
  raised an error about a different trace level.
- **Inputs and outputs can be pytrees,** such as a dictionary or an `nnx.State`. Every
  array becomes an input or output with a name such as `state.norm.mean`. A model can
  [take its state](../user_guide/faithful_inference.md#state-that-changes), for example a
  cache, and return the new one.
- **A lost change is explained.** If a model changes its variables and would lose the
  change, `to_onnx` raises `UnfaithfulExportError`. The error names the module and lists
  the ways to proceed.
- **An export does not change the model.** If a program changed a dictionary or list in a
  Flax NNX module, the module contained traced values after the export.
- **Flax Linen models can return the results of their layers.** With
  `capture_intermediates=True`, the model also returns the results of layers such as
  `nn.Dense`, and interceptors from `nn.intercept_methods` run for them. Before, the model
  left both out without an error.
- **Random keys can be inputs,** as in `to_onnx(sample, [jax.random.key(0)])`. In the
  model, a key consists of its two `uint32` words.
- **`jax.checkpoint` works with more programs:** with a loop or branch that uses a random
  key, and under `jax.grad` with JAX versions before 0.12 or in a branch that creates a
  random key.
- **`jax.grad` works through `x.at[...].set(y)`,** as Flax writes the variables of a
  module. Before, the export failed.
- **Layers in a dictionary keep their order with `state=`.** If a model runs over
  `layers.values()`, the exported model called the layers in alphabetical order and gave
  wrong results. This happened with a `dict` and with `nnx.Dict`.
- **Every export uses its own `prng_mode`.** If a function with `jax.jit` was exported
  again with another mode, the new model still used the first one.

### Comparison with JAX

- **`python -m jax2onnx.validation`** checks an installation without a checkout. The
  documentation contains the [results of each release](validation_results.md).
- **More browsers.** `allclose(..., runtime=...)` runs a model in Node.js, Chromium,
  Firefox or WebKit. Before, this needed a checkout and supported Node.js and Chromium.
- **`allclose(..., optimize=True)`** turns on the graph optimizations of the runtime.
- **`allclose` warns if a dtype is different.** From version 1.0, it will return `False`
  then.

### Type information and errors

- **Warnings announce version 1.0.** If it will treat a layer in training mode, random
  numbers or a lost change of a dictionary differently, a `FutureWarning` says how to keep
  the current behavior.
- **Editors and type checkers know the public interface.** The package contains its type
  information. The return type of `to_onnx` follows from `return_mode`, and
  `@onnx_function` keeps the type of a function or class.
- **`output_path` without `return_mode="file"` gives a warning,** because no file is
  written.
- **Errors name the source line** of the operation that cannot be exported. Errors about
  [declared state](../user_guide/state_inputs.md) name the exported function, no longer an
  internal one.

### Installation

- **Fewer packages.** `pip install jax2onnx` no longer installs `netron`, `einops` and
  `huggingface-hub`, because jax2onnx does not use them. If your program uses one of them,
  add it to your own requirements.

### Fewer nodes

Exported models need fewer nodes, mainly to read parts of an array:

| Program | Nodes in 0.22.0 | Nodes in 0.23.0 |
| --- | ---: | ---: |
| `x[i]` with an integer `i`, also under `jax.vmap` | 10 | 2 |
| `jax.vmap(lambda s, n: s[n - 1])(x, lengths)`, the last token of every sequence | 13 | 5 |
| `jnp.take_along_axis(x, i, axis=1)` | 11 | 4 |
| `x[:, ::2]`, if the size of the axis is unknown | 13 | 1 |
| `x[:, 3]`, if the size of the axis is unknown | 9 | 2 |
| `i % 4` of integers | 12 | 1 |
| `i // 4` of integers | 12 | 5 |

- **The graph optimizations also work in loops and branches,** that is in the bodies of
  `lax.scan`, `lax.while_loop` and `lax.cond`.
- **One `Reshape` replaces several that follow each other,** and `Identity` nodes are left
  out.
- **A calculated size has its formula as name.** If an image of unknown size becomes a
  sequence, the length of the sequence is called `H*W` instead of `dynamic_0`.

## Past versions

[Past Versions](past_versions.md) lists the changes of all earlier versions.
