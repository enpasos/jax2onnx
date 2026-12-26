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

Version 1.0.0 contains all corrections of [version 0.22.0](#upcoming-version-0220). This
section lists what else changes.

### Before you upgrade

[Migrating to 1.0](migration.md) shows what to change in your code.

- **Training mode is no longer exported as inference.** BatchNorm and Dropout layers in
  training mode compute what they compute in JAX. If a Flax NNX model would lose a state
  update or a random draw, `to_onnx` raises `UnfaithfulExportError`. Call `model.eval()`
  first, or [pass the state](../user_guide/faithful_inference.md#state-that-changes)
  through the model.
- **Random numbers follow the key by default.** `prng_mode` is now `"threefry"`. Use
  `prng_mode="onnx"` for the ONNX random operators, which ignore the key.
- **Weights and nodes have new names.** They carry the names of the model, such as
  `encoder.kernel` instead of `const_0`.
- **ONNX functions appear where they were lost.** A model can contain more
  [functions](#onnx-functions) than before.

### Faithful inference

- **An export stops if it would change the behavior of the program.**
  `UnfaithfulExportError` names the operation, explains the difference and lists the ways
  to proceed.
- **Dropout masks match JAX.** With `prng_mode="onnx"`, a layer draws a mask of its own.
  Dropout in attention layers was left out before.
- **Flax transformations keep their variables.** Models can use `nnx.jit`, `nnx.remat`,
  `nnx.scan`, `nnx.vmap` and `nnx.cond` inside, and also `nnx.RNN`, `sow` and `perturb`.
- **Invalid models are refused.** Every node is compared with the operators of the target
  opset. The error explains what is missing.
- **An internal error stops the export.** If a graph optimization failed, the model was
  returned half changed, with a warning in the log.

### ONNX functions

A call of an [`@onnx_function`](../user_guide/onnx_functions.md) is now recorded when it
happens. It computes what JAX computes at that moment.

- **Changed weights take effect.** If a program changed weights, attributes or globals
  between two calls, both calls used the same values, without an error.
- **Every reference works.** A function that was imported by name, stored in a table or
  wrapped in `functools.partial` lost its ONNX function. So did a class that a notebook
  defines again. A decorated lambda, local function or method made every later export in
  the process fail.
- **Exported models are released.** A model with decorated modules stayed in memory until
  the process ended.
- **Arguments and results can be any pytree.** Functions can return several arrays, a new
  Flax variable or a changed Equinox module, take dictionaries, `None` and strings, and
  have no result at all.
- **`jax.vmap`, `jax.grad`, `jax.jvp` and `jax.checkpoint` work.** A mapped function stays
  a function. A derivative is part of the calling graph.
- **State passes through functions.** `nnx.split` and `nnx.merge` work with decorated
  modules that contain BatchNorm, Dropout or a cache. A decorated module can read
  [declared state](../user_guide/state_inputs.md) from itself.

### Readable models

- **[Names come from the model](../user_guide/readable_models.md).** Weights, nodes,
  functions and their results are named after modules, attributes, dictionary keys,
  `jax.named_scope` and `checkpoint_name`. A name occurs only once in each graph.
- **Inputs and outputs can be pytrees.** Every array gets a name such as
  `state.norm.mean`.
- **Exports are repeatable.** Exporting a model twice gives the same graph.
- **Models have fewer nodes, also in loops.** `x[:, 0]` takes one node instead of two, and
  `x[i]` with one position `i` two instead of ten, also under `jax.vmap`. The last token of
  every sequence takes five instead of 13, `i % 4` one instead of twelve, and
  `jnp.take_along_axis` four instead of twelve. One `Reshape` replaces several that follow
  each other. The graph optimizations now also work in the bodies of `lax.scan`,
  `lax.while_loop` and `lax.cond`. A loop that generates 200 tokens became 20 % faster.
- **Axes of unknown size need fewer calculations.** `x[:, ::2]` takes one node instead of
  13, and `x[:, 3]` two instead of nine. A calculated size of an output has its formula as
  name: an image of unknown size that becomes a sequence has `H*W` entries, not
  `dynamic_0`.
- **Errors name the source line** of the operation that cannot be exported.

### Predictable upgrades

- **[Compatibility](compatibility.md)** states what stays the same in all 1.x releases:
  the Python interface, and the inputs and outputs of an exported model.

### Type information

- **Editors and type checkers know the public interface.** The package contains its type
  information. The return type of `to_onnx` follows from `return_mode`, and
  `@onnx_function` keeps the type of a function or class.
- **`output_path` without `return_mode="file"` gives a warning,** because no file is
  written.

### Comparison with JAX

- **`python -m jax2onnx.validation`** checks an installation without a checkout. The
  documentation contains the [results of each release](validation_results.md).
- **The examples in the docstrings of JAX** are exported every night. With JAX 0.12.1,
  1,573 of 1,601 examples give the results of JAX. The others need, for example, a Python
  callback or the Schur form of a matrix.
- **More browsers.** `allclose(..., runtime=...)` runs a model in Node.js, Chromium,
  Firefox or WebKit. Before, this needed a checkout and supported Node.js and Chromium.
- **`allclose(..., optimize=True)`** turns on the graph optimizations of the runtime.
- **`allclose` compares the dtypes.** Before, a model that returned integers instead of
  floats could pass.

## Upcoming version: 0.22.0

### New names of outputs

**The outputs of a model have new default names.** They were named after the last
operation, so a change inside a model could rename them. For example, one more layer turned
`out_1` into `out_2`. Now the names follow from the result of the function:

| Result of the function | Names in 0.21.0 | Names in 0.22.0 |
| --- | --- | --- |
| An array from two `nnx.Linear` layers | `out_1` | `out_0` |
| `jnp.sin(x)` | `jnp_sin_out_0` | `out_0` |
| `(jnp.sin(x), x + 1)` | `jnp_sin_out_0`, `add_out_0` | `out_0`, `out_1` |
| `{"mean": …, "std": …}` | Names of operations | `mean`, `std` |

If a program reads the outputs by name, change the names in the program, or keep the old
names with `to_onnx(..., output_names=["jnp_sin_out_0"])`. The names of inputs and the order
of outputs are the same as before.

### Models to export again

Earlier versions exported the following programs without an error, but the models return
other results than JAX, some of them only in certain versions of ONNX Runtime. If you use a
model that contains one of these programs, export it again. The sections below describe each
case.

| The program contains | Wrong since |
| --- | --- |
| `avg_pool` or `max_pool` of Flax with `padding="SAME"` and a window smaller than the stride | 0.9.0 |
| Flax `Conv` with `kernel_dilation`, exported for images of unknown size | 0.9.0 |
| A convolutional network that also returns an intermediate result | 0.9.0 |
| `nnx.dot_product_attention` with `is_causal=True` | 0.9.0 |
| A dropout layer that stays active in the model, used with ONNX Runtime 1.25 or later | 0.9.0 |
| `jax.nn.dot_product_attention` with only one of `query_seq_lengths` and `key_value_seq_lengths` | 0.9.0 |
| `jax.nn.logsumexp` of masked log-probabilities, that is of values with `-inf` | 0.12.1 |
| Random numbers with the default `prng_mode`, for example from `truncated_normal` (0.9.0), `categorical` (0.12.1) or `randint` (0.21.0) | 0.9.0 |
| `lax.cond` with a branch that returns the same array twice | 0.9.0 |
| `lax.dynamic_slice` with a start outside the array | 0.9.0 |
| `jnp.argmax` or `argmin` with a negative axis under `jax.vmap` | 0.12.2 |
| `jnp.matmul(a.T, v)` with a vector `v`, and since 0.12.2 also `jnp.dot(a.T, v)` | 0.9.0 |
| `x / jnp.linalg.norm(x, axis=1)` of a square matrix | 0.12.1 |
| Two reshapes in a row, if the size of the batch is unknown | 0.10.1 |
| Half of an unknown size, rounded up as in `-(-x.shape[0] // 2)` | 0.9.0 |
| The square of an unknown size next to its double, as in `(x.shape[0] + 1) ** 2` | 0.12.0 |
| A size of `-1` in `inputs`, together with operations that use the size, such as `x.mean(0)` | 0.9.0 |
| `jnp.floor_divide` of floats | 0.12.2 |
| Integers: `1 % y`, powers and products that overflow, or `jnp.clip` with fractional bounds | 0.9.0 |
| `nnx.RMSNorm` with `reduction_axes` | 0.9.0 |
| `jax.scipy.special.gammainc` and `betainc`, and `lax.cumlogsumexp` of values above 88 | 0.12.2 |

### Linear algebra for matrices of any size

[@yutomi7a](https://github.com/yutomi7a) described these gaps in the
[design notes of jaxodide](https://github.com/yutomi7a/jaxodide)
([#352](https://github.com/enpasos/jax2onnx/issues/352)).

- **`jnp.linalg.inv`, `solve` and `slogdet` export for every static size.** They
  failed above 2 × 2. Functions built on them now work too, for example
  `jnp.linalg.tensorinv` and `jax.scipy.stats.multivariate_normal.logpdf`.
- **So do `jnp.linalg.svd`, `svdvals`, `eigh`, `eigvalsh` and `qr`.** Before,
  `eigh` stopped at 2 × 2, `svd` returned vectors only for 1 × 1, `svdvals` needed
  a side of at most 2, and `qr` did not accept batches. `jnp.linalg.pinv`,
  `lstsq`, `matrix_rank` and `cond` export too. Singular vectors and eigenvectors
  can have
  [other signs than in JAX](../user_guide/known_limitations.md#linear-algebra).
- **The graph no longer grows with the matrix.** All of these functions work in a
  `Loop`. A 20 × 20 Cholesky factorization had 9,426 nodes. It now has 61, like
  one of any other size. They accept several batch axes and symbolic batch sizes.
- **`jnp.linalg.cholesky` returns only NaN for a matrix that is not positive
  definite,** as JAX does. Some entries were numbers before.
- **`inv`, `solve`, `det`, `slogdet`, `cholesky` and `solve_triangular` accept
  complex matrices.** `jax.scipy.linalg.expm` exports.
- **`lax.linalg.tridiagonal_solve`, `hessenberg` and `tridiagonal` accept batches and
  every size.** `tridiagonal_solve` exchanges rows, so a zero on the diagonal no longer
  gives NaN.
- **`jnp.linalg.eigvals` of a 2 × 2 matrix** returned only zeros for a rotation. It lost
  the imaginary part if a real matrix has complex eigenvalues.
- **`lax.switch` with more than two branches and `lax.platform_dependent`
  export.** Both failed. The export takes the branch for CPUs, or else the
  default branch.

### Matrix products

- **Products of arrays with different types load.** `a @ b`, `jnp.dot` and `jnp.einsum`
  with a float and an integer array gave models that ONNX Runtime rejects.
- **`jnp.einsum` accepts every form of JAX.** Equations without `->` such as `"ij,j"`,
  lists of axes instead of an equation, and a given order of contractions failed.
- **Products with a prescribed precision,** such as `precision="F16_F16_F32"`, export.
  The gradient of attention in float16 needs them.

### Integer shifts

[@yutomi7a](https://github.com/yutomi7a) fixed the export of logical shifts on
signed integers ([#346](https://github.com/enpasos/jax2onnx/pull/346)).

- **`lax.shift_left` and `lax.shift_right_logical` on signed integers.**
  The export had emitted `BitShift` on signed types, which ONNX allows only
  for unsigned types, so ONNX Runtime refused to load the model with
  `INVALID_GRAPH`. The operands are now reinterpreted as the unsigned type
  of the same width and the result is cast back. Negative shift amounts and
  amounts of at least the bit width give zero, as in JAX. 16-bit shifts in
  both directions, including `lax.shift_left` on uint16, use uint32 so that
  they load on ONNX Runtime 1.31.
- **Arithmetic right shifts match JAX for every amount and type.**
  `lax.shift_right_arithmetic` and `jnp.right_shift` returned the operand
  unchanged for negative amounts. They now fill with the sign bit, as JAX
  does. On unsigned types, `lax.shift_right_arithmetic` filled with zeros
  instead of copies of the top bit. The graph is also smaller.
- **16-bit `jnp` and arithmetic shifts load.** `lax.shift_right_arithmetic` and
  `jnp.right_shift` on int16 failed to load on every ONNX Runtime version up to
  1.32. `jnp.left_shift` on both 16-bit types, and right shifts on uint16,
  failed on versions before 1.32.

### Integer arithmetic

[@yutomi7a](https://github.com/yutomi7a) found these gaps while comparing
[jaxodide](https://github.com/yutomi7a/jaxodide) with jax2onnx
([#352](https://github.com/enpasos/jax2onnx/issues/352)).

- **Integer division gives JAX's result for every divisor.** A zero divisor
  made ONNX Runtime report an error. The smallest integer divided by -1 ended
  the whole process on x86 CPUs. This affected `lax.div`, `lax.rem`,
  `jnp.floor_divide`, `jnp.remainder`, `jnp.divmod` and `jnp.fmod`. A constant
  divisor other than 0 and -1 still exports as a single `Div`.
- **Integer products wrap around.** `jnp.prod` and `lax.reduce_prod` stopped at
  the largest or smallest value of the type, and did not load for uint32 and
  uint64.
- **More types load.** ONNX Runtime has no kernels for some operators on 16-bit,
  unsigned or boolean data. Models with `lax.select`, `jnp.where`, `lax.max`,
  `lax.sort`, `lax.cumsum`, `jnp.argmax` or `jax.random.permutation` could
  therefore fail to load. The export now runs such an operator in a wider type
  and casts the result back. Sorting uint64 is
  [still not possible](dependencies.md#onnx-runtime-kernel-gaps).

### Numbers and their types

- **A number adopts the type of the array beside it, as in JAX.** For a float16 `x`,
  `x * jnp.full((2,), 2.0)`, `jnp.floor_divide(x, 0.5)` and `jnp.fmod(x, 0.5)` were
  computed and returned in float32. `jnp.bitwise_and(x, 1)` turned int8 into int32.
  With x64 enabled, float32 became float64.
- **`jnp.floor_divide` of floats no longer returns the next integer.**
  `jnp.floor_divide(1.0, 0.1)` gave 10, while JAX and Python give 9 because the float
  0.1 is a little larger than 1/10. `x // y` and `jnp.divmod` were correct.
- **`jnp.copysign` reads the sign of a negative zero, and `jnp.isfinite` accepts
  integers.** The model for integers did not load.
- **`jnp.clip` of integers accepts fractional bounds.** `jnp.clip(x, 0.5, 2.5)`
  rounded the bounds down and returned integers. JAX returns floats between 0.5 and 2.5.
- **Activations of integers load.** `jax.nn.gelu`, `elu`, `selu` and others of an
  integer array gave models that ONNX Runtime rejects.
- **The parameter of an activation can be an array.** `jax.nn.elu`, `celu` and
  `leaky_relu` failed if `alpha` or `negative_slope` was learned.
- **Every form of a call exports.** If a call used an argument that the export does
  not know, or passed numbers where it expects arrays, the export failed. It now
  follows the implementation of the function in JAX.
- **Max and min pooling accepts any axes and types.** `lax.reduce_window` with
  `lax.max` or `lax.min` gave a model that ONNX Runtime cannot run if the array had more
  than three axes, for example a batch of images with channels. Integers export too, and so do
  `linen.max_pool` and `min_pool` in `jax.vmap`.
- **Constants of the program are computed by JAX.** Code inside
  `jax.ensure_compile_time_eval()` runs the original JAX functions.
- **An export leaves JAX as it was.** After the first export, `jnp.cumsum(x, 0)`
  raised a `TypeError` for the rest of the process. For that reason, `jnp.cumsum` no
  longer accepts `reverse` and `exclusive`, which JAX does not have.
  `jax.lax.cumsum` accepts `reverse`.
- **bfloat16 follows the rules of the other floating-point types.** `jnp.floor_divide`
  did not round down, and `jnp.nancumprod` kept NaN. `jnp.fmod`, `lax.rem`, `x % y` and
  `lax.reduce_precision` failed.
- **`avg_pool` with `count_include_pad=False` accepts float16 and bfloat16.** Flax returns
  float32 for them, and so does the export now. It failed before. With x64 enabled, the
  result is float64, also for float32 images.

### Layers and attention

- **Layers calculate in the type that Flax or Equinox choose.** If the parameters of a
  layer have another type than its input, or if the layer has a `dtype`, some layers
  calculated in the type of the input and returned it. This affected `nnx.Embed`,
  `nnx.Einsum`, `nnx.PReLU`, `LayerNorm`, `linen.DenseGeneral`, and `Linear`,
  `MultiheadAttention` and `PReLU` in Equinox.
- **Normalization layers use their axes.** `nnx.RMSNorm` ignored `reduction_axes`. The export
  of `nnx.LayerNorm` and `nnx.BatchNorm` failed if they normalize over other axes than the
  last one.
- **Attention uses every argument.** `nnx.dot_product_attention` ignored `is_causal`, and
  failed for more than one batch axis. `eqx.nn.MultiheadAttention` accepts every
  `process_heads`, for example a rotation of neighbouring pairs.
- **Attention under `jax.vmap` with one mask for the whole batch loads.** ONNX Runtime
  rejected the model if the batch axis of a mask or a bias has the size 1.
- **Dropout layers load and stay active.** ONNX Runtime 1.25 and later removed an active
  dropout between two operations. With `input_params={"deterministic": True}`, a model did
  not load if the dropout was its first operation.
- **Dropout uses every argument.** If a program calculated the flag or received it as an
  argument, the model ignored it and had another input `deterministic`. An always active
  dropout next to one with a flag in `input_params` followed this flag, too. The layers of
  Flax ignored `broadcast_dims`.
- **Dense and normalization layers accept a single vector.** `nnx.Linear`,
  `nnx.LoRALinear`, `linen.Dense` and `BatchNorm` gave models that did not load.
- **`nnx.Einsum` accepts a bias on any axis.** `eqx.nn.Linear` with `"scalar"` as input or
  output size exports with the right shape. `linen.Dense` no longer ignores `dot_general`.

### Kernels and optimizations of ONNX Runtime

- **Sums of masked log-probabilities stay finite.** `jax.nn.logsumexp(x, axis=1)` and
  `logmeanexp` returned `-inf` in float32 for a row that starts with `-inf` if all its
  other entries are below -104. They exported as `ReduceLogSumExp`, which ONNX Runtime
  computes wrongly in that case. The export now uses the formula of JAX.
- **`1 % y` of integers returns the result of JAX.** ONNX Runtime turns
  `(1 / y) * z` into `z / y`, which is another number for integers. In a default
  session, `1 % y`, `jnp.fmod(1, y)`, `jnp.divmod(1, y)` and `(1 // y) * z` returned
  wrong values without an error.
- **float16 products after a change of the first axis no longer end the process.**
  An example is `jnp.swapaxes(x, 0, 1) @ w` with a constant `w`. ONNX Runtime crashed
  while it loaded the model.
- **float64 layers, activations and determinants load.** ONNX Runtime has no float64
  kernels for convolutions, average pools, `Elu`, `Softplus`, `Gelu`, `Det` and similar
  operators. The export now uses operators that have one.
- **`jax.nn.silu` loads at opset 25 and later.** ONNX Runtime accepts `Swish` only in
  models of opset 24.
- **Convolutions, average pools and determinants of integers export.** So do derivatives
  of convolutions with strides, which failed with `NotImplementedError`.
- **`jnp.hanning`, `jnp.hamming` and `jnp.blackman` are exact for every length.** For the
  length 1 they returned NaN instead of 1. In float64 they had errors near 1e-8.
- **The largest and smallest of int64 numbers are exact.** ONNX Runtime before 1.32
  orders numbers wrongly if they differ only in their lower 32 bits. This affected
  `jnp.maximum`, `jnp.clip`, `jnp.max` and others.
- **Powers of integers wrap around.** `x ** 7` stopped at the smallest int32 number on
  overflow. For int8, int16 and unsigned numbers, even `x ** 2` gave an invalid model.
- **Norms of images load.** `jnp.linalg.norm(x, axis=(1, 2), keepdims=True)` of an array
  with four axes gave a model that ONNX Runtime cannot load. Norms now export as one
  `ReduceL2` or `ReduceL1`.
- **Empty arrays give the results of JAX.** `jnp.all` of an empty array is true. It was
  false in ONNX Runtime 1.24. `jnp.mean` over an axis of size 0 returns NaN instead of 0.
  `jnp.einsum` with an empty array no longer ends the process in ONNX Runtime 1.24.
  Models with sums, products or quotients of an empty constant, or with `jnp.var` of an
  empty array, did not load in ONNX Runtime before 1.27, or returned another shape.
- **`jnp.mean` of integers loads.** It gave an invalid model. float16 numbers are now
  added in float32, as in JAX, so that a long axis does not overflow.

### Special functions

- **Special functions agree with JAX in their whole range.** `gammainc`, `betainc`,
  `erf_inv`, `digamma`, `lgamma`, `zeta` and others were inaccurate or wrong for part of
  it.
- **Special functions load in float64.** ONNX Runtime has no float64 kernels for `Erf`,
  `Tan`, `Acos` and similar operators. This also affected `jax.random.normal` with
  `prng_mode="threefry"`.
- **`jax.nn.squareplus` keeps small results.** `squareplus(-100.0)` was exact to four
  digits only, and `squareplus(-inf)` was NaN. JAX corrected its own formula in
  version 0.12.
- **`jnp.nextafter`, `jnp.spacing` and `jnp.frexp` are exact.** Close to a power of two
  they could return another number, for example a mantissa of 1.0 instead of 0.5.
  `jnp.nextafter` also failed for arguments of different shapes.
- **`jnp.cumprod` works at every opset.** It needed opset 26. Below, it exports as a
  `Loop`.
- **`jnp.nancumprod` needs memory for its result only.** It built a square matrix over the
  axis, and failed for 8-bit and 16-bit integers.

### Derivatives inside the model

- **`jax.grad` reaches into `jax.jit`, `lax.scan`, `lax.cond` and `jax.checkpoint`.**
  Before, layers such as `nnx.Linear` and functions such as `jnp.reshape(x, (n, -1))`
  failed there with "Differentiation rule not implemented", and `jax.vmap` failed with
  "Batching rule not implemented". The derivatives now come from JAX instead of
  hand-written rules.
- **Derivatives of branches, pooling and `lax.reduce_window` export.** This also
  covers `lax.pad` with padding between the entries.
- **`lax.bitcast_convert_type` from floats to integers works at every opset.** It
  needed opset 26. `jnp.modf` and the derivative of `lax.erf` use it.

### Random numbers

- **Samples have the right distribution by default.** The default mode ignores the key.
  Before, it also returned wrong samples, without an error:
    - `jax.random.categorical` with the probabilities 2, 8, 20 and 70 % drew the classes
      with 19, 20, 23 and 37 %.
    - `randint(key, shape, 0, 2)` returned only zeros, and `choice` almost always one of
      the first entries. The low bits of all random integers were zero.
    - Two calls of `normal`, `bernoulli` or `categorical` with different keys returned the
      same numbers.
    - `jax.vmap` over many keys returned one sample for all of them.
- **More distributions follow the key.** With `prng_mode="threefry"`, `gamma`,
  `loggamma`, `beta`, `dirichlet`, `t` and `poisson` of `jax.random` export, and so do
  float64 samples of `normal`. The shape of a draw can contain symbolic dimensions.
- **`jax.random.fold_in` gives a new key in both modes.** By default, it returned the key
  unchanged, so all keys that a program derives from one key were equal.
- **`jax.random.truncated_normal` draws numbers.** By default, the model contained zeros
  instead. `lax.rng_bit_generator` returned zeros, too.
- **`jax.random.bernoulli` does not depend on the runtime.** ONNX Runtime returns the
  opposite of what the text of the ONNX operator `Bernoulli` says. The export balanced
  this, so a runtime that follows the text returned the opposite result. The model now
  compares a uniform number with the probability, as JAX does.

### Convolutions and windows

- **Averages over small windows are correct.** With `padding="SAME"` and a window smaller
  than the stride, such as 2×2 at every fourth pixel, `avg_pool` of Flax returned wrong
  numbers in ONNX Runtime, without an error. `max_pool` returned wrong numbers in older
  versions of the runtime and fails in newer ones. This affected all releases since 0.9.0.
- **Averages at the border are correct in ONNX Runtime 1.24.** If the end of an axis gets
  more padding than the start, as with `padding="SAME"` and a window of two elements,
  `avg_pool` of Flax divided by too few elements at the lower and right border, without an
  error. This affected all releases since 0.9.0, and the average pools of Equinox since
  0.12.5. ONNX Runtime 1.25 and later calculate the same models correctly.
- **Paddings are numbers.** The model named the padding `SAME` and left the calculation to
  the runtime. The ONNX standard keeps this only for old models, and runtimes calculate it
  differently. It is now used only if the padding depends on a size that is unknown at
  export.
- **Dilated convolutions keep their padding.** Flax `Conv` with `kernel_dilation` and an
  image of unknown size was exported without any padding, so the result was too small. There
  was no error, in all releases since 0.9.0. In Equinox, such a layer did not run at all.
- **Every convolution and window accepts images of unknown size.** `lax.reduce_window` and
  `lax.conv_general_dilated` with strides and `padding="SAME"` failed. `"SAME_LOWER"` works
  as well.
- **Generic pools know their size.** After `flax.linen.pool` with strides on an image of
  unknown size, `y.shape` was the shape of the input. This also affected an `avg_pool` that
  is imported by name, with `count_include_pad=False`.
- **All pools of Equinox export.** The runtime rejected a padding as large as the window.
  `use_ceil=True` works with an image of unknown size.
- **More transposed convolutions of Linen export.** With a stride larger than the kernel,
  current versions of ONNX Runtime rejected the model. Explicit paddings raised a
  `TypeError`.

### Loops and symbolic sizes

- **Loops keep every known size.** The export replaced the length of `lax.scan` by an
  unknown one. A loop that runs no step then returned an array with the wrong shape, as in
  `lax.scan(f, x[0], x[1:])` with a single element. The first size of other values was
  guessed from the surrounding loop. It now comes from JAX alone.
- **Sorting works along an axis of symbolic size.** This includes `jnp.sort`,
  `jnp.argsort`, `jnp.median` and `jnp.quantile` over a batch whose size is not known at
  export. `jnp.sort` also takes `axis=None`.
- **Every axis can have an unknown size.** `jnp.split`, `jnp.pad`, `lax.top_k` and
  `jnp.fft.fft(x, n)` failed for the axis that they work on. `jax.nn.dot_product_attention`
  failed for an unknown number of heads.
- **Divided sizes are rounded as in Python.** Half of an odd unknown size, rounded up as in
  `x[:-(-x.shape[0] // 2)]`, was rounded down, without an error. This affected all
  releases since 0.9.0. `jnp.resize` works with unknown sizes.
- **The square and the double of an unknown size differ.** For `n = x.shape[0]`, the model
  calculated `(n + 1) ** 2` as `2 * n ** 2 + 1`, without an error, because the export took
  `n ** 2` and `2 * n` for the same size. This affected the releases 0.12.0 to 0.21.0.
- **More calculated sizes export.** This includes `jnp.reshape(y, x.shape)` after a reshape
  that joined two axes of unknown size, as in attention between the pixels of an image, and
  `jnp.full`, `jnp.linspace` and `jax.nn.one_hot` with an unknown size.
- **Steps and open slices can be combined.** `x[::2, 1:]`, `x[rows, 1:]` and
  `x.at[::2, 1:].set(0)` failed to export if the size of the second axis is unknown.
- **New axes work for empty arrays.** `x[:, None, :-1]` stopped in ONNX Runtime if both axes
  of `x` have an unknown size and the result is empty, as for a sequence of one token.
- **Attention can be causal for sequences of unknown length.** With a known length, the
  model stores the mask once and not once per head. For 2048 tokens and 32 heads, each layer
  needs 4 MB instead of 128 MB.
- **`lax.fori_loop` accepts calculated bounds.** `lax.fori_loop(0, n, ...)` failed if `n` was
  an input of the model. The `scale` of `jax.nn.dot_product_attention` can be calculated too.
- **Shapes can name the sizes that a model accepts.** With `inputs=[("B", "4*H", "4*W", 3)]`,
  models failed to export if they use the size of such an axis. If JAX cannot trace a model
  for every size, the error now explains how to name the accepted ones. See
  [Models that accept only some sizes](../user_guide/known_limitations.md#models-that-accept-only-some-sizes).
- **A decision by an unknown size gives a warning.** For `n = x.shape[0]`, JAX answers
  `n % 2 == 0` with `False` and follows every `if n % 2:`, so the model contained this path
  for all sizes, without an error. The warning names the line of your program.
- **`jnp.arange(x.shape[0])` has the size of `x`.** With a symbolic batch size, it could not
  be added to a column of `x`.
- **Statistics of a batch export.** `jax.lax.psum`, `pmean`, `pmax` and `pmin` work over an
  axis that `jax.vmap(..., axis_name="batch")` names.
- **Models calculate fewer sizes.** With a symbolic batch size, `x.reshape(x.shape[0], 2, 2)`
  and `x[:, None]` take one node instead of four. Elementwise operators broadcast their
  inputs without a copy.
- **Only the selected branch is exported** if the predicate of `lax.cond` or the index of
  `lax.switch` is known at export.
- **`jnp.eye` of booleans and small integers loads.**

### Reading and writing parts of arrays

- **`lax.dynamic_slice` keeps the window inside the array.** A start outside the array
  gave wrong values. JAX moves the window to the nearest valid position, and the
  model now does the same.
- **Positions outside of an array give the results of JAX.** If one position in the array
  `i` was too large, `x[i]` made ONNX Runtime stop with an error, although JAX reads the
  nearest element. For this reason, `jax.scipy.ndimage.map_coordinates` failed for points
  outside of the image. The derivative of `x[i]`, and `jnp.take` with positions that the
  model calculates, had the same problem. `x[i]` now also takes two nodes instead of four.
  [Embedding layers](../user_guide/known_limitations.md#positions-outside-of-an-array)
  still report invalid tokens.
- **Positions and sizes keep their integer type.** An update at a `uint32` position of
  2³¹ or more changed the start of the axis instead of the end. A size that the program
  converts to `int8` or `int16` now overflows in the model as in JAX.
- **`lax.gather` and `x.at[...]` accept every layout.** `lax.dynamic_slice` under
  `jax.vmap` gave a model that ONNX Runtime cannot run. `jnp.searchsorted` failed if
  `jax.vmap` maps over the table, and so did `jnp.interp` in a jitted function.
- **Known positions become constants.** `x.at[:, ::2, 1].min(3.0)` took 89 nodes and
  takes 4 now, and `jnp.insert(x, 1, 7.0, axis=1)` takes 18 instead of 305.
- **`jnp.interp` handles every table of NumPy.** A position that occurs twice at the
  end of the table, as in a step function, returned NaN, and so did tables with
  infinite positions or values.
- **`lax.reduce` accepts any start value and function.** It required the neutral
  element of the reduction as a literal.

### Complex numbers

- **Most operations accept complex arrays.** Before, functions such as `jnp.sqrt`,
  `jnp.sum`, `jnp.where` or `jnp.stack` gave models that ONNX Runtime rejects. See
  [Complex numbers](../user_guide/known_limitations.md#complex-numbers).
- **`jnp.conj` of a real array with two columns returns the array.** The export
  took the columns for real and imaginary parts and negated the second one.
- **`jax.scipy.signal.welch` and `csd` export.** The multiplication of a part of a
  complex array, such as `z.at[1:-1].multiply(2)`, was missing.
- **Copies of complex arrays load.** ONNX Runtime rejected models with
  `jnp.array(z, copy=True)`, and `jax.device_put(z)` could not be exported.

### Operations without a plugin

- **An operation that JAX computes with other operations can be exported.** It failed
  with `No plugins registered for primitive`. Examples are `jax.lax.composite`,
  `lax.custom_root` and functions with `jax.custom_batching.custom_vmap`. The solvers of
  Lineax, Optimistix and Diffrax use primitives of their own. Models with them, such as
  neural differential equations, can be exported now.
- **Sparse matrices of `jax.experimental.sparse` export.** The product with a sparse
  matrix, such as the adjacency matrix of a graph neural network, takes three or four nodes.
- **`jax.debug.print` and `jax.debug.callback` no longer stop an export.** The model
  leaves them out, with a warning.
- **An error explains why Python code cannot be exported.** It appears for
  `jax.pure_callback` and for the checks of `eqx.error_if`. See
  [Calls of Python code](../user_guide/known_limitations.md#calls-of-python-code).
- **`jax.shard_map` accepts an axis that is split between devices,** if the mesh has only
  one device.
- **`jnp.linalg.qr(x, mode="raw")` and `jnp.linalg.slogdet(x, method="qr")` export.**

### Other fixes

- **An export no longer disturbs other threads.** While one thread exported a model, a
  training step in another thread failed with `MLIR translation rule for primitive … not
  found`. Two exports at the same time could damage JAX for the rest of the process. The
  first error also occurred later if a module imported a function of JAX during the export,
  as in `from jax.numpy import sort`. This affected all releases since 0.9.0.
- **An export leaves your classes as they were.** After the export of a model with a
  decorated class that inherits `__call__`, a later change of the base class had no
  effect. A decorated class with a static `__call__` could no longer be called. Flax
  Linen's `Conv` and `MultiHeadAttention` changed in the same way.
- **Intermediate results keep their axis order.** If a convolutional network also
  returned its features, as in `y = nnx.relu(conv1(x)); return y, conv2(y)`, the model
  returned `y` in the layout `NCHW` instead of `NHWC`, without an error. An optimization
  removed the `Transpose` nodes between the convolutions and did not notice that `y` is
  an output. The same happened if a branch of `lax.cond` read a transposed or reshaped
  value. This affected all releases since 0.9.0.
- **Two reshapes in a row keep the second shape.** For an array of the shape `("B", 4)`,
  `x.ravel().reshape(4, -1)` returned an array of the shape `(B, 4)`, without an error. An
  optimization took the shapes `(B, 4)` and `(4, B)` for the same because one size of each is
  unknown. This affected the releases 0.10.1 to 0.21.0, but no arrays of known size.
- **A size of `-1` is refused.** `to_onnx(f, [(-1, 3)])` took -1 for the real size. The
  model divided `x.mean(0)` by -1 and returned an empty array for `x[::-1]`, without an
  error. Use a name such as `"B"` for an axis of unknown size. This affected all releases
  since 0.9.0.
- **An export replaces an earlier file.** With weights of at least 1 MiB, a second export to
  a file in the working directory failed with `External data file exists`. In any other
  folder, it added its weights to the old ones, so `model.onnx.data` grew with every export.
  An export now replaces both files, and it needs less memory because it no longer copies
  the weights. This affected the releases 0.10.2 to 0.21.0.
- **`jnp.stack` accepts arrays of different types.** As in JAX, it converts them to a common
  type. It also refuses `None`, which it left out.
- **`jax.device_put` accepts several arrays.** The solvers `cg`, `gmres` and `bicgstab` of
  `jax.scipy.sparse.linalg` use it and could not be exported.
- **An output can be an input.** With `input_names` and `output_names`, a function that
  returns an input unchanged or an array twice failed to export, for example
  `lambda x: (x, x + 1)`. With `output_names` alone, the input got the name of the output.
  Without names, both had the same name.
- **An unused input in NCHW layout stays in the model.** If the function did not use an
  input listed in `inputs_as_nchw`, the model had one input less, and the export failed
  with `input_names`.
- **Products with a shared sigmoid load at opset 24.** `x * nnx.sigmoid(x)` next to
  `nnx.sigmoid(x) * x` gave two `Swish` nodes with the same name.
- **Installation with JAX 0.12.2.** Flax up to 0.12.12 cannot be imported with
  JAX 0.12.2, which made every export fail. jax2onnx now requires an older
  JAX. Where Flax still cannot be imported, a warning names the cause and the
  fix, and models without Flax can be exported. See
  [Dependencies](dependencies.md#jax-0122-does-not-work-with-flax-01212).
- **`argmax` and `argmin` with a negative axis work under `jax.vmap`.**
  `jax.vmap(lambda x: jnp.argmax(x, axis=-1))` returned the position along
  another axis, in most cases with another shape. Positive axes were correct.
- **Attention with one kind of sequence length gives the results of JAX.** If
  `jax.nn.dot_product_attention` received only `query_seq_lengths` or only
  `key_value_seq_lengths`, the export used the number of heads as the other
  length, and ignored or zeroed positions that JAX uses.
- **`lax.cumlogsumexp` no longer overflows.** Entries above about 88 returned
  `inf` in float32, and entries below about -104 returned `-inf`. The export now
  sums relative to the running maximum in a `Loop`, which matches JAX but runs
  one step per entry.
- **A branch can return a value twice.** If a branch of `lax.cond` or `lax.switch`
  returned the same array as two results, ONNX Runtime filled only one of them. The
  other one contained whatever was in memory, without an error.
- **A transposed matrix times a vector gives the results of JAX.** For
  `jnp.dot(a.T, v)` and `jnp.matmul(a.T, v)`, ONNX Runtime ignored the
  transposition in a session with default options and returned wrong numbers.
  `a.T @ v` was correct. The export now writes a product with a vector as `Einsum`,
  which the runtime computes correctly.
- **Division by a norm gives the results of JAX.** `x / jnp.linalg.norm(x, axis=1)`
  exported as `LpNormalization`. For a square matrix, this node divides each row by
  its own norm, while JAX divides each column by the norm of the row with the same
  number. A zero vector returned 0 instead of NaN, and ONNX Runtime 1.24.1 could
  not load the model at the default opset. The export now uses `ReduceL2` and
  `Div`. The same applies to `x / jnp.sum(jnp.abs(x), axis=1)`.
- **Constants close to 1 and 2 keep their value.** `(x + y) / 2.00001` was
  exported as a division by 2, and `jnp.sum(x ** 2.00001)` as a sum of squares.
  An `alpha` close to 1 in `nnx.elu` and an `epsilon` below 1e-8 in
  `jax.nn.standardize` were ignored.
- **`jnp.log(jnp.sum(jnp.exp(x)))` overflows where JAX does.** It exported as
  `ReduceLogSumExp`, which returns finite numbers instead of infinity. Use
  `jax.nn.logsumexp` for a result that does not overflow.
- **Fourier transforms of real arrays export.** `jnp.fft.fft`, `ifft` and
  `hfft` failed for real input, and so did `irfft` of the result of `rfft`.
  Transforms of several axes work now, for example `fft2`, and so does the
  `jnp.abs` of a spectrum. Inverse transforms in complex128 lost precision for
  lengths that are not a power of two.
  [@yutomi7a](https://github.com/yutomi7a) reported the missing `fft` of real
  input ([#352](https://github.com/enpasos/jax2onnx/issues/352)).
- **Fourier transforms work from opset 17.** Below opset 20, the model did not load.
- **Reversing an axis takes one node.** `jnp.flip` and `x[::-1]` needed seven.
- **Axes that keep their order need no node.** `jnp.transpose(x, (0, 1, 2))` and
  `jnp.moveaxis(x, 1, 1)` wrote a `Transpose`, for example in front of and behind the
  attention of Equinox models under `jax.vmap`.
- **A function can return its argument.** ONNX Runtime could not load a model with an
  `@onnx_function` that returned an argument unchanged, such as a layer that does nothing.
- **Models with 2-bit and microscaling types pass the ONNX 1.24 checker.** They
  now declare the [IR version](dependencies.md#ir-version-of-exported-models)
  that introduced `INT2`, `UINT2`, `FLOAT4E2M1` or `FLOAT8E8M0`. Other models
  keep IR version 10.
- **A scalar combined with a one-element array declares the right shape.** For
  `x + np.ones((1,))` with a scalar `x`, and likewise for `-`, `*`, `/`,
  `jnp.maximum` and `jnp.minimum`, the export declared the shape `()` instead
  of `(1,)`. The values were correct, but `onnx.checker` rejected the model
  with `full_check=True`. [@yutomi7a](https://github.com/yutomi7a) found and
  fixed this ([#351](https://github.com/enpasos/jax2onnx/issues/351)).
- **Errors name your function.** If JAX could not trace a function, for example because of
  `if x.sum() > 0:`, the message named an internal function of jax2onnx and `args[0]`. It
  now names your function with its file and line, and the argument. An `opset` that is no
  integer, such as `"21"`, gets a clear error too. So does `export_mode="web"` with weights
  of more than 2 GB, which do not fit into one ONNX file.
- **An export works while JAX blocks transfers.** Under `jax.transfer_guard("disallow")`,
  programs with constants such as `jnp.arange(8)` failed to export, and `allclose` could
  not evaluate functions with constants.

### Faster start

[@yutomi7a](https://github.com/yutomi7a) reported both points in the
[design notes of jaxodide](https://github.com/yutomi7a/jaxodide)
([#352](https://github.com/enpasos/jax2onnx/issues/352)).

- **The first export starts about eight seconds earlier.** Loading the plugins
  built Equinox test models and compiled small JAX programs. This now happens
  only in the tests, and an export no longer loads the examples. The first
  export of a small function took 1.2 instead of 9.4 seconds of CPU time.
- **Flax, Equinox and dm-pix can be missing.** An export needs only the
  [libraries that the model uses](dependencies.md#exports-without-flax-equinox-or-dm-pix).
  Before, a missing one led to many tracebacks and usually to a failed export.

### Documentation

- **All pages are rewritten.** They are shorter, use the same terms and describe this
  version. The new page [Numerical Accuracy](../user_guide/numerical_accuracy.md)
  explains how far the results of a model can differ from JAX.

## Current version: 0.21.0

This version was shaped by
[@clementpoiret](https://github.com/clementpoiret) and
[@yutomi7a](https://github.com/yutomi7a). The
[release notes](https://github.com/enpasos/jax2onnx/releases/tag/v0.21.0) contain
more details.

### Quantized models

[@clementpoiret](https://github.com/clementpoiret) added the export of
[models quantized with lignax](../user_guide/quantization_qdq.md)
([#341](https://github.com/enpasos/jax2onnx/pull/341)).

- ONNX Runtime can compute the matrix products with integers, also inside loops.
- Weights keep their stored type, from `int2` to 8-bit floating point. A tensor,
  a channel or a block can have its own scale.
- From opset 21, fixed four-bit weights can use the layout that ONNX Runtime needs
  for its fast four-bit product.
  [State inputs](../user_guide/state_inputs.md#fixed-inference-files) must allow
  this explicitly.
- Products that ONNX Runtime would compute incorrectly with integers run in
  `float32`.
- `jnp.einsum` respects `preferred_element_type`.

### Variable dimensions in loops

[@clementpoiret](https://github.com/clementpoiret) fixed how the export follows
variable dimensions through broadcasts and loops
([#335](https://github.com/enpasos/jax2onnx/pull/335),
[#337](https://github.com/enpasos/jax2onnx/pull/337)).

- `jax.vmap` over `lax.scan` or `lax.map` works if the batch size and the number
  of steps differ.
- Arrays can be broadcast to a computed size, for example `2 * x.shape[0]`.
- `jax.vmap` over a depthwise convolution with
  [a different kernel for each example](../user_guide/known_limitations.md#convolution-kernels-that-differ-per-example)
  accepts a variable batch size.
- A name inside a loop no longer collides with a name outside.

### Gradients through loops

[@yutomi7a](https://github.com/yutomi7a) added the export of gradients through
`lax.scan` and `lax.fori_loop`
([#339](https://github.com/enpasos/jax2onnx/pull/339)). `lax.scan` with
`reverse=True` can be exported, too.

### Random numbers

[@yutomi7a](https://github.com/yutomi7a) made samplers with
`prng_mode="threefry"` work from opset 18
([#336](https://github.com/enpasos/jax2onnx/pull/336)). In both
[modes](../user_guide/api.md#random-numbers), keys from `jax.random.key` can be
split, indexed and passed through loops and functions
([#344](https://github.com/enpasos/jax2onnx/pull/344)).

### Examples

[@yutomi7a](https://github.com/yutomi7a) contributed two Hamiltonian Monte Carlo
samplers in plain JAX: a Bayesian logistic regression and a time series model
([#342](https://github.com/enpasos/jax2onnx/pull/342)).

## Past versions

[Past Versions](past_versions.md) lists the changes of all earlier versions.
