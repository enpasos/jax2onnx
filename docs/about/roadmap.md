# Roadmap

## Planned

### Towards jax2onnx 1.0.0

Our goal for 1.0.0 is to make ONNX export a dependable part of deploying
JAX models. Users should be able to verify a model on their target runtime,
inspect how it works and upgrade without surprises.

#### What users should be able to rely on

* **Faithful inference.** Preserve the model's handling of state, precision
  and randomness. If an export would change that behavior, identify the
  operation, explain the difference and require an explicit choice to proceed.
* **Reproducible results.** For each release, export representative JAX,
  Flax and Equinox models from the installed package. Report which models
  pass ONNX validation, run on each target and [match JAX](../user_guide/validation.md)
  within stated tolerances. Publish the tested versions, opsets, dtypes
  and shapes so users can repeat the checks.
* **Readable models in Netron.** Preserve names for variables, parameters
  and [functions](../user_guide/onnx_functions.md) through conversion and
  optimization. Let users supply names that JAX tracing loses. Give
  unnamed values meaningful, unique names within each scope.
* **Inference in the browser.** Make [WebAssembly validation](../user_guide/browser_wasm.md)
  available from the installed package. Test ONNX Runtime Web in real
  browsers on every release. Compare results with JAX at different input
  sizes and document browser-specific operator, dtype and memory limits.
* **Predictable upgrades.** State which parts of the [Python API](../user_guide/api.md)
  and the exported model's inputs and outputs stay compatible across 1.x
  releases. Test those guarantees and provide migration guidance before
  breaking changes.

#### How we build the converter

* **Use the public ONNX IR API consistently.** Build and transform graphs
  through the [typed APIs of `onnx-ir`](../developer_guide/advanced_topics/onnx_ir_builder.md).
  Preserve value ownership, names, metadata and function signatures across
  rewrites. Isolate and test version-specific workarounds.
* **Make types useful to users and contributors.** Ship type information
  with the package and check examples against the installed release. Editors
  and type checkers should infer the return type of `to_onnx` from its
  arguments. Use [precise types](../developer_guide/advanced_topics/onnx_ir_typing_how_to.md)
  in the converter and plugins and document where `Any` is necessary.

### **jax2onnx 1.0.0** (in development)

#### Before you upgrade

[Migrating to 1.0](migration.md) shows what to change in your code.

* **Training mode is no longer exported as inference.** BatchNorm and Dropout
  layers in training mode compute what they compute in JAX. If a Flax NNX model
  would lose a state update or a random draw, `to_onnx` raises
  `UnfaithfulExportError`. Call `model.eval()` first, or
  [pass the state](../user_guide/faithful_inference.md#state-that-changes)
  through the model.
* **Random numbers follow the key by default.** `prng_mode` is now `"threefry"`.
  Use `prng_mode="onnx"` for the ONNX random operators, which ignore the key.
* **Outputs have new default names.** They are `out_0`, `out_1`, …, or the keys of
  a returned dictionary. Nodes and weights carry the names of the model. Set
  `output_names` if your code depends on output names.
* **ONNX functions appear where they were lost.** A model can contain more
  functions than before. See [below](#functions).

#### Faithful inference

* **State and modes.** `UnfaithfulExportError` names the operation, explains the
  difference and lists the ways to proceed. Before, masks, call-time flags and the
  `axis` of some layers were silently ignored.
* **Random numbers match JAX.** This covers Dropout masks and the distributions of
  `jax.random`. `truncated_normal` and `rng_bit_generator` returned zeros,
  `fold_in` returned the key unchanged, and `bernoulli` was inverted.
* **Active dropout stays active.** ONNX Runtime 1.25 to 1.32 removes an ONNX
  `Dropout` node in training mode. The export no longer relies on it.
* **Flax transformations keep their variables.** Models can use `nnx.jit`,
  `nnx.remat`, `nnx.scan`, `nnx.vmap` and `nnx.cond` inside, and also `nnx.RNN`,
  `sow` and `perturb`.
* **Constants of the program are computed by JAX.** Code inside
  `jax.ensure_compile_time_eval()` runs the original JAX functions.
* **An export leaves JAX as it was.** After the first export, `jnp.cumsum(x, 0)`
  raised a `TypeError` for the rest of the process.

#### Numbers, dtypes and shapes

* **Numbers adopt the dtype of the arrays they meet.** For a float16 `x`,
  `x * jnp.full((2,), 2.0)` was computed and returned in float32. The same happened
  for bfloat16, and with x64 enabled for float32.
* **Layers calculate in the type that Flax or Equinox choose.** If the parameters of
  a layer had another type than its input, some layers rounded the parameters to the
  type of the input and returned that type. This affected `linen.DenseGeneral`,
  `LayerNorm`, and `Linear` and `MultiheadAttention` in Equinox.
* **Indexing outside an array follows JAX.** This covers clipping and filling,
  negative positions, `dynamic_slice`, `dynamic_update_slice` and `x.at[...]`.
  `x.at[...].apply(f)` wrote zeros.
* **`lax.gather` accepts every layout.** `jnp.searchsorted`, `jnp.interp` and
  `jnp.digitize` in a jitted function under `jax.vmap` failed for this reason.
* **Special functions agree with JAX.** `gammainc`, `betainc`, `erf_inv`,
  `digamma`, `lgamma`, `zeta`, `tan` and others were inaccurate or wrong for part of
  their range.
* **More types load and compute correctly.** This covers float64 and integer
  convolutions and pools, float64 activations, float16 attention, small integers
  and booleans, and the largest and smallest of int64 values on ONNX Runtime
  before 1.32.
* **Fourier transforms** work from opset 17. They needed opset 20.
* **Complex numbers.** Structural and elementwise operations, control flow,
  Fourier transforms and linear algebra accept them.
* **Symbolic sizes** work in random numbers, `arange`, transforms, pooling and more
  kinds of indexing.
* **Invalid models are refused.** Every node is checked against the operator
  schemas of the target opset. The error explains what is missing.
* **An internal error stops the export.** If a graph optimization failed, the
  half-changed model was returned with a warning in the log.
* **Branches can return a value twice.** If a branch of `lax.cond` or `lax.switch`
  returned the same array as two results, ONNX Runtime filled only one of them. The
  other one contained whatever was in memory, without an error.
* **Loops keep every known size.** The export replaced the length of `lax.scan` by an
  unknown one. A loop that runs no step then returned an array with the wrong shape.
  This affected `lax.scan(f, x[0], x[1:])` with a single element.
* **`lax.linalg.tridiagonal_solve`, `hessenberg` and `tridiagonal`** accept batches
  and every size. `tridiagonal_solve` exchanges rows, so zeros on the diagonal no
  longer give infinite or inaccurate results.
* **Derivatives inside the model match JAX.** The export of `jax.grad` failed for
  max pooling, `jnp.reshape(x, (n, -1))`, the parameters of a dense layer, and
  branches. The derivative of `jnp.power(x, 2.0)` in `jax.vmap` and second
  derivatives of `jnp.prod` could be wrong.
* **`jax.grad` and `jax.vmap` reach into `jax.jit`, `lax.scan`, `lax.cond` and
  `jax.checkpoint`.** Before, most Flax layers failed there with "Batching rule not
  implemented" or "Differentiation rule not implemented".
* **`nnx.Einsum`** accepts a bias on any axis and computes in its `dtype`.
* **Empty arrays.** On ONNX Runtime 1.24, `jnp.all` of an empty array was false.
* **Products of arrays with different types.** `a @ b` with a float and an integer
  array, or with a complex and a real one, gave a model that does not load.
* **Products with a prescribed precision,** such as `precision="F16_F16_F32"`, export.
  The gradient of attention in float16 needs them.
* **`jnp.einsum` accepts every form of JAX.** This includes equations without `->`,
  such as `"ij,j"`, and a given order of contractions.
* **`jnp.linalg.eigvals` of a 2 × 2 matrix** lost the imaginary part if a real matrix
  has complex eigenvalues.
* **Norms of images load.** `jnp.linalg.norm(x, axis=(1, 2), keepdims=True)` of an
  array with four axes gave a file that ONNX Runtime cannot load. Norms now export as
  one `ReduceL2` or `ReduceL1`.
* **`jax.nn.silu` loads from opset 25.** The export used `Swish`, which ONNX Runtime
  accepts in opset 24 only.
* **Dense and normalization layers accept a single vector.** `nnx.Linear`,
  `nnx.LoRALinear`, `linen.Dense` and `BatchNorm` gave models that did not load.

#### Functions

A call of an [`@onnx_function`](../user_guide/onnx_functions.md) is now recorded
when it happens. It computes what JAX computes at that moment.

* **Changed weights take effect.** If a program changed weights, attributes or
  globals between two calls, both calls used the same values, without an error.
* **Every reference works.** A function imported by name, stored in a table or
  wrapped in `functools.partial` lost its ONNX function. A decorated lambda, local
  function or method made every later export in the process fail.
* **Arguments and results can be any pytree.** Functions can return several
  arrays, take dictionaries, `None` and strings, and have no result at all.
* **`jax.vmap`, `jax.grad`, `jax.jvp` and `jax.checkpoint` work.** A mapped
  function stays a function. A derivative is part of the calling graph.
* **State passes through functions.** `nnx.split` and `nnx.merge` work with
  decorated modules that contain BatchNorm, Dropout or a cache. A decorated module
  can read [declared state](../user_guide/state_inputs.md) from itself.

#### Readable models

* **[Names come from the model](../user_guide/readable_models.md).** Weights, nodes
  and functions are named after modules, attributes, dictionary keys,
  `jax.named_scope` and `checkpoint_name`. They are unique in each graph.
* **Inputs and outputs can be pytrees.** Every array gets a name such as
  `state.norm.mean`.
* **Simpler graphs.** Unused nodes, needless casts and transposes are gone. Reading
  `x[:, positions]` is one `Gather` without a `Transpose`. With a symbolic batch
  size, `x[-1]`, `x[1:-1]` and `reshape` no longer calculate sizes at run time.
  Elementwise operators broadcast their inputs without an `Expand`. If the
  predicate of `lax.cond` is known at export, the graph contains only that branch.
* **Repeatable exports.** Exporting a model twice gives the same graph.
* **Errors name the source line** of the operation that cannot be exported.

#### Predictable upgrades

* **[Compatibility](compatibility.md)** states what stays the same in all 1.x
  releases: the Python interface, and the inputs and outputs of an exported model.

#### Types

* **Editors and type checkers know the public interface.** The package ships its
  type information. The return type of `to_onnx` follows from `return_mode`, and
  `@onnx_function` keeps the type of a function or class.
* **`output_path` without `return_mode="file"` gives a warning.** No file is
  written in this case.

#### Validation

* **`python -m jax2onnx.validation`** checks an installation without a checkout. The
  [results of each release](validation_results.md) are part of the documentation.
* **The examples in the docstrings of JAX** are exported every night. With JAX
  0.12.1, 1,573 of 1,601 examples give the results of JAX. The others need, for
  example, a Python callback or the Schur form of a matrix.
* **More browsers.** `allclose` can run a model in Node.js, Chromium, Firefox and
  WebKit. Before, this needed a checkout and supported Node.js and Chromium.
* **`allclose(..., runtime=..., optimize=...)`** compares with ONNX Runtime Web, or
  with the graph optimizations of the runtime turned on.

## Upcoming Version

### **jax2onnx 0.22.0**

#### Linear algebra for matrices of any size

[@yutomi7a](https://github.com/yutomi7a) described these gaps in the
[design notes of jaxodide](https://github.com/yutomi7a/jaxodide)
([#352](https://github.com/enpasos/jax2onnx/issues/352)).

* **`jnp.linalg.inv`, `solve` and `slogdet` export for every static size.** They
  failed above 2 × 2. Functions built on them now work too, for example
  `jnp.linalg.tensorinv` and `jax.scipy.stats.multivariate_normal.logpdf`.
* **So do `jnp.linalg.svd`, `svdvals`, `eigh`, `eigvalsh` and `qr`.** Before,
  `eigh` stopped at 2 × 2, `svd` returned vectors only for 1 × 1, `svdvals` needed
  a side of at most 2, and `qr` did not accept batches. `jnp.linalg.pinv`,
  `lstsq`, `matrix_rank` and `cond` export too. Singular vectors and eigenvectors
  can have
  [other signs than in JAX](../user_guide/known_limitations.md#linear-algebra).
* **The graph no longer grows with the matrix.** All of these functions work in a
  `Loop`. A 20 × 20 Cholesky factorization had 9,426 nodes. It now has 61, like
  one of any other size. They accept several batch axes and symbolic batch sizes.
* **`jnp.linalg.cholesky` returns only NaN for a matrix that is not positive
  definite,** as JAX does. Some entries were numbers before.
* **`lax.switch` with more than two branches and `lax.platform_dependent`
  export.** Both failed. The export takes the branch for CPUs, or else the
  default branch.

#### Integer shifts

[@yutomi7a](https://github.com/yutomi7a) fixed the export of logical shifts on
signed integers ([#346](https://github.com/enpasos/jax2onnx/pull/346)).

* **`lax.shift_left` and `lax.shift_right_logical` on signed integers.**
  The export had emitted `BitShift` on signed types, which ONNX allows only
  for unsigned types, so ONNX Runtime refused to load the model with
  `INVALID_GRAPH`. The operands are now reinterpreted as the unsigned type
  of the same width and the result is cast back. Negative shift amounts and
  amounts of at least the bit width give zero, as in JAX. 16-bit shifts in
  both directions, including `lax.shift_left` on uint16, use uint32 so that
  they load on ONNX Runtime 1.31.
* **Arithmetic right shifts match JAX for every amount and type.**
  `lax.shift_right_arithmetic` and `jnp.right_shift` returned the operand
  unchanged for negative amounts. They now fill with the sign bit, as JAX
  does. On unsigned types, `lax.shift_right_arithmetic` filled with zeros
  instead of copies of the top bit. The graph is also smaller.
* **16-bit `jnp` and arithmetic shifts load.** `lax.shift_right_arithmetic` and
  `jnp.right_shift` on int16 failed to load on every ONNX Runtime version up to
  1.32. `jnp.left_shift` on both 16-bit types, and right shifts on uint16,
  failed on versions before 1.32.

#### Integer arithmetic

[@yutomi7a](https://github.com/yutomi7a) found these gaps while comparing
[jaxodide](https://github.com/yutomi7a/jaxodide) with jax2onnx
([#352](https://github.com/enpasos/jax2onnx/issues/352)).

* **Integer division gives JAX's result for every divisor.** A zero divisor
  made ONNX Runtime report an error. The smallest integer divided by -1 ended
  the whole process on x86 CPUs. This affected `lax.div`, `lax.rem`,
  `jnp.floor_divide`, `jnp.remainder`, `jnp.divmod` and `jnp.fmod`. A constant
  divisor other than 0 and -1 still exports as a single `Div`.
* **Integer products wrap around.** `jnp.prod` and `lax.reduce_prod` stopped at
  the largest or smallest value of the type, and did not load for uint32 and
  uint64.
* **More types load.** ONNX Runtime has no kernels for some operators on 16-bit,
  unsigned or boolean data. Models with `lax.select`, `jnp.where`, `lax.max`,
  `lax.sort`, `lax.cumsum`, `jnp.argmax` or `jax.random.permutation` could
  therefore fail to load. The export now runs such an operator in a wider type
  and casts the result back. Sorting uint64 is
  [still not possible](dependencies.md#onnx-runtime-kernel-gaps).

#### Other fixes

* **Installation with JAX 0.12.2.** Flax up to 0.12.12 cannot be imported with
  JAX 0.12.2, which made every export fail. jax2onnx now requires an older
  JAX. Where Flax still cannot be imported, a warning names the cause and the
  fix, and models without Flax can be exported. See
  [Dependencies](dependencies.md#jax-0122-does-not-work-with-flax-01212).
* **`lax.cumlogsumexp` no longer overflows.** Entries above about 88 returned
  `inf` in float32, and entries below about -104 returned `-inf`. The export now
  sums relative to the running maximum in a `Loop`, which matches JAX but runs
  one step per entry.
* **A transposed matrix times a vector gives the results of JAX.** For
  `jnp.dot(a.T, v)` and `jnp.matmul(a.T, v)`, ONNX Runtime ignored the
  transposition in a session with default options and returned wrong numbers.
  `a.T @ v` was correct. The export now writes a product with a vector as `Einsum`,
  which the runtime computes correctly.
* **`argmax` and `argmin` with a negative axis work under `jax.vmap`.**
  `jax.vmap(lambda x: jnp.argmax(x, axis=-1))` returned the position along
  another axis, in most cases with another shape. Positive axes were correct.
* **Attention with one kind of sequence length gives the results of JAX.** If
  `jax.nn.dot_product_attention` received only `query_seq_lengths` or only
  `key_value_seq_lengths`, the export used the number of heads as the other
  length, and ignored or zeroed positions that JAX uses.
* **Batched attention with one mask for the whole batch loads.** `jax.vmap` over
  attention with a mask or bias whose batch axis has size 1 exported a file that
  ONNX Runtime rejected.
* **`jnp.nextafter`, `jnp.spacing` and `jnp.frexp` are exact.** Close to a power
  of two they could return another number, for example a mantissa of 1.0 instead
  of 0.5. `jnp.nextafter` also failed for arguments of different shapes.
* **`jnp.interp` handles every table of NumPy.** A position that occurs twice at
  the end of the table, as in a step function, returned NaN, and so did tables
  with infinite positions or values. `left` and `right` now export as two `Where`
  nodes.
* **Counting exports as `ReduceSum`.** `jnp.sum(mask)` and `jnp.count_nonzero`
  took three nodes per axis, among them a `CumSum`.
* **`jnp.nancumprod` needs memory for its result only.** It built a square matrix
  over the axis, and failed for 8-bit and 16-bit integers.
* **Sorting works along an axis of symbolic size.** This includes `jnp.sort`,
  `jnp.argsort`, `jnp.median` and `jnp.quantile` over a batch whose size is not
  known at export. The table of `jnp.searchsorted` and the bins of
  `jnp.digitize` can have a symbolic length too.
* **More arguments export.** The parameter of `elu`, `celu` and `leaky_relu` can
  be an array, for example a learned slope. `jax.nn.softmax` takes several axes,
  and `jnp.sort` takes `axis=None`. `eqx.nn.Linear` with `"scalar"` as input or
  output size exports with the right shape.
* **Division by a norm gives the results of JAX.** `x / jnp.linalg.norm(x, axis=1)`
  exported as `LpNormalization`. For a square matrix, this node divides each row by
  its own norm, while JAX divides each column by the norm of the row with the same
  number. A zero vector returned 0 instead of NaN, and ONNX Runtime 1.24.1 could
  not load the model at the default opset. The export now uses `ReduceL2` and
  `Div`. The same applies to `x / jnp.sum(jnp.abs(x), axis=1)`.
* **Constants close to 1 and 2 keep their value.** `(x + y) / 2.00001` was
  exported as a division by 2, and `jnp.sum(x ** 2.00001)` as a sum of squares.
  An `alpha` close to 1 in `nnx.elu` and an `epsilon` below 1e-8 in
  `jax.nn.standardize` were ignored.
* **`jnp.log(jnp.sum(jnp.exp(x)))` overflows where JAX does.** It exported as
  `ReduceLogSumExp`, which returns finite numbers instead of infinity. Use
  `jax.nn.logsumexp` for a result that does not overflow.
* **Fourier transforms of real arrays export.** `jnp.fft.fft`, `ifft` and
  `hfft` failed for real input, and so did `irfft` of the result of `rfft`.
  Transforms of several axes work now, for example `fft2`, and so does the
  `jnp.abs` of a spectrum. Inverse transforms in complex128 lost precision for
  lengths that are not a power of two.
  [@yutomi7a](https://github.com/yutomi7a) reported the missing `fft` of real
  input ([#352](https://github.com/enpasos/jax2onnx/issues/352)).
* **Models with 2-bit and microscaling types pass the ONNX 1.24 checker.** They
  now declare the [IR version](dependencies.md#ir-version-of-exported-models)
  that introduced `INT2`, `UINT2`, `FLOAT4E2M1` or `FLOAT8E8M0`. Other models
  keep IR version 10.
* **A scalar combined with a one-element array declares the right shape.** For
  `x + np.ones((1,))` with a scalar `x`, and likewise for `-`, `*`, `/`,
  `jnp.maximum` and `jnp.minimum`, the export declared the shape `()` instead
  of `(1,)`. The values were correct, but `onnx.checker` rejected the model
  with `full_check=True`. [@yutomi7a](https://github.com/yutomi7a) found and
  fixed this ([#351](https://github.com/enpasos/jax2onnx/issues/351)).

#### Faster start

[@yutomi7a](https://github.com/yutomi7a) reported both points in the
[design notes of jaxodide](https://github.com/yutomi7a/jaxodide)
([#352](https://github.com/enpasos/jax2onnx/issues/352)).

* **The first export starts about eight seconds earlier.** Loading the plugins
  built Equinox test models and compiled small JAX programs. This now happens
  only in the tests, and an export no longer loads the examples. The first
  export of a small function took 1.2 instead of 9.4 seconds of CPU time.
* **Flax, Equinox and dm-pix can be missing.** An export needs only the
  [libraries that the model uses](dependencies.md#exports-without-flax-equinox-or-dm-pix).
  Before, a missing one led to many tracebacks and usually to a failed export.

## Current Version

### **jax2onnx 0.21.0**

Special thanks to **[@clementpoiret](https://github.com/clementpoiret)** and
**[@yutomi7a](https://github.com/yutomi7a)** for shaping this release.

#### Quantized models as Q/DQ graphs

[@clementpoiret](https://github.com/clementpoiret) added Q/DQ export for
models quantized with lignax ([#341](https://github.com/enpasos/jax2onnx/pull/341)).
The exported graph uses `QuantizeLinear` and `DequantizeLinear` nodes so
ONNX Runtime can run eligible matrix products on integer kernels.

* **Weight formats and scales.** Weights keep their integer or low-precision
  float type in the file, from INT2 to FP8, with one scale per tensor,
  channel or block. See [Quantized Models](../user_guide/quantization_qdq.md)
  and [discussion #324](https://github.com/enpasos/jax2onnx/discussions/324).
* **Fixed four-bit dense products.** From opset 21, the exporter can store
  INT4 and UINT4 dense weights in input-by-output order, with blocked scales
  and zero points in the matching layout. It can place a single-use weight
  inside its consuming loop body. For named state, opt in with
  [`StateInput(..., overridable=False, allow_layout_change=True)`](../user_guide/state_inputs.md#fixed-inference-files).
  Check [session accuracy](../user_guide/quantization_qdq.md#compare-with-jax)
  when the target runtime selects `MatMulNBits`.
* **Matrix products keep a form that ONNX Runtime can fuse.** `lax.dot_general`
  no longer adds an unused zero bias to `Gemm` from opset 11. A matrix applied
  to the last axis of a higher-rank array, such as `x @ kernel` with
  `(batch, time, features)` inputs, exports as `MatMul` instead of `Einsum`,
  and so do batched products with several free axes and every `jnp.einsum`
  that is a matrix product, such as the attention products
  `"bhqd,bhkd->bhqk"` and `"bhqk,bhkd->bhqd"`. Under `jax.vmap`, an operand
  without the mapped axis is no longer expanded to the batch size, so a
  product with a shared table, such as relative position logits
  `"hncd,phd->hncp"`, is a `MatMul` too, whichever operand carries the mapped
  axes. `eqx.nn.Linear` and Flax
  `nnx.Linear` add their bias separately when their kernel is quantized.
* **`jnp.einsum` computes in its `preferred_element_type`.** Outside
  `jax.vmap`, the export ignored the argument and returned the type of the
  operands. An einsum that requests another type is now decomposed as in JAX,
  so its products reach `lax.dot_general` with that type: INT8 operands
  accumulate in INT32 through `MatMulInteger`, and FP16 operands are widened
  before an FP32 product.
* **Quantized activations stay next to the operator that uses them.** A new
  optimizer pass applies `Transpose`, `Reshape`, `Squeeze`, `Unsqueeze`,
  `Slice` and `Gather` before a `QuantizeLinear` → `DequantizeLinear` pair
  instead of after it, in `Loop` bodies too. ONNX Runtime then finds its
  integer kernels in a default session, and INT8 models no longer hit the load
  failure of ONNX Runtime 1.27 to 1.32 at opset 21 and later. A pair that
  several operators read stays in place and the layout result is quantized
  again, so the convolution that produced the values keeps `QLinearConv`.
  A convolution result that reaches its `QuantizeLinear` through layout
  operators, as under `jax.vmap`, is quantized before them for the same
  reason.
* **Loop bodies compute on integers.** An activation that is quantized before
  `lax.map` or `lax.scan` is quantized again inside the body, which returns the
  same values. Chunked attention with quantized queries, keys and values then
  runs on integer kernels. A quantized weight that the body closes over enters
  the loop as its integer codes, so layers of a model that is mapped over its
  inputs run on integer kernels too. This also holds for a loop inside a loop
  body, such as chunked attention in a model that is mapped over its inputs.
* **Kernels that ONNX Runtime would fuse wrongly compute in FP32.** ONNX
  Runtime 1.24 to 1.32 fuses INT8 and UINT8 products into integer kernels that
  expect one scale per output feature, without checking where the scales lie.
  A kernel with one scale per input feature, such as a Flax `nnx.Linear` kernel
  quantized as stored, would return wrong values or fail at run time, and so
  would INT8 block scales and a left operand with several scales. Such an
  operand is dequantized as offsets times scales, which the runtime does not
  fuse. See [Export a Quantized Layer](../user_guide/quantization_qdq.md#export-a-quantized-layer)
  for the integer form of a Flax kernel.
* **Four-bit and two-bit arrays in loop bodies.** ONNX Runtime has no `Loop`
  kernel for INT4, UINT4, INT2 or UINT2 state, so a model whose `lax.map` or
  `lax.scan` body read such an array, such as a `jnp.int4` constant or a lignax
  kernel that the body dequantizes, failed to load. The array now enters the
  loop as INT8 or UINT8 and is cast back in the body.

#### Keep symbolic batch sizes in loops and broadcasts

[@clementpoiret](https://github.com/clementpoiret) fixed how the exporter
tracks symbolic batch sizes across broadcasts and scans
([#335](https://github.com/enpasos/jax2onnx/pull/335)).

* **Batch size and loop length are independent.** When `jax.vmap` wraps a
  `lax.scan` or `lax.map` whose body scatters into an array, the exporter
  now preserves the symbolic batch size. It used to substitute the scan
  length, so ONNX Runtime failed when the two differed. `lax.pad`, `lax.rem`
  and `lax.clamp` also export with a symbolic batch size.
* **Depthwise kernels that differ per example keep a symbolic batch size.**
  `jax.vmap` over `lax.conv_general_dilated` with a mapped kernel folds the
  batch into the group count, which ONNX `Conv` fixes in an attribute. The
  export failed on a symbolic batch size; it now adds one `Slice` of the padded
  input per kernel position. See
  [Known limitations](../user_guide/known_limitations.md#convolution-kernels-that-differ-per-example).
* **Each scan names its own length.** The stacked outputs of two scans no
  longer share one dimension name, which declared their lengths equal. A
  scan over an axis of symbolic size keeps that symbol, such as `B`, in its
  output shape.
* **A scatter in a loop body leaves the loop state alone.** For `lax.scan`
  without `xs` and for `lax.fori_loop`, the export assumed that the carried
  state has as many rows as the scatter's updates. A state with a different
  or symbolic number of rows now keeps its shape. See
  [#337](https://github.com/enpasos/jax2onnx/pull/337).
* **Broadcast to a size computed from a symbol.** Targets such as
  `jnp.zeros((2 * x.shape[0], 3))` or `x.shape[0] + 1` now export, including
  inside loop bodies and `@onnx_function`.
* **Loop bodies and their parent no longer share value names.** Each graph
  numbered its unnamed values on its own, so a dynamic `Reshape` in a scanned
  layer and one in the surrounding model could both produce a `val_<n>` with
  the same number. ONNX Runtime rejected such a model as not being in SSA
  form. Body values are now renamed when an enclosing graph uses their name.
* **Loop bodies no longer keep unused constants.** Lowerings left scalar
  initializers that nothing reads in `Loop` and `If` bodies, and ONNX Runtime
  logged a warning for each one when it loaded the model. They are now
  removed, as they already were from the main graph.

#### Export gradients through loops

[@yutomi7a](https://github.com/yutomi7a) made it possible to export
gradients through both `lax.scan` and `lax.fori_loop`
([#339](https://github.com/enpasos/jax2onnx/pull/339)).

* **`lax.scan(..., reverse=True)` exports.** It becomes a forward ONNX
  `Loop` whose step `k` reads `xs[T - 1 - k]`. The stacked outputs are then
  reversed, so a symbolic scan length such as `B` is kept. The export had
  raised `NotImplementedError`. JAX emits a reverse scan for the gradient
  of every `lax.scan`, so a function that calls `jax.grad` or `jax.vjp`
  through a scan now exports too.
* **`jax.grad`, `jax.jvp` and `jax.hessian` through `lax.fori_loop`.** These
  had raised `Differentiation rule for 'lax.fori_loop' not implemented`.
  When it is differentiated, the loop is now traced as a `lax.scan` that
  carries the loop index. The gradient becomes two `Loop`s. The first
  stacks each step's residuals. The second runs backwards through them and
  accumulates the gradients of values the loop body closes over. The body
  can use integer and boolean arrays, such as masks, index arrays and
  counters. A loop that is not differentiated exports as before.

#### Key-faithful samplers at the default opset

[@yutomi7a](https://github.com/yutomi7a) made it possible to export
Threefry samplers such as `uniform` and `normal` from opset 18,
including the default opset 23
([#336](https://github.com/enpasos/jax2onnx/pull/336)).

* **Threefry samplers no longer need opset 26.** With
  `prng_mode="threefry"`, samplers that build floats from random bits, such
  as `uniform`, `normal`, `truncated_normal`, `bernoulli` and `categorical`,
  now run on the minimum supported ONNX and ONNX Runtime versions.
  The samples are the same as with `BitCast` at opset 26. In the default
  mode, `jax.random.uniform` exports from opset 18 as well.
* **Integer-to-float `lax.bitcast_convert_type` below opset 26.** A 16-, 32-
  or 64-bit integer is reinterpreted as a float of the same width without
  `BitCast`. Finite values, subnormals, signed zeros and infinities are
  bit-exact; a NaN stays a NaN but loses its payload and sign. Below opset 18
  the export raises `NotImplementedError`, and float-to-integer
  reinterpretation still needs opset 26. See
  [Bit Reinterpretation below Opset 26](../user_guide/known_limitations.md#bit-reinterpretation-below-opset-26).

#### Typed keys in both PRNG modes

[@yutomi7a](https://github.com/yutomi7a) introduced the `uint32`
representation of typed keys for Threefry in
[#331](https://github.com/enpasos/jax2onnx/pull/331). This release extends
that approach to the default `onnx` mode and to `@onnx_function`
([#344](https://github.com/enpasos/jax2onnx/pull/344)).

* **Split keys export in the default mode.** With the default
  `prng_mode="onnx"`, a function that unpacked or indexed the keys from
  `jax.random.split`, carried keys through `lax.scan`, `lax.fori_loop` or
  `lax.cond`, or captured a typed key raised `TypeError: Aval missing dtype`.
  Typed keys now travel as their `uint32` key data in both modes, as they
  already did with `prng_mode="threefry"`. Keys of the `rbg` generator keep
  all four words.
* **Typed keys in `@onnx_function`s.** In both modes, a function body can
  now split and index typed keys, and a function can return a key. With
  `prng_mode="threefry"`, passing a typed key to an `@onnx_function` had
  raised `TypeError`. See
  [Key-faithful random numbers](../user_guide/known_limitations.md#key-faithful-random-numbers).

#### Example: Hamiltonian Monte Carlo

[@yutomi7a](https://github.com/yutomi7a) contributed two Hamiltonian Monte
Carlo samplers written in plain JAX to `examples.mcmc`
([#342](https://github.com/enpasos/jax2onnx/pull/342)).

* **Bayesian logistic regression.** The sampler uses `jax.grad` inside a
  `lax.fori_loop` leapfrog integrator, a `lax.cond` accept step and a
  `lax.scan` over the chain. With
  `prng_mode="threefry"` at the default opset 23, ONNX Runtime makes the
  same accept decisions as JAX from the same key, and the samples agree up
  to float32 rounding.
* **AR(1) time series.** This model accumulates its likelihood with
  `lax.scan`. Its leapfrog gradient therefore exports a reverse scan
  inside the `fori_loop`.

## Past Versions

See [Past Versions](past_versions.md) for the full release archive.
