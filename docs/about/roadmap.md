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

## Upcoming Version

### **jax2onnx 0.20.1**

#### Quantized models as Q/DQ graphs

* **Fixed four-bit dense products.** From opset 21, the exporter can store
  INT4 and UINT4 dense weights in input-by-output order, with blocked scales
  and zero points in the matching layout. It can place a single-use weight
  inside its consuming loop body. For named state, opt in with
  [`StateInput(..., overridable=False, allow_layout_change=True)`](../user_guide/state_inputs.md#fixed-inference-files).
  Check [session accuracy](../user_guide/quantization_qdq.md#compare-with-jax)
  when the target runtime selects `MatMulNBits`.
* **Models quantized with lignax export as `QuantizeLinear` and
  `DequantizeLinear`.** Weights keep their integer or low-precision float type
  in the file, from INT2 to FP8, with one scale per tensor, channel or block.
  ONNX Runtime can then run the matrix products in integer kernels. See
  [Quantized Models](../user_guide/quantization_qdq.md) and
  [#324](https://github.com/enpasos/jax2onnx/discussions/324). Thanks to
  [@clementpoiret](https://github.com/clementpoiret) for
  [#341](https://github.com/enpasos/jax2onnx/pull/341).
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

* **Batch size and loop length are independent.** When `jax.vmap` wraps a
  `lax.scan` or `lax.map` whose body scatters into an array, a symbolic
  batch size is now kept. The export had replaced it with the scan length,
  so ONNX Runtime failed when the two differed. `lax.pad`, `lax.rem` and
  `lax.clamp` also export with a symbolic batch size. Thanks to
  [@clementpoiret](https://github.com/clementpoiret) for
  [#335](https://github.com/enpasos/jax2onnx/pull/335).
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
  counters. A loop that is not differentiated exports as before. Thanks to
  [@yutomi7a](https://github.com/yutomi7a) for
  [#339](https://github.com/enpasos/jax2onnx/pull/339).

#### Key-faithful samplers at the default opset

* **Threefry samplers no longer need opset 26.** With
  `prng_mode="threefry"`, samplers that build floats from random bits, such
  as `uniform`, `normal`, `truncated_normal`, `bernoulli` and `categorical`,
  now export from opset 18. That includes the default opset 23 and the
  minimum supported ONNX and ONNX Runtime versions, which cannot use opset
  26. The samples are the same as with `BitCast` at opset 26. In the default
  mode, `jax.random.uniform` exports from opset 18 as well. Thanks to
  [@yutomi7a](https://github.com/yutomi7a) for
  [#336](https://github.com/enpasos/jax2onnx/pull/336).
* **Integer-to-float `lax.bitcast_convert_type` below opset 26.** A 16-, 32-
  or 64-bit integer is reinterpreted as a float of the same width without
  `BitCast`. Finite values, subnormals, signed zeros and infinities are
  bit-exact; a NaN stays a NaN but loses its payload and sign. Below opset 18
  the export raises `NotImplementedError`, and float-to-integer
  reinterpretation still needs opset 26. See
  [Bit Reinterpretation below Opset 26](../user_guide/known_limitations.md#bit-reinterpretation-below-opset-26).

#### Typed keys in both PRNG modes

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

* **A sampler that follows the key.** The new `examples.mcmc` example runs
  Hamiltonian Monte Carlo for a Bayesian logistic regression in plain JAX:
  `jax.grad` inside a `lax.fori_loop` leapfrog integrator, a `lax.cond`
  accept step and a `lax.scan` over the chain. With
  `prng_mode="threefry"` at the default opset 23, ONNX Runtime makes the
  same accept decisions as JAX from the same key, and the samples agree up
  to float32 rounding.
* **A likelihood written as a loop.** A second model in the example, an
  AR(1) time series, accumulates its likelihood with `lax.scan`. Its
  leapfrog gradient therefore exports a reverse scan inside the
  `fori_loop`, which relies on the loop gradients above. Thanks to
  [@yutomi7a](https://github.com/yutomi7a) for
  [#342](https://github.com/enpasos/jax2onnx/pull/342).

## Current Version

### **jax2onnx 0.20.0**

#### Preserve signed zeros and external tensor metadata

* **`onnx-ir>=1.2.0` is now required.** The optimizer keeps operations
  with `+0.0` and `-0.0` attributes distinct. Saving an IR model with
  `onnx_ir.save` also preserves [state metadata in external tensors](../user_guide/state_inputs.md#saving-an-ir-model).
  See [why the minimum changed](dependencies.md#why-jax2onnx-requires-onnx-ir-120).
* When a model takes the reciprocals of two `jax.nn.leaky_relu` outputs
  with slopes of `+0.0` and `-0.0`, ONNX Runtime now returns `-inf` and
  `+inf` for finite negative inputs, matching JAX.

#### Reproduce JAX random draws from a key

Use `to_onnx(..., prng_mode="threefry")` when an exported model should
produce the same random bits as JAX for a given key. The default remains
`"onnx"`, whose `Random*` operators ignore the key. Thanks to
[@yutomi7a](https://github.com/yutomi7a) for
[#331](https://github.com/enpasos/jax2onnx/pull/331), which addressed
[issue #11](https://github.com/enpasos/jax2onnx/issues/11). The follow-up
[#332](https://github.com/enpasos/jax2onnx/pull/332) extended key handling
and reduced model size for large draws.

* **At opset 18 or later**, Threefry reproduces `jax.random.bits`, `split`
  and `fold_in` bit for bit. The new `split` support uses Threefry in both
  modes. It requires JAX's partitionable Threefry-2x32 generator.
* **At opset 26 or later**, samplers such as `uniform`, `normal`,
  `truncated_normal`, `bernoulli` and `categorical` can use `BitCast` to
  build floats from random bits. The default opset is 23. Floating-point
  rounding can change the final samples. The truncated normal sampler and
  initializer now follow the key in Threefry mode.
* Threefry handles typed keys captured from closures or model state,
  `jax.random.clone`, and keys carried through `scan` and `cond`. Large draws
  generate their counters at runtime. In both modes, `jax.vmap(jax.random.key)`
  now keeps the two key words on the last axis for a batch of seeds.
* In Threefry mode, `jax.random.normal` uses JAX's default dtype when the
  caller omits it, including float64 with x64 enabled. For float16 and
  bfloat16, `lax.erf_inv` computes in float32 and rounds the result back to
  the input dtype. Float16 samples also work on CPU ONNX Runtime 1.31.0,
  which lacks a `uint16` kernel for logical right shifts. Truncated normal
  samples in bfloat16 now export with older versions of `ml_dtypes`.
  See the [API example](../user_guide/api.md#random-numbers)
  and [runtime limitations](../user_guide/known_limitations.md#key-faithful-random-numbers).

#### Resize images with fixed or symbolic dimensions

* **Keep or compute sizes at runtime.** Every `jax.image.resize` method can
  preserve an unknown batch size. With `nearest`, `linear`, `cubic` and
  `cubic-pytorch`, resized axes can also have unknown sizes. For example,
  the target height can be `2 * x.shape[1]`. A target with a known zero
  dimension produces an empty result without a `Resize` node. See
  [which shapes and opsets work](../user_guide/known_limitations.md#resizing-an-axis-of-unknown-size)
  and [#330](https://github.com/enpasos/jax2onnx/pull/330).
* **Use cubic interpolation and antialiasing.** Linear and cubic resizes now
  use layouts ONNX Runtime accepts, including for a single channels-last
  image. Cubic interpolation handles image borders as JAX does. Explicit
  `precision` settings no longer prevent use of `Resize`. When the resized
  axes have fixed sizes, the exporter can also apply JAX's weights with a
  matrix product per axis. This adds `lanczos3` and `lanczos5`, removes size
  restrictions on `area` and `cubic-pytorch`, and supports float64 results.
* **Match JAX's pixels and result types.** Nearest-neighbor resizing now
  selects the same pixels as JAX, including ties such as a resize from
  `(4, 4)` to `(6, 6)`. It preserves integer and boolean inputs. Other
  methods promote them to float32, or to float64 for 64-bit integers with
  x64 enabled. Resizing also works under `jax.ensure_compile_time_eval()`.
  See [#328](https://github.com/enpasos/jax2onnx/pull/328).
* **Use symbolic sizes at opsets 11–14.** Expressions such as
  `2 * x.shape[0]` now use `Shape` and `Gather` to read a dimension. The
  `start` and `end` attributes of `Shape` require opset 15.

#### Preserve integer `jnp.arange` lengths and values

* For `int8`, `uint8`, `uint16`, `uint32` and `uint64`, the exporter now
  computes the sequence with an `int64` range and casts the result. For
  example, a `uint8` range with a stop of 258 ends in `254, 255, 0, 1`.
  Thanks to [@yutomi7a](https://github.com/yutomi7a) for
  [#326](https://github.com/enpasos/jax2onnx/pull/326).
* The original bounds determine the length, even when a bound is fractional
  or outside the output dtype. For example, `jnp.arange(3.5, dtype=jnp.int32)`
  returns four elements and `jnp.arange(40000, dtype=jnp.int16)` returns
  40,000. Integer start and step values wrap, while floating-point values
  saturate and truncate toward zero. See
  [#327](https://github.com/enpasos/jax2onnx/pull/327) and
  [differences on JAX 0.8.1](../user_guide/known_limitations.md#integer-arange-on-jax-081).

#### Run batched conditionals in ONNX Runtime

* `jax.vmap` over nested `lax.cond` calls now works when each sample has
  its own boolean predicate. For boolean choices, `lax.select_n` selects
  between integer zeros and ones and converts the result back to boolean.
* A `lax.cond` branch that calls `lax.scatter_add` can now use arrays
  batched along their last axis. The optimizer keeps transposes that only
  a branch of the ONNX `If` uses.

## Past Versions

See [Past Versions](past_versions.md) for the full release archive.
