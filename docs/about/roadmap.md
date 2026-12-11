# Roadmap

## Planned

* Document and test how to export a JAX model to ONNX and run it in a mobile
  application.
* Expand automated compatibility tests for FP16, BF16 and FP64 computations,
  input dimensions that vary between calls, and non-square arrays. Document
  supported operator and runtime combinations and their numerical limits.
* Add a runnable numerical or physical simulation example that exports a
  complete computation to ONNX and executes it in ONNX Runtime without JAX,
  with numerical checks against the original model.
* Publish a reproducible example that loads a trained reinforcement-learning
  policy from an established library and exports its observation-to-action
  computation to ONNX for inference.
* Keep tables of supported JAX, Flax and Equinox APIs current as those libraries
  evolve, and add regression tests for remaining operator and model conversion
  gaps.


## Upcoming Version

### **jax2onnx 0.19.3**

* **Reproduce `jax.random` from the key with `prng_mode="threefry"`:** The
  default lowering emits ONNX `Random*` operators, which ignore the key, and
  `jax.random.split` had no lowering. The new opt-in mode lowers JAX's
  Threefry-2x32 generator to integer ONNX operators, so `bits`, `split`,
  `fold_in` and the samplers built on them return the same numbers as JAX
  (issue [#11](https://github.com/enpasos/jax2onnx/issues/11)). Contributed in
  [#331](https://github.com/enpasos/jax2onnx/pull/331). See
  [Known Limitations](../user_guide/known_limitations.md#key-faithful-random-numbers).
* **Export a batch of seeds:** `jax.vmap(jax.random.key)` over an array of
  seeds wrote a `Concat` whose inputs differed in rank, which ONNX Runtime
  refuses to load. The key words are now stacked on a trailing axis.
* **Export `jnp.arange` for every integer dtype:** ONNX `Range` accepts only
  `int16`, `int32`, `int64`, `float` and `double`. `jnp.arange` with `int8`,
  `uint8`, `uint16`, `uint32` or `uint64` wrote a `Range` in that dtype, which
  ONNX Runtime refuses to load. Such a sequence is now computed in `int64` and
  cast, which wraps as in JAX. Reported and fixed in
  [#326](https://github.com/enpasos/jax2onnx/pull/326).
* **Keep the length and the values of an integer `jnp.arange`:** The bounds
  were cast to the dtype before `Range`. With a non-integer bound, as in
  `jnp.arange(3.5, dtype=jnp.int32)`, the model declared four elements and
  returned three, which #326 fixed as well. With a bound outside the dtype, as
  in `jnp.arange(40000, dtype=jnp.int16)`, it returned an empty array. The
  export now takes the length from the original bounds and converts start and
  step as JAX does: an integer bound wraps, a float bound saturates. JAX 0.8.1
  computes some of these sequences differently, see
  [Known Limitations](../user_guide/known_limitations.md#integer-arange-on-jax-081).
* **Export `jax.image.resize` with `cubic` and with antialias:** A cubic
  resize was written as one `Resize` node on the original layout. ONNX Runtime
  runs cubic `Resize` only on 2-D inputs or on 4-D inputs that keep the first
  two axes, so an `(H, W, C)` image exported but failed to run. Where the
  runtime accepted it, the border values differed from JAX by up to 0.1,
  because `exclude_outside` was not set. `antialias=True` was rejected for
  `linear` and `cubic`, even when upsampling, and `area` and `cubic-pytorch`
  were limited to small tensors. Up to two resized axes are now moved last and
  resized as `(1, C, H, W)`, with the `antialias` and `exclude_outside`
  attributes that match JAX. One `(1, H, W, C)` image is resized as
  `(C, 1, H, W)`, because ONNX Runtime otherwise optimizes the graph back to
  the layout it rejects. Opsets that lack these attributes, three or more
  resized axes, `area` and float64 inputs use one exact `MatMul` per resized
  axis instead. The same layout fixes linear resizes that the runtime refused,
  such as rank-1 inputs or resized leading axes. Reported and fixed in
  [#328](https://github.com/enpasos/jax2onnx/pull/328), like the next three
  entries.
* **Evaluate `jax.image.resize` at conversion time:** Under
  `jax.ensure_compile_time_eval()`, the call failed with `Original
  implementation for jax.image.resize not captured`, because the original
  function was stored under a different name than the one read back.
* **Pick the same pixels as JAX in a `nearest` `jax.image.resize`:** JAX
  takes input pixel `floor((i + 0.5) * in / out)`. The `Resize` node rounded
  ties down instead, and the opset 9 `Upsample` node used other coordinates,
  so about a third of the size pairs returned shifted pixels, for example
  `(4, 4) -> (6, 6)`. Each resized axis is now a `Gather` with the indices JAX
  selects.
* **Return a floating result for an integer image in `jax.image.resize`:** JAX
  resizes integer and boolean images in floating point, as `float32` or, for
  `int64` with x64 enabled, `float64`. Only `nearest` keeps the input dtype.
  The export declared the input dtype instead, so its output type differed
  from JAX.
* **Export `jax.image.resize` for sizes unknown at export:** The target shape
  had to consist of integers, so a batch of unknown size could not be kept, as
  in `jax.image.resize(x, (x.shape[0], 224, 224, 3), "linear")`. An image of
  unknown height and width exported only with `antialias=False`. Both now
  export, and so does a target that depends on the input size, such as
  `2 * x.shape[1]`. An axis that keeps its size may be unknown for every
  method. An axis of unknown size can be resized with `linear`, `cubic`,
  `cubic-pytorch` and `nearest`; see
  [Known Limitations](../user_guide/known_limitations.md#resizing-an-axis-of-unknown-size)
  for the conditions.
* **Export `jax.image.resize` with `lanczos3` and `lanczos5`:** Both methods
  were rejected. They use one `MatMul` per resized axis with the weights JAX
  computes.
* **Lower symbolic sizes below opset 15:** A size computed from a symbolic
  dimension, such as `2 * x.shape[0]`, was read with `Shape(start, end)`.
  These attributes exist from opset 15 on, so a model exported with opset 11 to
  14 did not pass the ONNX checker. Such an export now uses `Shape` and
  `Gather`.


## Current Version

### **jax2onnx 0.19.2**

* **Export `jnp.dot` and `jnp.matmul` correctly under `jax.vmap`:** Their
  batching rule treated the mapped axis as an axis of the operands. A mapped
  product returned wrong values when the batch size equalled a contracted
  size, and otherwise failed to export or to run. On its `Gemm` path
  `lax.dot_general` also ignored a contraction over the first axis of the left
  matrix, as in `jnp.tensordot(a, b, axes=((0,), (0,)))`. Both were fixed in
  [#318](https://github.com/enpasos/jax2onnx/pull/318).
* **Export outer products under `jax.vmap`:** `lax.dot_general` with batch
  dimensions and no contraction, which a mapped
  `jnp.tensordot(a, b, axes=0)` produces, wrote an `Einsum` equation that
  repeats an output subscript. ONNX Runtime rejects such a model.
* **Broadcast operands of different rank correctly under `jax.vmap`:** When
  the samples of two operands differ in rank, for example a vector and a
  matrix, NumPy aligns their trailing axes. The mapped export aligned the
  vector with the leading sample axis instead. It returned wrong values when
  the sizes matched, as for shapes `(3,)` and `(3, 3)`, and failed to export
  otherwise. This affected `jnp.add`, `divide`, `maximum`, `minimum`, `power`,
  `arctan2`, `copysign`, `fmod`, `floor_divide`, `ldexp`, the comparison,
  bitwise and shift functions, `jnp.where`, `jnp.clip`, `jnp.select` and
  `jax.nn.squareplus`. Operators such as `a + b` were not affected.
* **Map Equinox `Linear`, `LayerNorm` and `RMSNorm` over any axis:** With
  `jax.vmap(layer, in_axes=1)` the layer was applied along the mapped axis
  instead of the feature axis: wrong values when the batch size equalled the
  feature size, a runtime error otherwise. The `SpectralNorm` and `WeightNorm`
  wrappers of a `Linear` layer were affected in the same way.
* **Standardize each sample under `jax.vmap`:** `jax.nn.standardize` read its
  `axis` argument against the mapped array, so that
  `jax.vmap(lambda x: jax.nn.standardize(x, axis=(0, 1), epsilon=0.0))`
  reduced over the batch axis instead of the second sample axis.
* **Honor `dimensions` in `lax.reshape`:** The lowering ignored the order in
  which the input axes are read. Fortran-order reshapes such as
  `jnp.ravel(x, order="F")`, `x.flatten(order="F")` and
  `x.reshape(shape, order="F")` exported the C-order result. JAX uses the
  same parameter to map `lax.conv_general_dilated` over kernels, so
  convolutions with one kernel per sample or per ensemble member exported
  wrong values as well. The lowering now transposes before `Reshape`.
* **Permute the axes of complex values:** `lax.transpose`, `jnp.transpose`,
  `.T`, `jnp.swapaxes` and `jnp.moveaxis` wrote a permutation without the
  trailing axis that holds the real and imaginary parts, so the exported model
  failed to load or to run. The batching rules of `jnp.dot` and `jnp.matmul`
  transpose their result, which made complex products under `jax.vmap` fail
  in the same way.
* **Export integer matrix products that ONNX Runtime can run:** A contraction
  of two integer matrices through `lax.dot_general`, such as `a @ b` or
  `jnp.tensordot`, was written as `Gemm`, for which ONNX Runtime has no INT32,
  INT64 or UINT32 kernel. It now uses `MatMul`. See
  [ONNX Runtime kernel gaps](dependencies.md#onnx-runtime-kernel-gaps).
* **Export `jnp.dot` with a scalar operand:** It wrote a `MatMul` with a
  rank-0 input, which is not a valid model. The product is now exported as
  the multiplication that it is.
* **Keep the output type of each `@onnx_function` instance:** A class
  decorated with `@onnx_function` told its instances apart by their `id`,
  which a new object can take over once the earlier one is gone. When several
  instances of one class were converted in one process, an instance could
  receive the output type of an earlier one that took the same input type.
  The exported model then declared the wrong output shape, or the conversion
  failed. Fixed in [#320](https://github.com/enpasos/jax2onnx/pull/320).
* **Shift a signed integer by a scalar amount:** `lax.shift_right_arithmetic`
  with an array and a scalar operand declared the wrong shape for intermediate
  values, so the model failed the ONNX checker. This affected `x >> 3` on a
  signed integer array and `jnp.signbit`.
* **Smaller fixes found on the way:** `jnp.add` of an operand that had gained
  an axis, as in `jnp.add(a[:, None, :], b)`, with an operand of lower rank
  declared the wrong shape for a model input. `jnp.select` now accepts
  `default` as a positional argument and falls back to 0 without it.
  `jnp.clip` reports the broadcast shape when the bounds have a higher rank
  than the clipped value, which a mapped bound needs.
* **Guard `jax.vmap` across all primitives:** A test wraps every primitive
  testcase in `jax.vmap` over the last axis, with a batch size that already
  occurs in the sample, and requires the export to be refused or to match
  JAX. It lists the three defects that remain.
* **Support JAX 0.12.1:** The lockfile now resolves JAX 0.12.1 on Python 3.13
  and 3.14. That release evaluates floating-point polynomials with the new
  `lax.fmuladd` and renamed the internal helper that the `lax.polynomial`
  lowering reuses, so `jnp.polyval`, `jnp.sinc` and other functions built on
  `lax.polynomial` failed to convert. `lax.fmuladd` now exports as `Mul` and
  `Add`; JAX leaves it to the backend whether the product is rounded before
  the addition. From JAX 0.12.1 `jnp.modf` needs `opset=26`; see
  [Known Limitations](../user_guide/known_limitations.md#sign-bit-functions-from-opset-26).
  The optional MaxText examples import again: JAX 0.12.1 removed GPU
  attention kernels that MaxText loads on import and that the export never
  calls. The lockfile also moves ml-dtypes to 0.7.0 and Netron to 9.3.8, along
  with patch releases of development and documentation tools. The Flax,
  Equinox, NumPy, ONNX, ONNX IR and ONNX Runtime versions and the declared
  minimum versions are unchanged.

## Past Versions

See [Past Versions](past_versions.md) for the full release archive.
