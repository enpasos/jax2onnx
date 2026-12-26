# Dependencies

**Major dependency versions in the lockfiles (updated 2026-12-22)**

| Library       | Version |
|:--------------|:--------|
| [`JAX / JAXLIB`](https://github.com/jax-ml/jax) | 0.10.2 (Python 3.11/3.12); 0.12.1 (Python 3.13/3.14) |
| [`Flax`](https://github.com/google/flax) | 0.12.8 (Python 3.11/3.12); 0.12.12 (Python 3.13/3.14) |
| [`Equinox`](https://github.com/patrick-kidger/equinox) | 0.13.8 |
| [`onnx-ir`](https://github.com/onnx/ir-py) | 1.2.0 |
| [`onnx`](https://github.com/onnx/onnx) | 1.24.0 |
| [`onnxruntime`](https://github.com/microsoft/onnxruntime) | 1.32.0 |
| [`onnxruntime-web`](https://www.npmjs.com/package/onnxruntime-web) | 1.31.1 |

Python versions come from `poetry.lock`. The Web runtime comes from
`package-lock.json`, where it is locked for the Node.js and Chromium WASM
validation flows. The supported minimums are `onnx-ir` 1.2.0 and ONNX Runtime
1.24.1. Exports do not select operators by the runtime installed on the export
machine.

## JAX 0.12.2 does not work with Flax 0.12.12

JAX 0.12.2 removed the private `jax._src.tree_util._registry`, which Flax NNX
0.12.12 imports. `from flax import nnx` then raises an `ImportError`, and every
jax2onnx 0.21.0 export fails with `module 'flax' has no attribute 'nnx'`,
including exports of models that do not use Flax. Flax has
[fixed this](https://github.com/google/flax/commit/b3243f77a) on its main
branch, but as of 2026-12-22 no release contains the fix. From version 0.22.0,
jax2onnx requires a JAX version before 0.12.2. With an earlier jax2onnx, or
after JAX was upgraded on its own, run:

```bash
pip install --upgrade "jax2onnx" "jax<0.12.2"
```

## Exports without Flax, Equinox or dm-pix

`pip install jax2onnx` installs these libraries, but from version 0.22.0 an
export needs only those that the model uses. The converter leaves out the
plugins of a library that is not installed. If a library is installed but
cannot be imported, a warning names the reason once, and models that do not use
it can still be exported.

## Why jax2onnx requires onnx-ir 1.2.0

The [IR optimizer](../developer_guide/advanced_topics/ir_optimizer.md)
uses `onnx-ir` to merge equivalent computations. With 1.1.0, two
`LeakyRelu` nodes with slopes of `+0.0` and `-0.0` could collapse into one.
For negative inputs, the outputs have opposite zero signs, which matter
when a later operation takes their reciprocals. Version 1.2.0
[distinguishes the signs of floating-point attributes](https://github.com/onnx/ir-py/pull/531)
and [keeps independent Dropout evaluations separate](https://github.com/onnx/ir-py/pull/533).

Version 1.2.0 also [preserves tensor metadata when saving external data](https://github.com/onnx/ir-py/pull/503).
This matters for `to_onnx(..., return_mode="file")`, and when you save a returned
[IR model](../user_guide/state_inputs.md#saving-an-ir-model) with `onnx_ir.save`.

## Opset 29

ONNX 1.24.0 defines opset 29, which adds `Log1p`, `Expm1` and `LogCumSumExp`
among others. ONNX Runtime 1.32.0 refuses by default to load any model stamped
with opset 29, even one with a single `Add`. jax2onnx does not use the new
operators. `opset=29` only changes the declared version, so keep the default
(23), or at most opset 28, for models that have to run.

## IR version of exported models

Exports declare IR version 10, which every supported ONNX Runtime loads. ONNX
added some data types with a later IR version: `FLOAT4E2M1` with 11,
`FLOAT8E8M0` with 12, `INT2` and `UINT2` with 13. From ONNX 1.24.0 the checker
rejects a model that uses one of them under an older version, so such models
declare the version their types need. ONNX Runtime 1.24.1 loads IR version 13.

## ONNX Runtime kernel gaps

Some lowerings work around kernels or behaviour that ONNX Runtime lacks. Exports
must run on every supported version, so a workaround can go only when the
supported minimum includes the fix. Re-check this table whenever the locked or
the minimum ONNX Runtime changes, and update the versions. `minimum-dependencies`
CI is the minimum-version gate; a local run on the locked version does not
replace it.

| Gap | Checked (CPU unless noted) | Affected exports | Handling |
|:--|:--|:--|:--|
| No bfloat16 `Log` on CPU or CUDA; no bfloat16 `Exp` on CPU | 1.24.1, 1.31.0, 1.32.0; CUDA 1.31.0 | bfloat16 `log1p`, `expm1`, `sinh`, `jax.nn.log1mexp`, `jax.nn.log_sigmoid` | Float32 work, rounded back. Float32 is also more accurate (within 1 ulp), so a new kernel alone is no reason to switch. |
| No float64 or bfloat16 `Sinh` on CPU; no `Sinh` on CUDA | 1.24.1, 1.31.0, 1.32.0; CUDA 1.31.0 | `jnp.sinh`; `lax.sinh` other than float32 | expm1-based form. Float32 `lax.sinh` keeps `Sinh`, which runs on CPU in CUDA sessions. |
| No float64 `Cos` | Missing in 1.24.1 to 1.28.0; present from 1.29.0 | float64 `lax.cos`, `jnp.cos` | Half-angle form `1 - 2 * Sin(x / 2)²` |
| No float64 `Acos`, `Acosh`, `Asin`, `Asinh`, `Atan`, `Atanh`, `Cosh`, `Erf` or `Tan` | 1.24.1, 1.32.0 | These functions in float64, and what builds on them: `jnp.arctan2`, exact `jax.nn.gelu`, `jax.random.normal` and `truncated_normal` | Formulas from operators that have a float64 kernel, in `plugins/jax/lax/_formulas.py`; they agree with JAX to a few units in the last place. For `atan2`, six subnormal input pairs remain unqualified; see [Known Limitations](../user_guide/known_limitations.md#fp64-atan2-subnormal-inputs). |
| No float64 `Conv`, `ConvTranspose`, `AveragePool` or `LpPool`; ONNX defines them for floating-point types only | 1.24.1, 1.31.0, 1.32.0 | float64, complex128 and integer convolutions, transposed convolutions, average pools and window sums | The windows are gathered along each spatial axis and combined with the kernel by `Einsum`, in `plugins/jax/lax/_windows.py`. |
| Graph optimization replaces a float64 `MatMul` with a transposed operand by `com.microsoft.FusedMatMul`, which has no float64 kernel | Fails to load on 1.24.1 and 1.25.1; loads from 1.26.0 | float64 matrix products after a transposition, such as attention | `Einsum` with the equation of the matrix product, in `converter/unsupported_fusions.py` |
| Graph optimization replaces a float64 `x * Sigmoid(x)` by `com.microsoft.QuickGelu`, which has no float64 kernel | Fails to load on 1.24.1 to 1.30.0; loads from 1.31.0 | float64 `jax.nn.silu` and similar gates | `1 / (1 + exp(-x))` instead of `Sigmoid`, in `converter/unsupported_fusions.py` |
| Graph optimization ends the process for a float16 `MatMul` of a constant matrix and a `Transpose` that moves the first axis | Crashes on 1.24.1 and 1.32.0 with `ORT_ENABLE_ALL`, the default | `jnp.swapaxes(x, 0, 1) @ w` in float16 | `Einsum` with the equation of the matrix product, in `converter/unsupported_fusions.py` |
| Graph optimization replaces `(1 / y) * z` by `z / y`, also for INT32 and INT64 | Wrong in 1.24.1 and 1.32.0 with basic or higher optimization | `1 % y`, `jnp.fmod(1, y)`, `jnp.divmod(1, y)` and `(1 // y) * z` of integers | `converter/unsupported_fusions.py` negates the quotient twice, so that `Div` and `Mul` are not adjacent. |
| A `MatMul` with a vector is fused wrongly. With a transposed matrix, `FusedMatMul` ignores the transposition and returns wrong values. With a dequantized matrix, the integer kernels reject the vector or return wrong values. | 1.24.1, 1.32.0 | A matrix times a vector, such as `a.T @ v` | `Einsum`, which is not fused, in `converter/unsupported_fusions.py`. |
| No float64 `Elu`, `Gelu`, `HardSigmoid`, `HardSwish`, `LeakyRelu`, `Mish`, `PRelu`, `Selu`, `Softplus` or `Softsign` at the default opset | 1.24.1, 1.32.0 | These activations in float64 | The operations of JAX's own definition |
| No float64 `Det` or `MeanVarianceNormalization` | 1.24.1, 1.32.0 | float64 `jnp.linalg.det` and `jax.nn.standardize` with `epsilon=0` | The operations of JAX's own definition |
| No `GlobalLpPool` in its version from opset 22 | 1.24.1, 1.32.0 | `jnp.linalg.norm` | `ReduceL2` or `ReduceL1` |
| No kernel for `Swish`. The runtime replaces the operator by its definition, but only in models of opset 24 | 1.24.1, 1.32.0 | `jax.nn.silu` | `Swish` in opset 24, `Sigmoid` and `Mul` in all others |
| Float32 `Erf` of NaN is 1 | 1.24.1; correct on 1.32.0 | `jax.scipy.special.erf` and `ndtr` of a float32 NaN | None |
| `ReduceLogSumExp` along one of several axes adds the exponentials without scaling them if the first number is `-inf`. If all others are below about -104 in float32, or -745 in float64, the result is `-inf` | 1.24.1, 1.32.0 | `jax.nn.logsumexp`, `jax.nn.logmeanexp` | The formula of JAX, which subtracts the largest number first |
| Integer `ReduceMin` and `ReduceMax` return 0 for an empty axis | 1.24.1; correct on 1.32.0 | `jnp.all`, `jnp.any`; `lax.reduce_min` and `lax.reduce_max` of integers | `jnp.all` uses `ReduceProd` and `jnp.any` uses `ReduceSum`. None for the other two. |
| No float64 `GlobalMaxPool` in its version from opset 22 | 1.24.1, 1.32.0 | float64 `max_pool` over a whole image | `MaxPool` with the size of the image |
| `HannWindow`, `HammingWindow` and `BlackmanWindow` return NaN for the length 1 and reject the length 0, and their float64 results have errors near 1e-8 | 1.24.1, 1.32.0 | `jnp.hanning`, `jnp.hamming` and `jnp.blackman` | The model stores the numbers that JAX computes. |
| The float64 inverse `DFT` has errors near 1e-8 unless the length is a power of two | 1.24.1, 1.32.0 | complex128 `jnp.fft.ifft` and related functions | The forward `DFT` of the conjugated input, conjugated and divided by the length |
| No `TensorScatter` | Missing in 1.24.1; present from 1.25.1 | `lax.dynamic_update_slice` along one axis with opset 24 or later | None: with opset 23, the update is a `ScatterElements`. |
| A default session removes `Dropout`, even if `training_mode` is true | 1.25.1, 1.26.0, 1.28.0, 1.30.0, 1.31.0, 1.32.0; correct in 1.24.1 | Dropout with `prng_mode="onnx"` or with a flag that is a model input | None: the graph reads the mask of the node (`Where(mask, output, 0)`), which keeps it |
| `Where` returns `+0.0` when it selects `-0.0` | 1.24.1, 1.31.0, 1.32.0 | `log1p`, `expm1`, `sinh`, floating-point sort keys, integer-to-float `bitcast_convert_type` below opset 26 | `log1p`, `sinh` and the bit reinterpretation end in `Mul` to keep the sign; `expm1(-0.0)` exports as `+0.0`. Sorting computes the permutation from sanitized keys and gathers the original values. |
| Cubic `Resize` only for 2-D inputs or 4-D inputs that keep the first two axes; linear `Resize` only for some layouts; `exclude_outside` rejected on linear `Resize` without antialias | 1.28.0, 1.32.0 | `jax.image.resize` with `linear`, `cubic` or `cubic-pytorch` | Up to two resized axes are transposed last and folded into `(1, C, H, W)`. `exclude_outside` is set only on cubic `Resize` and with antialias. More resized axes use one `MatMul` per axis. |
| No float64 `Resize` | 1.32.0 | float64 `jax.image.resize` other than `nearest` | One `MatMul` per resized axis. |
| The transpose optimizer moves a `Transpose` that feeds `Resize` behind it, which restores a layout the cubic kernel rejects | 1.24.1, 1.32.0 | Cubic `jax.image.resize` of one `(1, H, W, C)` image that shrinks an axis without antialias | A `Reshape` always separates `Transpose` and `Resize`: `(1, C, H, W)` is resized as `(C, 1, H, W)`, and kept axes of size 1 are reshaped instead of transposed. |
| No INT32, INT64 or UINT32 `Gemm`; no UINT32 `Einsum` | 1.24.1, 1.32.0 | Integer matrix products through `lax.dot_general`, such as `a @ b` and `jnp.tensordot` | `MatMul` with an explicit `Transpose` |
| `MatMulInteger` with an empty contraction can leave outputs uninitialized | 1.31.0 | INT8/UINT8 `lax.dot_general` with INT32 accumulation | A product with a known empty operand emits INT32 zeros. A possibly empty symbolic contraction pads both operands with one zero product, which may copy them. |
| `Einsum` with an empty operand ends the process. `MatMul` reports an error unless only the contracted axis is empty | 1.24.1; correct on 1.32.0 | Products and `jnp.einsum` with a batch of size 0 | A product with a known empty operand emits zeros. None for an axis of unknown size: use ONNX Runtime 1.32 |
| UINT8 × INT8 `MatMulInteger` can saturate pair sums on some x86 CPUs | 1.31.0 on GitHub runners | UINT8-left, INT8-right `lax.dot_general` with INT32 accumulation | The right operand is re-encoded as UINT8 by adding 128 in INT32, with a right zero point of 128. This keeps the full range and exact accumulation. |
| No bfloat16 `Clip` or `Where` | 1.31.0, 1.32.0 | bfloat16 conversion to INT8/UINT8 | Widened exactly to float32 for NaN handling and saturation, then cast. Other float types keep their computation type. Not qualified on the minimum runtime. |
| Half-kernel adaptations can remove float16 rounding boundaries | 1.24.1, 1.31.0, 1.31.1 | float16 `Add`, `Sub`, `Mul`, `rsqrt` | Float32 work with an explicit float16 result cast. `rsqrt` keeps `Sqrt` and `Div` in float32 before its single cast. |
| No kernels for the opset-22 `RandomUniform`, `RandomUniformLike`, `RandomNormal`, `RandomNormalLike`, `Bernoulli` and `Multinomial` | 1.31.1, 1.32.0 | `jax.random` functions with `prng_mode="onnx"`, and `lax.rng_uniform`, from opset 22, which includes the default 23 | None: the file is valid but fails to load with `NOT_IMPLEMENTED`. Export with `opset=21`, or use the default `prng_mode="threefry"`. |
| Random operators without a `seed` give the same numbers at the same position of two loops or branches | 1.24.1, 1.32.0 | `prng_mode="onnx"`: samples in loops, such as `jax.random.gamma` and `beta` | The nodes in nested graphs get different seeds, in `converter/random_seeds.py`. |
| `RandomUniform`, `RandomUniformLike` and `Bernoulli` without a `seed`: neighbouring nodes return almost the same first number | 1.24.1, 1.32.0 | `prng_mode="onnx"`: single numbers drawn with different keys | More numbers are drawn, and the first ones are left out or mixed with the next ones, in `plugins/jax/random/_onnx_random.py`. |
| `Bernoulli` returns 1 with the probability of 0, against the text of the operator | 1.24.1, 1.32.0 | `prng_mode="onnx"`: `jax.random.bernoulli` | The model compares a uniform number with the probability. |
| `Where`, `Max`, `Min`, `Clip`, `Pad`, `CumSum`, `Neg`, `TopK`, `Trilu`, `MaxPool`, `ArgMax`, `ReduceMax`, the comparisons and other operators lack kernels for some integer types or for booleans | 1.24.1, 1.32.0 | `lax` and `jnp` functions of small, unsigned and boolean arrays, `jax.random.permutation` and `jax.random.randint` | `converter/runtime_types.py` lists the types. It runs such a node in a wider type and casts the result back, which gives the same values. uint64 `ReduceMax`, `ReduceMin`, `ArgMax`, `ArgMin` and `TopK` still fail to load. |
| Integer `Div` reports an error for a zero divisor. For the smallest integer divided by -1, x86 processors raise a trap that ends the process, except in vectorized code | 1.32.0 | Integer `lax.div`, `lax.rem`, `jnp.floor_divide`, `jnp.remainder`, `jnp.divmod` and `jnp.fmod` | `jax/lax/_integer_division.py` divides by one instead and writes the result of JAX for a zero divisor. A constant divisor other than 0 and -1 needs no extra node. |
| INT64 `Max`, `Min`, `Clip`, `ReduceMax` and `ReduceMin` compare values that agree in their upper 32 bits by their lower 32 bits as signed numbers. The larger of 1 and 3,000,000,000 is then 1 | Wrong in 1.24.1, 1.25.0, 1.26.0, 1.27.0, 1.28.0, 1.30.0 and 1.31.1; correct in 1.32.0 | `jnp.maximum`, `jnp.minimum`, `jnp.clip`, `jnp.max` and `jnp.min` on INT64 | `converter/int64_extrema.py` uses `Less`, `Greater` and `Where`, or `ArgMax`, `ArgMin` and `GatherElements`, unless all numbers fit into INT32. uint32 reductions run in float64, which holds every value. |
| Integer `ReduceProd` saturates instead of wrapping, and rounds products above `2**53` | Wrong in 1.32.0; correct in 1.24.1 | Integer `jnp.prod` and `lax.reduce_prod` | Pairwise `Mul`, or a `Loop` for a symbolic size |
| float16 `ScatterND` with a reduction and float16 `ScatterElements` with `add` or `mul` fail when they run | 1.24.1, 1.32.0 | float16 `x.at[i].add(...)` and similar updates | Float32 work, rounded back once |
| No uint16 `BitShift` | Missing in 1.24.1 and 1.31.0, present in 1.32.0 | `lax` and `jnp` shifts on uint16 and int16, including float16 Threefry samples | Reinterpret int16 as uint16, zero-extend both operands to uint32, shift, and cast the result back to the 16-bit type. |
| `BitShift` uses only the low bits of an amount of at least the bit width instead of returning zero | Wrong in 1.24.1, 1.25.0 and 1.26.0; correct in 1.27.0 to 1.32.0 | `lax.shift_left`, `lax.shift_right_logical`, `jnp.left_shift` and unsigned `jnp.right_shift` with negative amounts or amounts of at least the bit width | `Less`, `Cast` and `Mul` set the result to zero for such amounts. They are left out if all amounts are constants below the bit width. Arithmetic right shifts limit the amount to the bit width minus one. |
| `TopK` ends the process if a batch axis has the size 0 | Wrong in 1.24.1 to 1.30.0; correct in 1.31.0 to 1.32.0 | `lax.top_k`, `lax.sort`, `jnp.argsort`, `jnp.linalg.svd` and `jnp.linalg.eigh` on an empty batch | None: use ONNX Runtime 1.31 or later if a batch can be empty. |
| `AveragePool`, `LpPool` and `MaxPool` with `auto_pad` read shifted windows if the window is smaller than the stride. In newer versions, `MaxPool` reports an error instead | 1.24.1, 1.32.0 | Pooling layers with `padding="SAME"` | `plugins/_paddings.py` writes the padding as numbers. A `Pad` node adds it if it depends on an unknown size. |
| `AveragePool` with `count_include_pad=1` divides by too few elements in the last windows of an axis if the end has more padding than the start | Wrong in 1.24.1 from opset 19; correct in 1.25.0 to 1.32.0 | `avg_pool` of Flax with `padding="SAME"`, average pools of Equinox | `plugins/_pooling.py` adds the zeros with a `Pad` node. |
| Graph optimization joins a `Pad` with the `AveragePool` behind it. The model does not load if the padding is as large as the window. In 1.24.1, the result can also have the error above | Fails to load on 1.24.1 (below opset 21) and 1.25.0 to 1.30.0 (every opset); wrong at opset 19 and 20 on 1.24.1; correct in 1.32.0 | As above, also `jnp.pad` in front of a pool | `converter/unsupported_fusions.py` adds `auto_pad="VALID"` to the pool in these cases, which keeps the nodes apart. |
| `Conv` and the pools reject `auto_pad` for a dilated window | 1.24.1, 1.32.0 | Dilated layers with `padding="SAME"` | As above |
| `MaxPool` returns the lowest finite number instead of `-inf` for a window that contains only `-inf` or padding | 1.24.1, 1.32.0 | `lax.reduce_window` with `lax.max` or `lax.min`, max and min pooling layers | None: keep the values finite, or replace the lowest finite number in the result |
| An `If` whose condition is a constant does not load if a branch contains a constant of 128 bytes or more | 1.24.1; loads on 1.32.0 | `lax.cond` and `lax.switch` | If the condition is known at export, only the selected branch is written. |
| If a branch of an `If` lists a value twice, one of the two outputs is not filled and contains whatever was in memory | 1.24.1, 1.32.0 | `lax.cond` and `lax.switch` with a branch that returns an array twice | `converter/branch_outputs.py` returns a copy (`Identity`) as the second output. |
| A function that returns one of its inputs does not load: `failed validating the check: !(it.GetName().empty())` | 1.24.1, 1.32.0 | `@onnx_function` targets that return an argument unchanged | As above: the function returns a copy. |
| `Sum` of a `Gemm` whose operand is the third or a later output of a node stops the session with an error in `GemmSumFusion` | 1.32.0 | Derivatives of loops with matrix products | JAX's `add_any` exports as `Add`. |
| An `Expand` whose constant shape turns a size of 1 into 0 is removed when the session is created, so the array keeps the size 1 | 1.24.1, 1.32.0 | `jnp.pad(mode="edge")`, `jnp.repeat` and `jnp.broadcast_to` with an empty result beside a symbolic axis | `converter/known_shapes.py` leaves the shape calculated if the result has a size of 0. |
| `EyeLike` only for FLOAT, DOUBLE, INT32, INT64 and UINT64 | 1.24.1, 1.32.0 | `jnp.eye` of other types | INT32 and a cast |
| `Dropout` of constant data is skipped in training mode, or fails to load | 1.32.0; correct in 1.24.1 | Dropout layers whose flag is an input of the model; their mask is the `Dropout` of an array of ones | The ones are computed from the flag, so they are not constant. |
| No `Where` with boolean data | 1.24.1, 1.31.0, 1.32.0 | `lax.select_n` with boolean choices, including predicates in nested `lax.cond` under `jax.vmap` | Keep the predicate boolean, select between int32 values and cast the result back to boolean. |
| Graph optimization merges `LeakyRelu` nodes with opposite zero slopes | 1.24.1 and 1.32.0 with basic or higher optimization | `jax.nn.leaky_relu` with slopes of `+0.0` and `-0.0` feeding reciprocals | For `+0.0`, multiply the input by zero for negative inputs and by one otherwise. For `-0.0`, multiply the negated input by zero or `-1` respectively. This also preserves the sign of zero inputs. |
| Integer `ReduceSum` can saturate instead of wrapping | 1.24.1, 1.31.0, 1.31.1 | Integer reductions and window sums | Integer `CumSum` and index selection wrap exactly at the source width, also above `2**53`. |
| A `CastLike` that widens a float16 constant aborts session creation with `ORT_ENABLE_ALL` | Aborts on 1.24.1, 1.27.0, 1.28.0, 1.29.0; loads on 1.30.0, 1.31.1, 1.32.0 | float16 parameters used in float32 work, such as the scale and bias of the explicit Flax NNX and Linen LayerNorm | The export never writes `CastLike`. It uses `Cast`, which the runtime folds on a constant, and a policy test rejects `CastLike`. See [below](#the-float16-initializer-optimizer-before-onnx-runtime-130). |
| An overridable float16 initializer that is widened to float32 crashes session creation with `ORT_ENABLE_ALL` | Crashes on 1.24.1, 1.29.0; loads on 1.30.0, 1.32.0 | float16 state from `to_onnx(..., state=...)`: matrix product weights on 1.24.1, LayerNorm scale and bias on 1.24.1 and 1.29.0 | None. See [FP16 State before ONNX Runtime 1.30](../user_guide/known_limitations.md#fp16-state-before-onnx-runtime-130) for the ways to load such a file. |
| `QuantizeLinear` or `DequantizeLinear` without a zero point: wrong results or failed loads when a `Transpose` or `Reshape` follows, and no integer fusion for `QuantizeLinear` | Weights: 1.24.1, 1.26.0, 1.27.0; correct from 1.28.0. INT8 activations through opset 20: 1.24.1 to 1.32.0 | Symmetric Q/DQ nodes | Both nodes always carry an explicit zero point. |
| INT8 `QuantizeLinear` → `DequantizeLinear` pairs followed by `Transpose`, `Reshape`, `Squeeze`, `Unsqueeze`, `Slice` or `MaxPool` fail to load at opset 21 and later with extended optimizations (`output_dtype INT8 does not match y_zero_point type UINT8`, [microsoft/onnxruntime#34457](https://github.com/microsoft/onnxruntime/issues/34457)) | Fails on 1.27.0 to 1.32.0; loads on 1.24.1, 1.25.0, 1.26.0 | INT8 activations quantized with lignax | The optimizer pass `move_dequantize_below_layout_ops` applies the five layout operators before the pair, or on the codes of a weight. For `MaxPool`: export with `opset=20` or set `session.qdqisint8allowed` to `"1"`. Omitting the zero point would load, but gives wrong results on 1.24.1 to 1.26.0. |
| An INT8 pair with a layout operator between `QuantizeLinear` and `DequantizeLinear` is not converted to UINT8, and a `MatMul` whose first operand it is stays in floating point in a default session | 1.24.1, 1.26.0, 1.28.0, 1.32.0 | Quantized activations that are rearranged before a product | The same pass keeps the two nodes adjacent: the layout operator moves above `QuantizeLinear`, not between the nodes. |
| `QGemm`, `MatMulIntegerToFloat` and `QLinearConv` saturate pair sums of UINT8 × INT8 products on x86 CPUs with AVX2 or AVX-512 but without VNNI | 1.28.0, 1.32.0, reproduced on an emulated AVX2 CPU | INT8 kernels of Q/DQ products and convolutions that the runtime fuses, with basic or higher optimization | None in the export: the file is valid and exact without optimization. `session.x64quantprecision` set to `1` converts the kernels that are fixed in the file to UINT8, which is exact; a kernel that is a graph input or a `Loop` input stays INT8. UINT8 codes with a zero point of 128 are exact in every position. See [x86 CPUs without VNNI](../user_guide/quantization_qdq.md#x86-cpus-without-vnni). |
| A `DequantizeLinear` outside a `Loop` is not fused with the operators in its body | 1.24.1, 1.28.0, 1.32.0 | Activations quantized before `lax.map` or `lax.scan`, such as chunked attention; quantized weights that the body closes over | The optimizer pass `dequantize_in_loop_bodies` dequantizes in the body what the body hands on unchanged: it repeats the pair of an activation, and it carries the codes of a weight through the loop in place of the float kernel. A body gets the constant scales and zero points of its quantizers as constants, so the same holds for a loop inside a loop body. |
| `Gemm` on a dequantized kernel of unknown shape is not fused into `QGemm` | 1.28.0, 1.32.0; fused on 1.24.1 | Quantized `eqx.nn.Linear` and Flax `nnx.Linear` kernels in `Loop` bodies, where loop state keeps only its rank | `dequantize_in_loop_bodies` gives the codes that a body dequantizes the static shape of the value above the loop. |
| `Gemm` with a float bias and quantized `Einsum` are not fused into integer kernels, and `MatMul` followed by a vector bias is rewritten into such a `Gemm` | Bias: 1.24.1, 1.28.0, 1.32.0; `Einsum`: 1.32.0 | Quantized `lax.dot_general`, `jnp.einsum`, `eqx.nn.Linear` and Flax `nnx.Linear` | Both layers add the bias of a dequantized kernel in a separate `Add`, with the rank of the activation. For `lax.dot_general`, `Gemm` omits its unused bias from opset 11; a product with one contracted axis uses `MatMul`, with batch axes or on the last axis of a higher-rank array, except in bfloat16 without batch axes. `jnp.einsum` uses the same `MatMul` for such equations in float32 and float64. |
| `QGemm` and `MatMulIntegerToFloat` fusion does not check the axis or block size of a weight's `DequantizeLinear`. A scale per contracted row returns wrong values for a square kernel and fails at run time for others (`b zero point is not valid`); INT8 block scales and a left operand with several scales fail at run time | 1.24.1, 1.28.0, 1.32.0; 1.24.1 also fuses `Gemm` with block scales | INT8 and UINT8 products whose activation is quantized too, such as a Flax `nnx.Linear` kernel quantized in its `(in, out)` layout with lignax `per_channel_linear()` | The optimizer pass `dequantize_unfusable_operands_apart` computes such an operand as offsets times scales, from two `DequantizeLinear` nodes that are each exact, so the product runs in FP32 with the same values. One scale per output column still reaches the integer kernels. Four-bit codes and `Conv` are fused correctly. |
| A `MatMul` on two dequantized operands stays in floating point when a `Clip` or `Relu` reads its result and another operator reads the clamp | 1.28.0, 1.32.0 | A quantized product that is clamped before more floating-point arithmetic, such as `jnp.log(jnp.clip(p, min=eps) + c)` | None in the exporter. Written with `jnp.maximum`, the clamp exports as `Max` and the product runs as `MatMulIntegerToFloat`. |
| `MatMulNBits` fusion can quantize the activations of weight-only Q/DQ products by default | 1.28.0 and 1.32.0. No such fusion in the checked graph on 1.24.1 | 4-bit weights quantized with lignax | [Compare session settings with JAX](../user_guide/quantization_qdq.md#compare-with-jax). |
| A loop-carried kernel misses `MatMulNBits`. Referencing an outer initializer directly from the body's `DequantizeLinear` can fail during optimization with `Missing required weight`. | 1.28.0 CPU | Dense INT4 products inside `lax.map` or `lax.scan` | After state attachment, [eligible kernels](../user_guide/quantization_qdq.md#fixed-four-bit-kernels) and their quantization parameters move into the sole consuming body. They are stored once. Other captures keep their original representation. |
| No `Loop` kernel for INT4, UINT4, INT2 or UINT2 state | 1.24.1, 1.28.0, 1.32.0 | `lax.map` and `lax.scan` bodies that read such an array, such as a 4-bit kernel that a body dequantizes | The optimizer pass `carry_sub_byte_loop_state_as_bytes` casts the array to INT8 or UINT8 before the loop and back in the body; both casts are exact. A scanned sequence is cast back one step at a time. |
| No `DequantizeLinear` for `FLOAT4E2M1` codes or `FLOAT8E8M0` scales | 1.24.1, 1.28.0, 1.32.0 | Microscaling formats quantized with lignax | None: the files are valid but fail to load with `NOT_IMPLEMENTED`. |

Notes on the table:

- **Minimum stack.** JAX 0.8.1, Flax 0.12.1 and ONNX Runtime 1.24.1 also pass
  the focused float16 `Add`/`Sub`/`Mul` and integer reduction checks. That is
  not full minimum-version acceptance: `rsqrt(65504)` remains numerically
  failed (see
  [Known Limitations](../user_guide/known_limitations.md#fp16-arithmetic-boundaries)),
  and ONNX 1.20.1 has no opset-26 `BitCast`.
- **UINT8 × INT8.** ONNX Runtime documents the
  [saturation and the UINT8 × UINT8 workaround](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#when-and-why-do-i-need-to-try-u8u8).
  The AVX2 and AVX512 kernels use saturating INT16 sums; VNNI and Arm paths do
  not. A passing local test therefore says nothing about the other CPU paths.
- **Conversion to INT8/UINT8.** An ONNX `Cast` alone differs from JAX for
  floating inputs at overflow, infinity and NaN: JAX maps NaN to zero and
  clamps to the destination range. Integer-to-integer conversions wrap.
- **Checking a kernel.** Create a session for a one-node model with the
  operator and dtype; `NOT_IMPLEMENTED` means the kernel is missing. For other
  providers set `session.disable_cpu_ep_fallback` to `1`, so that the node
  cannot fall back to CPU.

### The float16 initializer optimizer before ONNX Runtime 1.30

With the default `ORT_ENABLE_ALL`, `FuseFp16InitializerToFp32NodeTransformer`
replaces a `Cast` from a float16 initializer to float32 by a float32
initializer. Before 1.30.0 two defects end the process instead of raising:

- It looks up the consumer by the node name of the `Cast`, which only matches
  the casts the runtime inserted itself. A `CastLike` on a float16 constant is
  expanded to a `Cast` after constant folding and fails that lookup; the
  official wheels then abort on a libstdc++ assertion. The export never writes
  `CastLike`, and a `Cast` on a constant is folded before the optimizer runs.
- It accepts an overridable initializer, which has no constant to convert, and
  crashes with a segmentation fault. A cast on such an initializer is never
  folded, whether the runtime inserted it or the export wrote it for float32
  work, so the export does not avoid this.

Measured with the PyPI wheels on Linux x86-64. Both cases load with
`ORT_ENABLE_EXTENDED`. `tests/extra_tests/test_float16_cpu_inference.py` checks
them in the `minimum-dependencies` job, in a separate process, because a crash
ends the process with a signal instead of a Python exception.

### Names shared between a body and its enclosing graph

Each graph numbers its unnamed values on its own (`val_0`, `val_1`, …), so a
`Loop` body and its parent can end up with the same name for two different
values. `NameFixPass` renames the body value only when the parent defines its
value above the `Loop`; with the definition below it the ONNX checker accepts
the model. ONNX Runtime 1.24.1, 1.28.0 and 1.32.0 still rejected such a model:

```
Graph must be in single static assignment (SSA) form, however 'val_669' has
been used as output names multiple times.
```

Seen on a quantized model with a symbolic batch size, where a dynamic `Reshape`
in the parent and one in a scanned layer both left an unnamed `Gather` result.
Renaming either value made the model load. Whether two graphs collide depends
on how many values each holds, so the same model exported with other options
loaded. `separate_nested_value_names` therefore renames every body value whose
name an enclosing graph defines anywhere.

## bfloat16 and the ONNX operator schemas

ONNX admitted bfloat16 one operator at a time. A node that uses bfloat16 where
the schema of the target opset excludes it makes the model invalid:
`onnx.checker.check_model(..., full_check=True)` and ONNX Runtime reject it.
This depends on the schemas, not on a runtime, so the export decides by target
opset alone.

| bfloat16 from opset | Operators (selection) |
|:--|:--|
| 16 | `Where`, `LessOrEqual`, `GreaterOrEqual`, `LeakyRelu`, `PRelu`; values through `If`, `Loop`, `Scan` |
| 20 | `ConstantOfShape`, `IsInf` |
| 22 | `Conv`, `ConvTranspose`, `AveragePool`, `MaxPool`, `GlobalAveragePool`, `GlobalMaxPool`, `InstanceNormalization`, `Sin`, `Cos`, `Tan`, `Asin`, `Acos`, `Atan`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, `Atanh`, `Elu`, `Selu`, `HardSigmoid`, `HardSwish`, `Mish`, `Softplus`, `Softsign`, `Round`, `EyeLike`, `RandomNormal`, `RandomUniform` |
| 24 | `TopK` |
| 27 | `Range` |
| 28 | `Einsum`, `Celu`, `Compress`, `Unique` |
| not through opset 29 | `Shrink` |

Below that opset the converter handles the node after optimization
(`converter/bfloat16_legalization.py`); from that opset on, the operator stays
in bfloat16.

- **Computed in float32.** Where the inputs and outputs share the excluded type
  parameter, the inputs are cast to float32 and the results are cast back, also
  in control-flow and Function bodies. Graph inputs and outputs, initializers,
  state inputs and Function signatures keep their bfloat16 type and payload.
  The widening is exact, and the result is rounded once at the operator.
- **Rejected.** Casts cannot fix an operator whose output type comes from an
  attribute (`RandomNormal`, `RandomUniform`, `EyeLike`, `ConstantOfShape`
  before opset 20), bfloat16 values through `If`, `Loop` or `Scan` before opset
  16, or sequence operators. The export raises `NotImplementedError` with the
  operator and the first opset that admits it.

The rules are a table in that module, because the converter does not import
`onnx`. `scripts/emit_bfloat16_operator_rules.py` derives it from the ONNX
schemas, and a policy test compares it with the installed ONNX. Regenerate it
when that test fails after an ONNX upgrade.

Numerics, checked with JAX 0.12.0.1 and CPU ONNX Runtime 1.31.1:

- `Conv`, a two-operand `Einsum`, `TopK`, `MaxPool` and `Sin` computed in
  float32 reproduce JAX bit for bit.
- `Softplus`, `Selu` and `HardSwish` replace several JAX primitives and round
  once instead of after each of them. They differ from JAX by up to 3 adjacent
  bfloat16 values and stay within half an ulp of a float64 reference, where JAX
  reaches 1.2 to 2.7 ulp.
- Where JAX rounds intermediate results that the export accumulates first, the
  results can differ by hundreds of ulp when terms cancel. This applies to a
  `jnp.einsum` with three operands, which exports as one `Einsum`, and to
  window sums of `lax.reduce_window` with `add` at every opset.

A valid bfloat16 model does not have to load. Among the operators checked, CPU
ONNX Runtime 1.32.0 has bfloat16 kernels for `Cast`, `Identity`, `Reshape`,
`Transpose`, `Concat`, `Gather`, `Slice`, `Squeeze` and `Unsqueeze`. It has
none for `Add`, `Sub`, `Mul`, `Div`, `MatMul`, `Gemm`, `Conv`, `MaxPool`,
`AveragePool`, `ReduceSum`, `ReduceMean`, `Sqrt`, `Exp`, `Relu`, `Sigmoid`,
`Tanh`, `Erf`, `Gelu`, `Softmax`, `Where`, `Expand` or `TopK`. A node computed
in float32 loads; bfloat16 arithmetic around it does not.

*For dependency requirements and optional dependency groups, see [`pyproject.toml`](https://github.com/enpasos/jax2onnx/blob/main/pyproject.toml). For resolved Python dependency versions, see `poetry.lock`.*
