# Dependencies

This page lists the supported versions, the gaps in ONNX Runtime that affect
exported models, and the opsets from which ONNX operators accept `bfloat16`.

## Versions

| Library | Minimum | Tested |
| --- | --- | --- |
| Python | 3.11 | 3.11 to 3.14 |
| [JAX](https://github.com/jax-ml/jax) | 0.8.1 | 0.10.2 with Python 3.11 and 3.12, 0.12.1 with Python 3.13 and 3.14 |
| [Flax](https://github.com/google/flax) | 0.12.1 | 0.12.8 with Python 3.11 and 3.12, 0.12.12 with Python 3.13 and 3.14 |
| [Equinox](https://github.com/patrick-kidger/equinox) | 0.13.1 | 0.13.8 |
| [ONNX](https://github.com/onnx/onnx) | 1.20.1 | 1.24.0 |
| [ONNX IR](https://github.com/onnx/ir-py) | 1.2.0 | 1.2.0 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | 1.24.1 | 1.32.0 |
| [ONNX Runtime Web](https://www.npmjs.com/package/onnxruntime-web) | | 1.31.1 |

The minimum versions and all other requirements are in
[`pyproject.toml`](https://github.com/enpasos/jax2onnx/blob/main/pyproject.toml),
the tested versions in `poetry.lock` and `package-lock.json`. The complete test
suite runs with the tested versions, a selection of tests also with the minimum
versions.

### JAX 0.12.2 does not work with Flax 0.12.12

JAX 0.12.2 removed an internal name that Flax still imports, up to version
0.12.12. With both versions, `from flax import nnx` raises an `ImportError`. In
jax2onnx 0.21.0, every export then fails with
`module 'flax' has no attribute 'nnx'`, also for models without Flax.

From version 0.22.0, jax2onnx therefore requires a JAX version before 0.12.2. With an
older jax2onnx, or if JAX was upgraded separately, this restores a working
environment:

```bash
pip install --upgrade "jax2onnx" "jax<0.12.2"
```

Flax has [fixed the import](https://github.com/google/flax/commit/b3243f77a), but
has not released the fix as of 2027-01-01.

### Exports without Flax, Equinox or dm-pix

`pip install jax2onnx` installs these libraries. From version 0.22.0, an export needs
only those that the model uses. If a library is installed but cannot be imported, a
warning names the reason, and models that do not use it can still be exported.

An environment that exports only models without these libraries can leave them out,
together with the packages that Flax needs. With pip, first install jax2onnx without its
requirements, then the packages that every export needs:

```bash
pip install --no-deps jax2onnx
pip install "jax<0.12.2" ml_dtypes onnx onnx-ir onnxruntime
```

pip then reports the packages that are missing. An export works without them. If your
models use one of the libraries, add it to the second command, for example `equinox`.

With [uv](https://docs.astral.sh/uv/concepts/resolution/#dependency-exclusions) 0.9.8 or
newer, name the packages to leave out in the `pyproject.toml` of your project:

```toml
[tool.uv]
exclude-dependencies = [
    "dm-pix",
    "equinox",
    "flax",
    "optax",
    "orbax-checkpoint",
    "orbax-export",
]
```

### Why jax2onnx requires ONNX IR 1.2.0

Version 1.2.0 corrects three errors that affect exported models:

- Nodes whose attributes differ only in the sign of zero were
  [treated as equal](https://github.com/onnx/ir-py/pull/531) and merged.
- Independent `Dropout` nodes were
  [merged](https://github.com/onnx/ir-py/pull/533).
- Metadata of tensors was
  [lost](https://github.com/onnx/ir-py/pull/503) when they were saved as external
  data. This affects `return_mode="file"` and
  [saved IR models](../user_guide/state_inputs.md#saving-an-ir-model).

### Supported opsets

The default opset is 23. The runtime must support the opset of the file: ONNX
Runtime 1.24.1 loads models up to opset 25, version 1.32.0 up to opset 28.

ONNX 1.24.0 also defines opset 29. jax2onnx does not use its new operators, and
ONNX Runtime 1.32.0 does not load such models.

### IR version of exported models

Exported models declare IR version 10, which every supported ONNX Runtime loads.
ONNX added some dtypes later: `FLOAT4E2M1` with IR version 11, `FLOAT8E8M0` with
12, `INT2` and `UINT2` with 13. A model that uses one of them declares this
version, because the checker of ONNX 1.24.0 rejects it otherwise. ONNX Runtime
1.24.1 loads IR version 13.

## ONNX Runtime kernel gaps

A kernel is the implementation of an operator for one dtype. ONNX Runtime does not
have a kernel for every dtype that ONNX allows, and some of its optimizations
change results. This section lists the known cases.

Unless noted otherwise, they refer to the CPU. The versions are those that were
checked, not the first or last version with the gap.

### Gaps that affect your model

The export cannot avoid these gaps. If a kernel is missing, the file is valid, but
loading it fails with `NOT_IMPLEMENTED`.

| Gap | ONNX Runtime | Affected | What to do |
| --- | --- | --- | --- |
| No `bfloat16` arithmetic, for example `Add`, `Mul`, `MatMul`, `Conv` or `Softmax` | Missing in 1.32.0 | Most `bfloat16` models | Use `float32` |
| No kernels for the random operators of opset 22: `RandomUniform`, `RandomUniformLike`, `RandomNormal`, `RandomNormalLike`, `Bernoulli` and `Multinomial` | Missing in 1.31.1 and 1.32.0 | `lax.rng_uniform`, and `jax.random` with `prng_mode="onnx"` | Use `opset=21`, or the default [`prng_mode="threefry"`](../user_guide/known_limitations.md#random-numbers) |
| No `uint64` kernel for `TopK`, `ReduceMax`, `ReduceMin`, `ArgMax` and `ArgMin` | Missing in 1.24.1 and 1.32.0 | `jnp.sort`, `max`, `min`, `argmax` and `argmin` of `uint64` | Use `int64` |
| `TopK` ends the process if a batch axis has the size 0 | Fails in 1.24.1 to 1.30.0, works from 1.31.0 | `jnp.sort`, `lax.top_k`, `jnp.linalg.svd` and `eigh` of an empty batch | Use a newer version |
| `Einsum` with an empty array ends the process, and `MatMul` can report an error | Fails in 1.24.1, works in 1.32.0 | Matrix products with a variable size that is 0 at run time | Use a newer version |
| `ReduceMin` and `ReduceMax` of integers return 0 for an empty axis | Wrong in 1.24.1, correct in 1.32.0 | `lax.reduce_min` and `lax.reduce_max` of integers | Use a newer version |
| `Erf` of NaN is 1 in `float32` | Wrong in 1.24.1, correct in 1.32.0 | `jax.scipy.special.erf` and `ndtr` | Use a newer version |
| No kernel for `TensorScatter` | Missing in 1.24.1, present from 1.25.1 | `lax.dynamic_update_slice` along one axis, from opset 24 | Use opset 23 or a newer version |
| `MaxPool` can return the lowest finite number instead of `-inf` if a window contains only `-inf` or padding | 1.24.1, 1.32.0 | `lax.reduce_window` with a maximum or minimum, pooling layers | Keep the values finite |
| A `float16` graph input with a default value crashes the process | Crashes in 1.24.1 and 1.29.0, works from 1.30.0 | `float16` weights with `state=`, and `float16` state that changes | [Ways to avoid it](../user_guide/known_limitations.md#float16-state-inputs) |
| `MaxPool` after an `int8` activation does not load from opset 21 | Fails in 1.27.0 to 1.32.0, works in 1.24.1 to 1.26.0 | Quantized models | [Use opset 20 or a session entry](../user_guide/quantization_qdq.md#if-the-model-does-not-load) |
| Sums of `uint8` × `int8` products are cut off at 16 bits on x86 CPUs without VNNI | 1.28.0 and 1.32.0 with graph optimizations | `int8` weights of quantized models | [Use a session entry](../user_guide/quantization_qdq.md#x86-cpus-without-vnni) |
| `MatMulNBits` also quantizes the activations | 1.28.0 and 1.32.0 with graph optimizations | 4-bit weights | [Use a session entry](../user_guide/quantization_qdq.md#fixed-four-bit-kernels) |
| A quantized `MatMul` remains in `float32` if `Clip` or `Relu` reads its result | 1.28.0 and 1.32.0 | Quantized products such as `jnp.log(jnp.clip(p, min=eps) + c)` | Write `jnp.maximum(p, eps)` instead of `jnp.clip` |
| No `DequantizeLinear` kernel for `FLOAT4E2M1` values and `FLOAT8E8M0` scales | Missing in 1.24.1, 1.28.0 and 1.32.0 | Weights in microscaling formats | Use another format |

### Gaps that the export avoids

This part is for contributors. The exported file must run with every supported
version of ONNX Runtime, whatever version is installed on the export machine.
Remove a workaround only when the minimum version contains the fix. Check the
tables again when the minimum or the tested version changes.

**Functions and dtypes**

| Gap | ONNX Runtime | Affected | Export |
| --- | --- | --- | --- |
| No `bfloat16` kernel for `Log` on the CPU and CUDA, and for `Exp` on the CPU | 1.24.1, 1.31.0, 1.32.0; CUDA 1.31.0 | `log1p`, `expm1`, `sinh`, `log1mexp` and `log_sigmoid` in `bfloat16` | Computes in `float32` and rounds the result. This is also more accurate, so a new kernel alone is no reason to change it. |
| No `float64` and `bfloat16` kernel for `Sinh` on the CPU, no `Sinh` kernel on CUDA | 1.24.1, 1.31.0, 1.32.0; CUDA 1.31.0 | `jnp.sinh`, `lax.sinh` | Uses `expm1`. Only `lax.sinh` in `float32` exports `Sinh`. |
| No `float64` kernel for `Cos` | Missing in 1.24.1 to 1.28.0, present from 1.29.0 | `jnp.cos` and `lax.cos` in `float64` | Uses `1 - 2 * Sin(x / 2)**2` |
| No `float64` kernel for `Acos`, `Acosh`, `Asin`, `Asinh`, `Atan`, `Atanh`, `Cosh`, `Erf` and `Tan` | 1.24.1, 1.32.0 | These functions in `float64`, and others that use them, such as `atan2`, the exact `gelu` and `jax.random.normal` | Uses formulas from `plugins/jax/lax/_formulas.py`, which agree with JAX to a few ulp |
| No `float64` kernel for `Elu`, `Gelu`, `HardSigmoid`, `HardSwish`, `LeakyRelu`, `Mish`, `PRelu`, `Selu`, `Softplus`, `Softsign`, `Det` and `MeanVarianceNormalization` | 1.24.1, 1.32.0 | These functions in `float64` | Uses the operations of JAX's own definition |
| No kernel for `Swish`. It is replaced by its definition, but only in opset 24. | 1.24.1, 1.32.0 | `jax.nn.silu` | Uses `Swish` in opset 24, otherwise `Sigmoid` and `Mul` |
| `HannWindow`, `HammingWindow` and `BlackmanWindow` are wrong for the lengths 0 and 1, and have errors near 1e-8 in `float64` | 1.24.1, 1.32.0 | `jnp.hanning`, `hamming` and `blackman` | Stores the numbers that JAX computes |
| The inverse `DFT` in `float64` has errors near 1e-8 unless the length is a power of two | 1.24.1, 1.32.0 | `jnp.fft.ifft` and related functions in `complex128` | Uses the forward `DFT` of the conjugate |
| `ReduceLogSumExp` can return `-inf` if the first number is `-inf` | 1.24.1, 1.32.0 | `jax.nn.logsumexp`, `logmeanexp` | Subtracts the largest number first, like JAX |
| `Where` returns `+0.0` when it selects `-0.0` | 1.24.1, 1.31.0, 1.32.0 | `log1p`, `expm1`, `sinh`, sorting, `lax.bitcast_convert_type` below opset 26 | Restores the sign with a final multiplication. Sorting gathers the original values. `expm1(-0.0)` remains `+0.0`. |
| Casts that ONNX Runtime inserts can remove the rounding between two `float16` operations | 1.24.1, 1.31.0, 1.31.1 | `Add`, `Sub`, `Mul` and `lax.rsqrt` in `float16` | Computes in `float32` and casts each result to `float16` |
| `LeakyRelu` nodes with the slopes `+0.0` and `-0.0` are merged | 1.24.1 and 1.32.0 with graph optimizations | `jax.nn.leaky_relu` with a slope of zero | Multiplies by 0 or ±1 instead |
| `CastLike` from a `float16` constant to `float32` aborts the process | Aborts in 1.24.1 and 1.27.0 to 1.29.0, works from 1.30.0 | `float16` weights of layers that compute in `float32` | Always uses `Cast`; see [below](#the-float16-initializer-optimizer-before-onnx-runtime-130) |
| No `bfloat16` kernel for `Clip` and `Where` | 1.31.0, 1.32.0 | Conversion from `bfloat16` to `int8` or `uint8` | Converts to `float32` first |
| No kernel for `Where` with boolean values | 1.24.1, 1.31.0, 1.32.0 | `lax.select_n`, and nested `lax.cond` under `jax.vmap` | Selects between `int32` values and casts back |
| Many operators lack kernels for some integer types or for booleans, for example `Where`, `Max`, `Clip`, `Pad`, `CumSum`, `TopK` and the comparisons | 1.24.1, 1.32.0 | Functions of small, unsigned and boolean arrays | Runs the operator in a wider type and casts back. `converter/runtime_types.py` lists the types. |
| `EyeLike` supports only `FLOAT`, `DOUBLE`, `INT32`, `INT64` and `UINT64` | 1.24.1, 1.32.0 | `jnp.eye` | Uses `int32` and a cast |
| No `uint16` kernel for `BitShift` | Missing in 1.24.1 and 1.31.0, present in 1.32.0 | Shifts of 16-bit integers, `float16` samples with Threefry | Shifts in `uint32` |
| `BitShift` uses only the lowest bits of the shift amount | Wrong in 1.24.1 to 1.26.0, correct from 1.27.0 | Shifts by a negative amount, or by at least the bit width | Sets the result to zero for such amounts |
| Integer `Div` by zero reports an error, and the smallest integer divided by -1 can end the process | 1.32.0 | `lax.div`, `lax.rem`, `jnp.floor_divide`, `remainder`, `divmod` and `fmod` of integers | Divides by 1 instead and writes the result of JAX |
| `Max`, `Min`, `Clip`, `ReduceMax` and `ReduceMin` order `int64` numbers wrongly if they differ only in the lower 32 bits | Wrong in 1.24.1 to 1.31.1, correct in 1.32.0 | `jnp.maximum`, `minimum`, `clip`, `max` and `min` of `int64` | `converter/int64_extrema.py` compares with `Less`, `Greater`, `ArgMax` and `ArgMin` |
| Integer `ReduceProd` stops at the largest value and rounds products above 2**53 | Wrong in 1.32.0, correct in 1.24.1 | `jnp.prod`, `lax.reduce_prod` | Multiplies pairs, or uses a `Loop` for a variable size |
| `(1 / y) * z` becomes `z / y`, also for integers | Wrong in 1.24.1 and 1.32.0 with graph optimizations | `1 % y`, `jnp.fmod(1, y)`, `(1 // y) * z` | `converter/unsupported_fusions.py` separates both operators |
| Integer `ReduceSum` can stop at the largest value instead of wrapping around | 1.24.1, 1.31.0, 1.31.1 | Integer sums | Uses the last value of `CumSum` |

**Matrix products, convolutions and resizing**

| Gap | ONNX Runtime | Affected | Export |
| --- | --- | --- | --- |
| No kernel for `Gemm` in `int32`, `int64` and `uint32`, and for `Einsum` in `uint32` | 1.24.1, 1.32.0 | Integer matrix products | Uses `MatMul` and `Transpose` |
| `MatMulInteger` returns arbitrary values if it sums over an empty axis | 1.31.0 | `int8` and `uint8` products with an `int32` result | Returns zeros. If the size is variable, both operands get an additional zero. |
| A `float64` `MatMul` with a transposed operand becomes `FusedMatMul`, which has no `float64` kernel | Fails in 1.24.1 and 1.25.1, works from 1.26.0 | `float64` matrix products, for example in attention | `converter/unsupported_fusions.py` uses `Einsum` |
| A `float64` `x * Sigmoid(x)` becomes `QuickGelu`, which has no `float64` kernel | Fails in 1.24.1 to 1.30.0, works from 1.31.0 | `jax.nn.silu` in `float64` | The same module uses `1 / (1 + exp(-x))` |
| A `float16` `MatMul` of a constant and a `Transpose` that moves the first axis ends the process | 1.24.1, 1.32.0 | `jnp.swapaxes(x, 0, 1) @ w` in `float16` | The same module uses `Einsum` |
| A `MatMul` with a vector ignores the transposition of the matrix, or fails if the matrix is dequantized | 1.24.1, 1.32.0 | `a.T @ v` | The same module uses `Einsum` |
| `Sum` of a `Gemm` can stop the session with an error in `GemmSumFusion` | 1.32.0 | Gradients of loops with matrix products | Uses `Add` |
| No `GlobalLpPool` kernel, and no `float64` `GlobalMaxPool` kernel, from opset 22 | 1.24.1, 1.32.0 | `jnp.linalg.norm`, `max_pool` over a whole image | Uses `ReduceL1`, `ReduceL2` and `MaxPool` |
| `MatMulInteger` cuts off sums of `uint8` × `int8` products on some x86 CPUs | 1.31.0 | The same products | Converts the right operand to `uint8` with a zero point of 128 |
| No `float64` kernel for `Conv`, `ConvTranspose`, `AveragePool` and `LpPool`, and no such operators for integers | 1.24.1, 1.31.0, 1.32.0 | Convolutions, average pools and window sums of `float64`, `complex128` and integers | `plugins/jax/lax/_windows.py` gathers the windows and uses `Einsum` |
| Pools with `auto_pad` read shifted windows if the window is smaller than the stride. `Conv` and pools reject `auto_pad` for dilated windows. | 1.24.1, 1.32.0 | Layers with `padding="SAME"` | `plugins/_paddings.py` writes the padding as numbers, or adds a `Pad` node |
| `AveragePool` divides by too few elements if an axis has more padding at the end | Wrong in 1.24.1 from opset 19, correct from 1.25.0 | `avg_pool` of Flax with `padding="SAME"`, average pools of Equinox | `plugins/_pooling.py` adds the zeros with a `Pad` node |
| A `Pad` is merged into the `AveragePool` behind it. The model then does not load if the padding is as large as the window. | Fails in 1.24.1 below opset 21 and in 1.25.0 to 1.30.0, works in 1.32.0 | The same layers, and `jnp.pad` before a pool | `converter/unsupported_fusions.py` adds `auto_pad="VALID"`, which prevents this |
| Cubic and linear `Resize` support only some layouts, and linear `Resize` rejects `exclude_outside` without antialiasing | 1.28.0, 1.32.0 | `jax.image.resize` | Moves up to two resized axes to the end, as `(1, C, H, W)`. For more axes, uses one `MatMul` per axis. |
| The optimizer moves a `Transpose` across `Resize` and creates an unsupported layout | 1.24.1, 1.32.0 | Cubic `jax.image.resize` | Puts a `Reshape` between both operators |
| No `float64` kernel for `Resize` | 1.32.0 | `jax.image.resize` in `float64`, except `nearest` | Uses one `MatMul` per axis |

**Loops, branches, functions and random numbers**

| Gap | ONNX Runtime | Affected | Export |
| --- | --- | --- | --- |
| If a branch returns a value twice, one of the outputs is not filled | 1.24.1, 1.32.0 | `lax.cond` and `lax.switch` | `converter/branch_outputs.py` returns a copy |
| A function that returns one of its inputs does not load | 1.24.1, 1.32.0 | `@onnx_function` | The same module returns a copy |
| An `If` with a constant condition does not load if a branch contains a constant of 128 bytes or more | Fails in 1.24.1, works in 1.32.0 | `lax.cond`, `lax.switch` | Writes only the selected branch if the condition is known |
| `Add`, `Sub`, `Mul` and `Div` are removed if an operand is a constant without elements. The model then does not load, or the result has the wrong shape. | Fails in 1.24.1 to 1.26.0, works from 1.27.0 | Arithmetic with empty arrays, for example in `jnp.var` | `converter/known_shapes.py` writes the empty result as a constant |
| An `Expand` with a constant shape that turns a size of 1 into 0 is removed | 1.24.1, 1.32.0 | `jnp.broadcast_to`, `repeat` and `pad` with an empty result | `converter/known_shapes.py` leaves the shape calculated |
| Random operators without a seed return the same numbers at the same position of two loops or branches | 1.24.1, 1.32.0 | `prng_mode="onnx"` | `converter/random_seeds.py` sets different seeds |
| Neighboring random operators without a seed return almost the same first number | 1.24.1, 1.32.0 | `prng_mode="onnx"` | `plugins/jax/random/_onnx_random.py` draws more numbers and leaves out or mixes the first ones |
| The optimizer removes `Dropout` nodes, also in training mode. If the array is an input of the model and the flag is calculated, the model does not load. | Fails in 1.25.1 to 1.32.0, works in 1.24.1 | Dropout layers with `prng_mode="onnx"`, or with a flag that is an input of the model | `plugins/_dropout.py` reads the mask of the node, as `Where(mask, output, 0)`. The node then stays. |
| `Bernoulli` returns 1 with the probability of 0 | 1.24.1, 1.32.0 | `jax.random.bernoulli` with `prng_mode="onnx"` | Compares a uniform number with the probability |
| Threads that run a `ScatterND` with a reduction lose updates of repeated positions. They share the work from 210,000 new values on ([onnxruntime#18048](https://github.com/microsoft/onnxruntime/issues/18048)). | 1.24.1, 1.28.0, 1.30.0, 1.32.0 | `x.at[i].add(...)`, `multiply`, `min` and `max`, `jax.ops.segment_sum`, gradients of `x[i]` | Uses `ScatterElements`, [unless the update is small or no position repeats](../user_guide/known_limitations.md#repeated-positions) |
| `ScatterND` with a reduction, and `ScatterElements` with `add` or `mul`, fail in `float16` | 1.24.1, 1.32.0 | `x.at[i].add(...)` in `float16` | Computes in `float32` and rounds once |

**Quantized models**

A Q/DQ pair is a `QuantizeLinear` followed by a `DequantizeLinear`. ONNX Runtime
combines a pair and a product into an integer kernel if it recognizes the pattern.
The names in the last column are
[optimizer passes](../developer_guide/advanced_topics/ir_optimizer.md).

| Gap | ONNX Runtime | Affected | Export |
| --- | --- | --- | --- |
| Without a zero point, results are wrong or the model does not load if `Transpose` or `Reshape` follows | Weights: 1.24.1 to 1.27.0. `int8` activations up to opset 20: 1.24.1 to 1.32.0 | Symmetric quantization | Always writes the zero point |
| An `int8` pair followed by `Transpose`, `Reshape`, `Squeeze`, `Unsqueeze` or `Slice` does not load from opset 21 ([onnxruntime#34457](https://github.com/microsoft/onnxruntime/issues/34457)) | Fails in 1.27.0 to 1.32.0, works in 1.24.1 to 1.26.0 | `int8` activations | `move_dequantize_below_layout_ops` applies the layout operator before the pair |
| A layout operator between `QuantizeLinear` and `DequantizeLinear` prevents the integer kernel | 1.24.1, 1.26.0, 1.28.0, 1.32.0 | `int8` activations | The same pass keeps both operators adjacent |
| A pair outside of a `Loop` is not combined with a product in its body | 1.24.1, 1.28.0, 1.32.0 | `lax.map` and `lax.scan` | `dequantize_in_loop_bodies` dequantizes in the body |
| `Gemm` with a kernel of unknown shape has no integer form | 1.28.0, 1.32.0; combined in 1.24.1 | Quantized linear layers in a loop | The same pass adds the known shape |
| `Gemm` with a `float32` bias has no integer form, and `MatMul` with a vector bias becomes such a `Gemm` | 1.24.1, 1.28.0, 1.32.0 | Quantized linear layers | Adds the bias separately, with the rank of the activation |
| `Einsum` has no integer form | 1.32.0 | Quantized `jnp.einsum` | Uses `MatMul` if the equation is a matrix product |
| Products are combined even if the kernel has one scale per input feature or per block. The result is wrong, or the run fails with `b zero point is not valid`. | 1.24.1, 1.28.0, 1.32.0 | `int8` and `uint8` weights with such scales | `dequantize_unfusable_operands_apart` dequantizes in two exact steps. The product then remains in `float32`. |
| A 4-bit kernel outside of a `Loop` is not used as `MatMulNBits` in its body, and a reference to it from the body can fail with `Missing required weight` | 1.28.0 | 4-bit weights in a loop | Moves a kernel that is used once into the body |
| No `Loop` kernel for `int4`, `uint4`, `int2` and `uint2` values | 1.24.1, 1.28.0, 1.32.0 | Loops that read such an array | `carry_sub_byte_loop_state_as_bytes` passes the values as `int8` or `uint8` |

### Check a kernel

Create a session for a model with a single node:

```python
import onnx
import onnxruntime as ort

model = onnx.parser.parse_model(
    """
    <ir_version: 10, opset_import: ["": 23]>
    example (double[N] x) => (double[N] y) { y = Erf(x) }
    """
)
ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
```

This example raises `NOT_IMPLEMENTED`. For another provider, also set the session
entry `session.disable_cpu_ep_fallback` to `"1"`. Otherwise, the node can run on
the CPU without notice.

The CPU model matters, too: a correct result on one CPU does not show that the
integer kernels of
[x86 CPUs without VNNI](../user_guide/quantization_qdq.md#x86-cpus-without-vnni)
are correct.

### The float16 initializer optimizer before ONNX Runtime 1.30

At the default optimization level, ONNX Runtime replaces a stored `float16` array
that is cast to `float32` by a stored `float32` array. Before version 1.30, this
step (`FuseFp16InitializerToFp32NodeTransformer`) ends the process in two cases:

- **`CastLike` on a constant.** The export therefore always uses `Cast`, which
  ONNX Runtime evaluates before this step. A test rejects `CastLike` in the code
  of jax2onnx.
- **A graph input with a default value**, as created by `state=` and for state
  that changes. The export cannot avoid this case. See
  [float16 state inputs](../user_guide/known_limitations.md#float16-state-inputs)
  for solutions.

Both cases work with the optimization level `ORT_ENABLE_EXTENDED`. The tests in
`tests/extra_tests/test_float16_cpu_inference.py` run them in a separate process,
because a crash does not raise a Python exception.

### Names shared between a body and its enclosing graph

Each graph numbers its unnamed values itself: `val_0`, `val_1`, and so on. The body
of a `Loop` and the graph around it can then use the same name for different
values. The ONNX checker accepts this if the outer value is defined after the
loop, but ONNX Runtime 1.24.1, 1.28.0 and 1.32.0 reject the model:

```text
Graph must be in single static assignment (SSA) form, however 'val_669' has
been used as output names multiple times.
```

The optimizer pass `separate_nested_value_names` therefore renames every value of
a body whose name also occurs in an enclosing graph. `NameFixPass` of ONNX IR is
not sufficient, because it considers only the names defined before the loop.

## bfloat16 and the ONNX operator schemas

ONNX allowed `bfloat16` for one operator after another:

| From opset | Operators (selection) |
| ---: | --- |
| 16 | `Where`, `LessOrEqual`, `GreaterOrEqual`, `LeakyRelu`, `PRelu`; values passed through `If`, `Loop` and `Scan` |
| 20 | `ConstantOfShape`, `IsInf` |
| 22 | `Conv`, `ConvTranspose`, `AveragePool`, `MaxPool`, `GlobalAveragePool`, `GlobalMaxPool`, `InstanceNormalization`, `Sin`, `Cos`, `Tan`, `Asin`, `Acos`, `Atan`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, `Atanh`, `Elu`, `Selu`, `HardSigmoid`, `HardSwish`, `Mish`, `Softplus`, `Softsign`, `Round`, `EyeLike`, `RandomNormal`, `RandomUniform` |
| 24 | `TopK` |
| 27 | `Range` |
| 28 | `Einsum`, `Celu`, `Compress`, `Unique` |
| Not up to 29 | `Shrink` |

Below this opset, the model would be invalid. The export then does one of two
things:

- **It computes the operator in `float32`** and casts the result back to
  `bfloat16`. The dtypes of inputs, outputs, weights and ONNX Functions do not
  change.
- **It raises `NotImplementedError`** and names the required opset if casts cannot
  help. This applies to operators whose dtype is an attribute (`RandomNormal`,
  `RandomUniform`, `EyeLike`, and `ConstantOfShape`), to values passed through
  `If`, `Loop` or `Scan`, and to sequences.

Compared with JAX, the operators computed in `float32` behave as follows:

- `Conv`, `Einsum` with two operands, `TopK`, `MaxPool` and `Sin` gave the same
  bits.
- `Softplus`, `Selu` and `HardSwish` differed by up to 3 ulp. JAX rounds after each
  of several steps, the export only once, so its result is the more accurate one.
- `jnp.einsum` with three operands, and window sums with `lax.reduce_window`, can
  differ much more if the terms nearly cancel. JAX rounds the intermediate
  results, the export does not.

A valid model does not have to load. On the CPU, ONNX Runtime 1.32.0 has
`bfloat16` kernels for operators that only move data, such as `Cast`, `Reshape`,
`Transpose`, `Concat`, `Gather` and `Slice`, but not for the usual arithmetic.

For contributors: `jax2onnx/converter/bfloat16_legalization.py` contains the rules
as a table, because the converter does not import `onnx`. A test compares it with
the schemas of the installed ONNX. If the test fails after an upgrade, create the
table again with `scripts/emit_bfloat16_operator_rules.py`.
