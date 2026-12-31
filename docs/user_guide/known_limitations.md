# Known Limitations

jax2onnx exports models for inference. Most limits raise an error during the
export. Others appear only when ONNX Runtime loads the file, because it does not
implement every operator for every dtype.

| Your model uses | What to do |
| --- | --- |
| A function or an argument without support | [Use a replacement or write a plugin](#unsupported-functions-and-arguments) |
| Python code, for example `jax.pure_callback` | [Remove the call](#calls-of-python-code) |
| State that grows, or that Python code needs | [Change the model](faithful_inference.md#if-the-export-stops) |
| Layers in training mode | [Choose the mode before the export](faithful_inference.md#inference-or-training-mode) |
| Variable dimensions | [Fix the sizes that some operations need](#variable-dimensions) |
| `jnp.linalg` | [Check signs and supported sizes](#linear-algebra) |
| Random numbers | [Use opset 18 or newer, and the default generator of JAX](#random-numbers) |
| Complex numbers | [Avoid the listed operations](#complex-numbers) |
| Token or array positions that can be invalid | [Check or limit them](#positions-outside-of-an-array) |
| Large updates such as `x.at[i].add(y)` | [Say if no position repeats](#repeated-positions) |
| `bfloat16` | [Use `float32` on the CPU](#bfloat16) |
| `float16` weights with `state=`, or `float16` state that changes | [Use ONNX Runtime 1.30 or newer](#float16-state-inputs) |
| Quantized layers | [Check the target CPU and the opset](quantization_qdq.md#limits) |

This page describes version 1.0.0, which is in development. Earlier versions have more
limits; the [Roadmap](../about/roadmap.md) lists the changes.

Statements about ONNX Runtime refer to the CPU and to version 1.32.0, unless
another version is named.

## Limits of the export

<a id="unsupported-primitives"></a>

### Unsupported functions and arguments

jax2onnx has a plugin for most JAX primitives. If one has no plugin, but JAX computes
it with other operations, the model contains those operations. This also covers
`jax.experimental.sparse` and libraries with primitives of their own, such as Lineax,
Optimistix and Diffrax.

`No plugins registered for primitive '...'` means that neither is possible. Other
messages name an argument that is not supported. Compute the value in another way,
write a [plugin](../developer_guide/plugin_system.md) or
[open an issue](https://github.com/enpasos/jax2onnx/issues).
[Supported Components](supported_components.md) lists what jax2onnx supports.

### Calls of Python code

An ONNX model cannot call Python code:

- `jax.debug.print` and `jax.debug.callback` are left out, with a warning. The results
  do not depend on them.
- `jax.pure_callback` and `jax.experimental.io_callback` raise `UnfaithfulExportError`.
  Compute the result with JAX operations, or export the parts before and after the call
  as separate models.
- `eqx.error_if` uses such a call to raise its error. To export the model without
  these checks, set the environment variable `EQX_ON_ERROR=off` before you import
  Equinox.

### Training

jax2onnx exports functions, not training loops. A gradient that the function
itself computes, for example with `jax.grad`, is exported like any other
computation. [Faithful Inference](faithful_inference.md) describes layers in training
mode.

<!-- Published release notes link to these anchors and to those further below. -->
<a id="functions-that-need-a-newer-opset"></a>
<a id="cumulative-products-from-opset-26"></a>
<a id="sign-bit-functions-from-opset-26"></a>
<a id="bit-reinterpretation-below-opset-26"></a>

### Minimum opsets

The default opset is 23. If you export with an older one, these functions need at
least the following opset:

| Function | Minimum opset |
| --- | ---: |
| `jax.random` with the default `prng_mode`, and `split`, `fold_in` and `key` in both modes | 18 |
| `lax.bitcast_convert_type` between integers and floating-point types, `jnp.signbit` | 18 |
| `jnp.fft` | 17 |
| `bfloat16` values in `lax.cond`, `lax.scan` and `lax.while_loop` | 16 |
| `jax.image.resize` with a size that is unknown at export | 11, or 18 if it can shrink an axis with antialiasing |
| Reshape to a size of 0 on an axis that does not have size 0 in the input | 14 |

The runtime must support the opset, too. ONNX Runtime 1.32.0 loads models up to
opset 28, version 1.24.1 up to opset 25.

`lax.bitcast_convert_type` cannot change the bit width, for example from two
`int16` to one `int32`. ONNX has no operator for this. Below opset 26, the export
raises an error. From opset 26, it writes an invalid model.

From an integer to a floating-point type and back, all values keep their bits. The
only exception is a NaN below opset 26: it can get other bits, and `jnp.signbit`
always returns `False` for it.

<a id="convolution-kernels-that-differ-per-example"></a>
<a id="resizing-an-axis-of-unknown-size"></a>

### Variable dimensions

Most operations accept dimensions given by a name. These operations need sizes
that are known at export:

| Operation | What must be known |
| --- | --- |
| Most functions that invert or decompose a matrix, such as `jnp.linalg.inv`, `solve`, `det` and `svd` | The [size of the matrix](#linear-algebra) |
| `jax.image.resize` with `area`, `lanczos3` or `lanczos5` | The input and output sizes of the resized axes |
| `jax.image.resize` with `linear`, `cubic` or `cubic-pytorch` | The same sizes, if more than two axes are resized or the result is `float64` |
| `jax.vmap` over a convolution with a different kernel for each example | The number of examples, unless the convolution is depthwise |

Depthwise means one input and one output channel per group. The padding must then
be explicit, the spatial sizes known and the input not dilated.

If an export with a named dimension fails, try a fixed size. This shows whether
the dimension is the cause.

A variable dimension can also be 0 when the model runs. ONNX does not define the mean
of no numbers, so `jnp.mean` can then return 0 instead of NaN. Older versions of ONNX
Runtime [fail for some operators](../about/dependencies.md#gaps-that-affect-your-model).

### Models that accept only some sizes

JAX refuses to trace a program if it cannot decide whether a shape fits for every size.
Examples are a model that flattens an image after `nnx.max_pool`, and a transformer with
learned positions for 512 tokens. The error is an `InconclusiveDimensionOperation`, or it
names shapes such as `floordiv(H, 2)` and `min(512, T)`.

Name the sizes that the model accepts. `"2*H"` stands for a multiple of 2, and `"T + 7"`
for a size of at least 8. For a largest size, `jax.export.symbolic_shape` takes
constraints:

```python
import jax
import jax.numpy as jnp
from flax import nnx

from jax2onnx import to_onnx

positions = jnp.zeros((512, 8))


def flatten(image: jax.Array) -> jax.Array:
    small = nnx.max_pool(image, (2, 2), strides=(2, 2))
    return small.reshape(small.shape[0], -1, small.shape[-1])


def embed(tokens: jax.Array) -> jax.Array:
    return tokens + positions[: tokens.shape[1]]


model = to_onnx(flatten, [("B", "2*H", "2*W", 3)])

shape = jax.export.symbolic_shape("B, T, 8", constraints=["T <= 512"])
model = to_onnx(embed, [jax.ShapeDtypeStruct(shape, jnp.float32)])
```

The model does not check these sizes. For another size, it can stop with an error or
return an array of another shape. Two axes with the same name have the same size.

A program can also decide by an unknown size `n`. For JAX, `n == 3` is then `False` and
`n % 2` counts as true, so the model contains only one path of `if n % 2:`. If this can be
wrong, the export gives a warning that names the line. Use a calculation that suits every
size, such as `x[: n // 2 * 2]` to drop the last element of an odd number. Or name the
accepted sizes: for `"2*N"`, `n % 2` is 0.

### Linear algebra

These functions accept matrices of every size that is known at export, and any number
of batch axes, also with a variable size:

- `jnp.linalg.inv`, `solve`, `det`, `slogdet`, `cholesky`, `qr`, `svd` and `eigh`,
- functions built on them, such as `jnp.linalg.pinv`, `lstsq`, `cond` and
  `matrix_rank`,
- `lu_factor`, `cho_factor`, `solve_triangular`, `hessenberg` and `expm` of
  `jax.scipy.linalg`,
- `tridiagonal` and `tridiagonal_solve` of `jax.lax.linalg`.

Of these, `cholesky`, `cho_factor` and `solve_triangular` also accept a matrix of
variable size.

| Function | Limit |
| --- | --- |
| `jnp.linalg.svd`, `eigh` | Singular vectors and eigenvectors can have another sign than in JAX. For equal singular values or eigenvalues, they can be any basis of the same space. The values, and products such as `u @ jnp.diag(s) @ vt`, agree with JAX. |
| `jnp.linalg.eigvals`, `jnp.roots` | At most 2×2, or a polynomial of degree 2 |
| `jnp.linalg.eig`, `jax.scipy.linalg.schur` | Only 1×1. `sqrtm`, `funm` and `solve_sylvester` use `schur`. |
| `jax.scipy.linalg.qr` | Not with `pivoting=True` |

<a id="key-faithful-random-numbers"></a>
<a id="random-operators-from-opset-22"></a>

### Random numbers

[`prng_mode`](api.md#random-numbers) selects one of two implementations:

| | `"threefry"` (default) | `"onnx"` |
| --- | --- | --- |
| Samples | Use the same random bits as JAX for the same key | Have the distribution of JAX, but ignore the key and can differ in each run |
| Opset | At least 18 | At most 21, because ONNX Runtime 1.32.0 has no kernels for the newer random operators |
| Nodes for one `normal` | About 200 | A few |

`split`, `fold_in` and `key` use Threefry in both modes.

Threefry needs JAX's default settings: keys of the `threefry2x32` generator and
`jax_threefry_partitionable=True`. With other settings, the export raises
`UnfaithfulExportError`.

`multivariate_normal(method="eigh")` can return other samples than JAX, because the
[sign of an eigenvector](#linear-algebra) is arbitrary. The default method does not
have this limit.

### Complex numbers

ONNX has almost no operators for complex numbers. The export therefore stores a
complex array as a real array with an additional last axis of size 2, which
holds the real and the imaginary part. Inputs and outputs of the model have this
form, too.

Most operations accept complex arrays: arithmetic, `exp`, `log`, powers,
trigonometric and hyperbolic functions, indexing, sums, products, sorting,
convolutions, loops, branches, Fourier transforms, and `jnp.linalg.inv`, `solve`,
`det` and `cholesky`.

Other operations raise `NotImplementedError` and name the JAX operation. Examples are:

- `jnp.linalg.eigh`, `svd`, `qr` and `pinv`,
- `jnp.max`, `jnp.min` and `jax.nn.softmax`,
- `jnp.arcsin`, `arccos`, `arctan` and their hyperbolic counterparts,
- `x.at[i].multiply(y)` with an array of positions `i`, unless you pass
  `unique_indices=True`.

`jnp.linalg.eigvals` and `jnp.roots` can return the values in another order than JAX.

<a id="explicit-matrix-multiplication-algorithms"></a>

### Accuracy settings

- Functions such as `lax.exp` accept an `accuracy` argument. An `AccuracyMode` selects
  one of the implementations of JAX. ONNX has only one operator for each function, so
  every mode exports the same model. A `Tolerance` raises `NotImplementedError`,
  because no runtime guarantees it.
- The `precision` argument of matrix products can be `None`, a level such as
  `"highest"`, or one of the algorithms `F16_F16_F16`, `F16_F16_F32`,
  `BF16_BF16_F32`, `F32_F32_F32` and `F64_F64_F64`. With `BF16_BF16_F32`, the model
  rounds `float32` operands to `bfloat16`. JAX does not do this on the CPU.

Other precisions raise `NotImplementedError`.

## Limits of ONNX Runtime

A valid file can fail to load with `NOT_IMPLEMENTED`. ONNX Runtime then has no
kernel, that is, no implementation of an operator for the dtype.
[Dependencies](../about/dependencies.md#onnx-runtime-kernel-gaps) lists all known
gaps with the checked versions.

### Positions outside of an array

If a position in the array `i` lies outside of `x`, `x[i]` reads the nearest element,
and `jnp.take(x, i)` returns NaN for it. The exported model does the same, except in
two cases. ONNX Runtime then stops with `indices element out of data bounds`:

- An embedding layer, such as `nnx.Embed`, `nn.Embed` or `eqx.nn.Embedding`, reads a
  token that does not exist.
- `jnp.take` uses positions that are an input of the model, or constant positions on
  an axis of variable size.

A check in the model would cost time in every run. If invalid positions can occur,
check them before you call the model, or limit them in the function with `jnp.clip`.

### Repeated positions

`x.at[i].add(y)`, `multiply`, `min` and `max`, `jax.ops.segment_sum` and the gradient of
`x[i]` can update a position several times. ONNX Runtime loses some of these updates if
it runs the operator `ScatterND` with several threads. The export therefore uses
`ScatterElements` if there are more than 200,000 new values, or if their number is
variable.

This operator is slower: in a test with 100,000 rows of 64 columns, the update took 80 ms
instead of 10 ms. If no position repeats, pass `unique_indices=True`. The model then keeps
`ScatterND`.

<a id="bf16-runtime-io"></a>
<a id="bf16-operators-by-opset"></a>

### bfloat16

- **Most models do not load on the CPU.** ONNX Runtime lacks basic `bfloat16`
  arithmetic there, for example addition and matrix products.
- **The target opset decides which operators work in `bfloat16`.** ONNX added
  them one by one: convolution with opset 22, `TopK` with 24, `Einsum` with 28.
  Below that opset, the export computes the operator in `float32` and converts
  the result back. See the
  [table of operators](../about/dependencies.md#bfloat16-and-the-onnx-operator-schemas).
- **`session.run` does not accept `bfloat16` arrays.** Pass the raw bits as an
  `OrtValue` with I/O binding, as in
  [this test](https://github.com/enpasos/jax2onnx/blob/main/tests/extra_tests/test_log1p_expm1_precision.py).
  `allclose` uses `session.run`, so it cannot check a model with `bfloat16`
  inputs or outputs.

<a id="fp16-state-before-onnx-runtime-130"></a>

### float16 state inputs

ONNX Runtime before 1.30 can crash with a segmentation fault when it loads a model with a
`float16` input that has a default value. The export creates such inputs for weights that
you pass with [`state=`](state_inputs.md), and for
[state that changes](faithful_inference.md#state-that-changes). Each of these ways avoids
the crash:

- Use ONNX Runtime 1.30 or newer.
- Set the graph optimization level to `ORT_ENABLE_EXTENDED`.
- Create the session with
  `disabled_optimizers=["FuseFp16InitializerToFp32NodeTransformer"]`.
- Set `overridable=False` on the `float16` `StateInput` entries. This makes them
  [fixed weights](state_inputs.md#fixed-inference-files).
- [Pass changing state yourself](faithful_inference.md#pass-the-state-of-a-flax-nnx-module-yourself).
  The inputs then have no default value.

Other exports are not affected. The
[dependency guide](../about/dependencies.md#the-float16-initializer-optimizer-before-onnx-runtime-130)
explains the cause.

### Other gaps

- `jnp.sort`, `jnp.max`, `jnp.min`, `jnp.argmax` and `jnp.argmin` do not load for
  `uint64`.
- `lax.reduce_window` and pooling layers with a maximum or minimum can return the
  largest or smallest finite number instead of an infinite one if a window contains
  nothing else.

## Limits of the ONNX tools

Two tools of the `onnx` package damage some valid models. This was checked with version
1.24.0:

- `onnx.version_converter` drops the [ONNX functions](onnx_functions.md) of a model.
  Export with the opset that you need, or call
  `onnx.inliner.inline_local_functions` first. That call has no effect on models from
  jax2onnx 0.10.0 to 0.23.0, so export them again.
- `onnx.compose.add_prefix` does not rename weights that a branch or loop reads from
  the surrounding graph. To connect two models, export one function that calls both.

<a id="integer-arange-on-jax-081"></a>

## Different results

JAX and ONNX Runtime round differently, so small differences are normal.
[Numerical Accuracy](numerical_accuracy.md) describes what to expect and lists
the known exceptions.
