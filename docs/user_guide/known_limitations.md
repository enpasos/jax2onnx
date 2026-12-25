# Known Limitations

This page summarizes the main support boundaries for `jax2onnx`.

`jax2onnx` is an export tool for JAX-derived callables and model code. It is
primarily intended to produce ONNX inference artifacts.

## Unsupported Primitives

`jax2onnx` lowers traced JAXPR primitives through registered plugins. If a primitive has
no plugin, but JAX computes it with other operations, the model contains those operations.
Examples are `jax.lax.composite`, functions with `jax.custom_batching.custom_vmap`, the
matrices of `jax.experimental.sparse`, and the primitives of libraries such as Lineax,
Optimistix and Diffrax.

For any other primitive, the conversion fails with an explicit error. In many cases,
support can be added through the plugin system. See
[Plugin System](../developer_guide/plugin_system.md) for extension details.

### Calls of Python code

An ONNX model cannot call Python code:

- `jax.debug.print` and `jax.debug.callback` are left out, with a warning. The results do
  not depend on them.
- `jax.pure_callback` and `jax.experimental.io_callback` raise `NotImplementedError`.
- `eqx.error_if` uses such a call to raise its error. To export the model without these
  checks, set the environment variable `EQX_ON_ERROR=off` before you import Equinox.

## Dynamic Shapes

Symbolic dimensions such as `"B"` are supported for common dynamic-batch export
patterns.

Not every JAX shape-polymorphic expression can necessarily be represented
directly in ONNX. For validation and debugging, prefer starting with concrete
input shapes and then introducing symbolic dimensions where needed.

An axis of unknown size can have the size 0 when the model runs. ONNX does not
define the mean of no numbers, so `jnp.mean` over such an axis can return 0
instead of NaN. ONNX Runtime before 1.31 can also fail for an empty batch. The
[table of kernel gaps](../about/dependencies.md#onnx-runtime-kernel-gaps) lists
the operators.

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

### Resizing an axis of unknown size

`jax.image.resize` accepts symbolic dimensions in the input and in the target
shape. An axis that keeps its size may be unknown at export for every method.

An axis that is resized may have an unknown input size or an unknown target
size under these conditions:

- `nearest` needs opset 11 or later when the target size is unknown.
- `linear`, `cubic` and `cubic-pytorch` need opset 11 or later, at most two
  resized axes, and a result that is not float64, because ONNX Runtime has no
  float64 `Resize`.
- With `antialias=True`, which is the default, these three methods need opset
  18 or later. This does not apply when the target is provably at least as
  large as the input, as in `2 * x.shape[1]`, because antialias only acts on
  an axis that shrinks.
- `area`, `lanczos3` and `lanczos5` need static sizes on the resized axes. The
  export computes their weights with JAX from these sizes.

In the other cases the export raises `NotImplementedError` and names the
reason.

### Convolution kernels that differ per example

`jax.vmap` over `lax.conv_general_dilated` with a mapped kernel folds the batch
into the group count, and ONNX `Conv` fixes `group` in an attribute. With a
static batch size the export is a grouped `Conv`. With a symbolic batch size
it supports a depthwise convolution: one input and one output channel per
group, explicit padding, no input dilation and static spatial sizes. The
export then adds one strided `Slice` of the padded input per kernel position
and sums their products with the kernel entries. Kernels with several channels
per group raise `NotImplementedError` and need a static batch size.

## Linear Algebra

These functions export matrices of any static size, with any number of batch
axes:

- `jnp.linalg.inv`, `solve`, `slogdet`, `cholesky`, `qr`, `svd` and `eigh`
- functions built on them, such as `jnp.linalg.pinv`, `lstsq`, `cond` and
  `matrix_rank`
- `lu_factor`, `cho_factor`, `solve_triangular`, `hessenberg` and `expm` of
  `jax.scipy.linalg`
- `tridiagonal` and `tridiagonal_solve` of `jax.lax.linalg`

Batch sizes can be symbolic. The size of the matrix itself can be symbolic only for
`cholesky` and `solve_triangular`. The others raise `NotImplementedError`. The model
works on the matrix in a `Loop`, so the number of nodes does not depend on the size.

| Function | What to expect |
| --- | --- |
| `jnp.linalg.svd`, `eigh` | Singular vectors and eigenvectors can have the opposite sign to those of JAX. For equal singular values or eigenvalues, any basis of the same space is possible. The values and products such as `u @ jnp.diag(s) @ vt` agree with JAX. |
| `jnp.linalg.eig` | Exports 1 × 1 matrices, and the eigenvalues alone for 2 × 2 |
| `jax.scipy.linalg.schur` | Exports 1 × 1 matrices only. `sqrtm`, `funm` and `solve_sylvester` need it. |
| `jax.scipy.linalg.qr` | `pivoting=True` raises `NotImplementedError` |
| `qr`, `svd`, `eigh`, `hessenberg`, `tridiagonal`, `tridiagonal_solve` and functions built on them | Complex matrices raise `NotImplementedError`. The others accept them. |

## Inference Behavior

The exported ONNX model represents the traced callable behavior.

For modules with dropout, batch normalization, mutable state, or RNG-dependent
behavior, make the intended inference behavior explicit before export. Pass
runtime flags as explicit inputs only when those flags should remain part of the
ONNX model interface.

### Positions outside of an array

If a position in the array `i` lies outside of `x`, `x[i]` reads the nearest element, and
`jnp.take(x, i)` returns NaN for it. An exported model does the same, with two exceptions.
In these cases, ONNX Runtime stops with the error `indices element out of data bounds`:

- An embedding layer, such as `nnx.Embed`, `nn.Embed` or `eqx.nn.Embedding`, reads a token
  that does not exist.
- `jnp.take` uses positions that the caller passes to the model, or constant positions on
  an axis of unknown size.

A check in the model would cost time for every embedding. If invalid tokens can occur, check
them before you call the model, or limit them in the exported function with `jnp.clip`.

## Dtypes and Model Preparation

Export follows the prepared JAX computation. Shape-only input specs default to
FP32 even when x64 is enabled. For FP64, supply typed inputs and configure the
model in an effective JAX x64 context; use that same context for validation.
Explicit FP32 casts, constants, and framework dtype settings keep their meaning.
Widening stored FP32 weights does not recover precision lost when they were
created. See [Dtypes and Precision](api.md#dtypes-and-precision) for the API and
the migration from the removed `enable_double_precision` argument.

For unary `lax` math lowerings that accept an `accuracy` argument, `None` and
`AccuracyMode.DEFAULT` are supported. `AccuracyMode.HIGHEST` and explicit
`Tolerance` requests currently raise `NotImplementedError`; export does not yet
preserve their requested accuracy.

## Runtime Compatibility

### BF16 Runtime I/O

ONNX Runtime's ordinary NumPy `session.run` interface rejects BF16 arrays.
The public `allclose` helper uses that interface, so it cannot validate a
BF16 tensor input or output through this path. Export support and runtime
kernel availability do not remove this binding limitation.

For manual BF16 validation, pass raw `uint16` bits through
`OrtValue.ortvalue_from_numpy_with_onnx_type` and I/O binding, then compare the
decoded output with the prepared JAX computation. See the
[working raw-bit validation example](https://github.com/enpasos/jax2onnx/blob/main/tests/extra_tests/test_log1p_expm1_precision.py).
Validate the provider and optimization settings used for deployment.

### ONNX Tools

Two tools of the `onnx` package damage some valid models. This was checked with version
1.24.0 and models written by hand.

- `onnx.version_converter` drops the [ONNX functions](onnx_functions.md) of a model. Export
  with the `opset` that you need, or call `onnx.inliner.inline_local_functions` first.
- `onnx.compose.add_prefix` does not rename weights that a branch or loop reads from the
  surrounding graph. To connect two models, export one JAX function that calls both.

### BF16 Operators by Opset

ONNX admitted BF16 one operator at a time: `Conv`, the pooling operators and
most activations from opset 22, `TopK` from opset 24, `Einsum` from opset 28.
Below that opset the export computes the operator in FP32 between BF16 values.
Inputs, outputs, constants and state inputs keep their BF16 type, and the file
passes `onnx.checker.check_model(..., full_check=True)`. From the admitting
opset on, the operator stays in BF16.

BF16 values through `lax.cond`, `lax.scan` or `lax.while_loop` need opset 16.
Casts cannot replace it, so the export raises `NotImplementedError` below it and
names the required opset. Raise the target opset, or carry the value in FP32.

A valid BF16 file does not have to load. CPU ONNX Runtime 1.32.0 has no BF16
kernels for arithmetic such as `Add`, `Mul`, `MatMul` or `Conv`, so a BF16
model usually fails to load there with `NOT_IMPLEMENTED`; an operator computed
in FP32 loads. See
[bfloat16 and the ONNX operator schemas](../about/dependencies.md#bfloat16-and-the-onnx-operator-schemas)
for the operator table, the checked numerical behaviour and the kernels.

### Random Operators from Opset 22

CPU ONNX Runtime 1.32.0 has no kernels for the opset-22 versions of
`RandomUniform`, `RandomUniformLike`, `RandomNormal`, `RandomNormalLike`,
`Bernoulli` and `Multinomial`. Exports that draw random numbers, for example
through `jax.random.normal`, `jax.random.bernoulli`, `jax.random.bits` or
`lax.rng_uniform`, are valid at the default opset 23 but fail to load there with
`NOT_IMPLEMENTED`. Export them with `opset=21` to run on that runtime. For
`jax.random`, `prng_mode="threefry"` uses none of these operators; see
[Key-faithful random numbers](#key-faithful-random-numbers).

In the default mode, `jax.random.uniform` builds its floats with
`lax.bitcast_convert_type`; see [Bit Reinterpretation](#bit-reinterpretation-below-opset-26)
for how that exports below opset 26.

### Key-faithful random numbers

In the default `prng_mode="onnx"`, the samples have the distribution of JAX, but
they do not depend on the key. A model returns different samples on successive
calls, also for the same key. `split`, `fold_in` and `key` use Threefry in both modes.

In both modes, typed keys travel through the model as their `uint32` key
data. A function can index or unpack the keys from `split`, use typed keys
captured from closures or model state, carry keys through `scan`,
`fori_loop` and `cond`, pass keys to an `@onnx_function` and return one
from it.

With [`prng_mode="threefry"`](api.md#random-numbers), the model computes
JAX's Threefry-2x32 generator from the key using integer operators. The
results of `jax.random.bits`, `split`, `fold_in` and `key` match JAX bit for
bit. Pass a single key as a `uint32` input of shape `(2,)`. The traced
function can also `vmap` over keys or seeds, and the shape of a draw may contain
symbolic dimensions. Each Threefry evaluation adds about 120 nodes. Large draws and
symbolic shapes generate counters with `Range` to avoid storing a table in the
model.

* Use `jax_threefry_partitionable=True`, the JAX default.
* Use keys from JAX's default `threefry2x32` generator. A key from another
  generator, such as `rbg` or `unsafe_rbg`, raises `NotImplementedError`.
* `BitwiseXor` and `BitwiseOr` need opset 18. Below opset 18 the export raises
  `NotImplementedError` and names the required opset.
* `split`, `fold_in` and `key` use Threefry in every mode, so the three limits above
  also apply to them in the default mode.
* Samplers that build floats from random bits, such as `uniform`, `normal`,
  `truncated_normal`, `bernoulli` and `categorical`, work from opset 18. They
  give the same samples at every opset: below opset 26 the float is assembled
  from its bits without `BitCast` (see
  [Bit Reinterpretation](#bit-reinterpretation-below-opset-26)). Scaling a uniform sample to a different interval and
  evaluating `erf_inv` for normal samples can introduce rounding differences.
* Samplers that reject and repeat, such as `gamma`, `beta` and `poisson`, export as
  ONNX `Loop` nodes.
* `multivariate_normal(method="eigh")` can return other samples of the same
  distribution, because the [sign of an eigenvector](#linear-algebra) is arbitrary.
  The default method, `"cholesky"`, returns the samples of JAX.
* CPU ONNX Runtime 1.32.0 lacks bfloat16 arithmetic kernels, so it cannot load a
  model that draws bfloat16 samples.
  See also the [kernel gaps for `randint` on older runtimes](../about/dependencies.md#onnx-runtime-kernel-gaps).

### FP16 State before ONNX Runtime 1.30

ONNX Runtime before 1.30.0 can crash while it creates a session for a file
with float16 state inputs from `to_onnx(..., state=...)`. The process ends
with a segmentation fault; no Python exception is raised. It happens with
`ORT_ENABLE_ALL`, which is the default, when such a state input is widened to
float32 right where it enters the graph. That cast comes from one of two
places:

- The runtime inserts it, because it has no float16 kernel for the node that
  reads the state. Which nodes those are depends on the runtime version:
  float16 matrix product weights crash 1.24.1 but load on 1.29.0.
- The export writes it for a computation it does in float32. The LayerNorm
  scale and bias are widened this way and crash 1.24.1 and 1.29.0.

The export does not work around either case. It has no influence on the casts
the runtime inserts, so float16 state stays unreliable on these versions
whatever the export does with its own casts. Ordinary float16 exports without
`state=` are not affected.

Any one of these loads the file:

- ONNX Runtime 1.30.0 or newer.
- `ORT_ENABLE_EXTENDED` as the graph optimization level.
- `disabled_optimizers=["FuseFp16InitializerToFp32NodeTransformer"]` when
  creating the `InferenceSession`.
- `overridable=False` on the float16 `StateInput` entries, which stores them
  as ordinary initializers; see
  [Fixed inference files](state_inputs.md#fixed-inference-files).

See [the float16 initializer optimizer](../about/dependencies.md#the-float16-initializer-optimizer-before-onnx-runtime-130)
for the cause.

### Quantized Rounding Boundaries

Small floating-point differences before integer rounding can change quantized
values, even when the integer matrix product itself is exact. Dynamic
activation quantization can therefore amplify a division difference between
JAX and ONNX Runtime. A numerical check must cover the prepared quantization
scheme as well as its integer contractions. The
[trained W8A8 example](quantized_mnist.md) uses calibrated power-of-two
activation scales and validates its complete held-out set; it does not
establish support for arbitrary Qwix recipes.

### Q/DQ Graphs

[Models quantized with lignax](quantization_qdq.md) export as `QuantizeLinear`
and `DequantizeLinear` nodes. These limits were checked on CPU ONNX Runtime
only; no other engine has been tested.

* **INT8 activations before `MaxPool` from opset 21.** ONNX Runtime 1.27 to 1.32
  fails to load such a model. `Transpose`, `Reshape`, `Squeeze`, `Unsqueeze` and
  `Slice` would fail the same way, so the export applies them before the
  quantization instead. See [If the model does not load](quantization_qdq.md#if-the-model-does-not-load).
* **INT8 weights on x86 CPUs without VNNI.** The integer kernels of ONNX
  Runtime saturate there, so an optimized session returns other values than
  JAX. See [x86 CPUs without VNNI](quantization_qdq.md#x86-cpus-without-vnni).
* **Four-bit weights with default optimizations.** When ONNX Runtime fuses a
  weight-only product into `MatMulNBits`, it can also quantize its inputs.
  Compare the default session with optimizations disabled and with explicit
  `session.qdq_matmulnbits_accuracy_level` settings `"0"` and `"1"`.
  [Fixed four-bit kernels](quantization_qdq.md#fixed-four-bit-kernels) can
  enable this fusion for additional layouts. A loop needs the initializers
  in the body itself on CPU ONNX Runtime 1.28.
* **A float convolution kernel between quantized activations.** With basic or
  higher optimization, ONNX Runtime 1.32 quantizes such a kernel itself, to INT8
  with one scale for the whole tensor, and results move away from JAX. Quantize
  the kernel in the model to choose its scales.
* **Not every product becomes an integer kernel.** `x @ kernel`,
  `jnp.tensordot`, `eqx.nn.Linear` and Flax `nnx.Linear` do, with or without a
  bias, and so does a `jnp.einsum` that is a matrix product, alone or under
  `jax.vmap`: one contracted axis, and one axis that only the second operand
  has, as in `"bhqd,bhkd->bhqk"`. Other equations export correct Q/DQ graphs that
  ONNX Runtime computes in FP32: several contracted axes, repeated labels, or a
  size-1 axis that broadcasts.
* **A kernel with one scale per input feature computes in FP32.** ONNX Runtime
  1.24 to 1.32 fuses INT8 products into integer kernels that expect one scale
  per output feature, without checking the axis, and then returns wrong values.
  The export therefore keeps such a kernel out of that fusion. A Flax
  `nnx.Linear` kernel quantized with `per_channel_linear()` as stored is such a
  kernel; see [Export a Quantized Layer](quantization_qdq.md#export-a-quantized-layer)
  for its integer form. INT8 block scales and a left operand with several
  scales also compute in FP32.
* **Loops compute on integers only what they receive unchanged.** An activation
  that is quantized before `lax.map` or `lax.scan` is quantized again inside
  the loop body, which returns the same values and lets the body use integer
  kernels. This needs one float32 scale for the whole tensor and a body that
  does not modify the array. An INT8 weight that a body closes over enters
  the loop as its integer codes and is dequantized in the body. This needs a
  `DequantizeLinear` that feeds the loop directly: a weight that is rearranged
  between its dequantization and the loop stays in FP32, and so do its
  products. ONNX Runtime has no `Loop` kernel for four-bit and two-bit state,
  so such codes enter the loop as INT8 or UINT8 and are cast back in the body.
  A four-bit kernel that the body dequantizes then computes in FP32; see
  [Fixed four-bit kernels](quantization_qdq.md#fixed-four-bit-kernels) for
  `MatMulNBits` in a loop.
* **Types without a CPU kernel.** `FLOAT4E2M1` codes and `FLOAT8E8M0` scales
  produce valid ONNX files that CPU ONNX Runtime cannot load. A BF16 result is
  dequantized in FP32 and then cast; the BF16 operators that use it are subject
  to [BF16 Operators by Opset](#bf16-operators-by-opset).
* **Narrowed activation ranges are rejected.** `QuantizeLinear` saturates to the
  full range of its code type. A range such as INT8 `[-127, 127]` raises
  `ValueError`, because an extra `Clip` would prevent integer kernels.
* **Infinities in `FLOAT8E5M2` activations.** ONNX saturates them to ±57344;
  lignax keeps them infinite.

### Execution Targets

ONNX Runtime compatibility depends on:

- the operators emitted by the export,
- the target opset,
- the ONNX Runtime version,
- the execution provider,
- whether the model is intended for Python, browser/WASM, or another deployment target.

For browser/WASM deployment, use `export_mode="web"` and the Web validation
workflow.

Reshapes that place a literal zero at an axis without a corresponding known
zero input dimension require opset 14 or newer. Earlier opsets interpret zero
as copying the input dimension at the same axis; these incompatible literal
zero placements are rejected. Aligned zero dimensions and explicit `-1` entries
retained in the emitted shape tensor keep ONNX's copy/inference semantics. If
JAX resolves an inferred size to zero before lowering, the same literal-zero
restriction applies. Use opset 14 or newer when symbolic reshape dimensions
may become zero at runtime.

Bit reinterpretation with `lax.bitcast_convert_type` uses `BitCast` from
opset 26, which needs a validator that contains the `BitCast` schema and a
runtime kernel. The minimum ONNX package, 1.20.1, contains schemas only through
opset 25, and ONNX Runtime 1.24.1 does not load opset-26 models.

### Bit Reinterpretation below Opset 26

Below opset 26, `lax.bitcast_convert_type` between a 16-, 32- or 64-bit integer
and `float16`, `bfloat16`, `float32` or `float64` of the same width exports
without `BitCast`. JAX uses it in functions such as `jnp.signbit`.

- **Integer to float.** The sign, exponent and mantissa are extracted with
  `BitShift` and `BitwiseAnd`, and the value is assembled as
  `(lead + mantissa * 2**-M) * 2**(exponent - bias)`, with the leading bit and
  the power of two read from tables indexed by the exponent. `float16` and
  `bfloat16` are assembled in `float32` and cast, which is exact.
  `BitwiseAnd` entered ONNX in opset 18; below it the export raises
  `NotImplementedError`.
- **Float to integer.** The exponent and the distance to the next number are read
  from tables, and the bits are computed from them in `float64`, where every step
  is exact.

Every finite value, subnormal, signed zero and infinity is bit-exact in both
directions. A NaN stays a NaN but loses its payload and sign, so `jnp.signbit`
of a NaN is false below opset 26. Reinterpretation between types of different
width needs opset 26 and raises `NotImplementedError` below it.

## Numerical Differences

Small numerical differences can occur across JAX and ONNX Runtime because of
implementation details, dtype handling, precision settings, or runtime kernels.

Use `allclose(...)` with tolerances appropriate for the model and dtype. For
deployment checks, validate representative inputs rather than only zero-valued
inputs.

Normalization is especially sensitive when a group has zero or near-zero
variance. JAX and ONNX runtimes can produce different floating-point residuals
while implementing the same normalization formula, and later layers may amplify
that roundoff. Use strict parity checks on representative, nonconstant inputs;
for degenerate normalization inputs, also check finiteness and apply a tolerance
specific to the model, dtype, and runtime.

### FP16 arithmetic boundaries

On the checked ONNX Runtime CPU versions, implicit half-kernel adaptations can
remove intermediate FP16 rounding. FP16 `Add`, `Sub`, and `Mul` therefore use
local FLOAT arithmetic and an explicit FP16 result cast. FP16 `rsqrt` computes
`1 / Sqrt(x)` in FLOAT and casts once at the primitive's result boundary; its
intermediate square root is not rounded to half. Inputs and shared constants
retain their source types. This does not establish universal accuracy for all
half operations or execution providers. See the measured runtime scope in
[Dependencies](../about/dependencies.md#onnx-runtime-kernel-gaps).

Checks on 2 November 2026 found that CPU JAX 0.8.1 rounds FP16 `rsqrt(65504)`
differently from JAX 0.10.2/0.12.0.1. The lowering matches the locked references
but differs from JAX 0.8.1 by one FP16 step with ONNX Runtime 1.24.1 and 1.31.0.
Numerical parity at that boundary remains **failed**.

On CPU JAX/jaxlib 0.8.1 with ONNX Runtime 1.24.1, native result bits are `7169`
and runtime bits are `7168`. The main baseline and this exporter produce
bit-identical results across the full eight-input regression with runtime
optimizations disabled and enabled. The known failed input remains recorded
separately; other inputs retain exact comparisons. This does not qualify parity
at `65504` or change the supported dependency floors.

### FP16 attention on JAX CPU

For the masked `jax.nn.dot_product_attention` regression with input shape
`(1, 4, 2, 8)`, eager JAX works on official JAX/jaxlib 0.10.2, 0.12.0.1 and
0.12.1. On 0.10.2 and 0.12.0.1, fresh CPU JIT compilation raises `ValueError`
with `The precision 'F16_F16_F32' is not supported by dot_general on CPU`, and
no warmed executable is available after that failure. JAX 0.12.1 compiles the
function on CPU, and the compiled result agrees with eager execution at
`rtol=atol=2e-3`.

The original eager-JAX/ONNX Runtime comparison remains at `rtol=atol=2e-3`,
with runtime graph optimizations disabled and enabled. The ONNX result is not
compared with a compiled reference, so qualification against all three native
references—eager, freshly compiled, and warmed—remains **unverified** for this
case. Where compilation fails, the compiler error is recorded separately and
is not a successful numerical comparison.

### Explicit matrix multiplication algorithms

CPU exports support ordinary precision tuples, `None`, and
`DotAlgorithmPreset.DEFAULT`. They also support `F16_F16_F16`, `F16_F16_F32`,
`BF16_BF16_F32`, `F32_F32_F32` and `F64_F64_F64`: the model rounds the operands to
the first types, adds in the last one, and casts the sum to the result type. Other
explicit algorithms raise `NotImplementedError`. JAX compiles `F16_F16_F32` for CPUs
from version 0.12.1. With `BF16_BF16_F32`, it does not round float32 operands on
CPUs, but the exported model does.

The checked `(2, 2)` matrix result with contraction length 2 agrees with eager,
freshly compiled, and warmed JAX and both ONNX Runtime optimization settings
on official JAX 0.10.2, 0.12.0.1 and 0.12.1 CPU. A `(1, 1)` result with the
same products and `F64_F64_F64` fails in the CPU emitter of each of them with
`ALG_DOT_F64_F64_F64`. Native execution **failed** and no warmed executable is
available. The exporter can represent the arithmetic; JAX/ONNX numerical parity
for that shape remains **unverified**.

### FP64 atan2 subnormal inputs

The checked JAX 0.10.2/0.12.0.1 CPU references agree across eager, fresh and
warmed execution, but differ from ONNX at six pairs in the full 4,265-input
FP64 `atan2(y, x)` witness. With `s` the smallest positive FP64 subnormal and
`M` the largest finite FP64 value, these are `(s, -M)`, `(s, -1)`,
`(s, s)`, `(s, -s)`, `(-s, s)` and `(-s, -s)`.

These pairs remain numerically **failed** and are outside qualified JAX parity.
The regression retains all inputs, native consensus, FP64 graph checks, NaN/Inf
and signed-zero checks. Every other pair in the witness must pass
`rtol=0, atol=4e-15` with ONNX Runtime optimizations disabled and enabled.
Exact zeros with the sign of `y` are required on the corresponding input axes
and for finite `y` with positive-infinite `x`; zeros shared by native and runtime
results must also retain their signs. The absolute tolerance can permit a
finite residual where native returns zero, so it does not promise identical
zero locations for every finite angle.
The diagnostic records the actual failing subset, including zero after a fix;
it does not emulate the native behavior or qualify numerical parity for a
failing pair. The minimum-JAX FP16 `rsqrt` failure remains a separate boundary.

### Complex numbers

The exported model computes with real and imaginary parts: `complex64` uses
FP32 and `complex128` FP64. Arithmetic, `exp`, `log`, powers, trigonometric and
hyperbolic functions, indexing, sums, products, sorting, convolutions, control
flow, Fourier transforms, `jnp.linalg.inv`, `solve`, `det`, `cholesky` and their
derivatives accept complex arrays.

Other operations raise `NotImplementedError` and name the JAX operation. Among
them are:

* `jnp.linalg.eigh`, `svd`, `qr` and `pinv`
* `jnp.max`, `jnp.min` and `jax.nn.softmax`
* `jnp.arcsin`, `arccos`, `arctan` and their hyperbolic counterparts
* `x.at[i].multiply(y)` with an array of positions `i`, unless you pass
  `unique_indices=True`

`jnp.linalg.eigvals` and `jnp.roots` export for matrices up to 2 × 2, or
polynomials up to degree 2. The order of the values can differ from JAX.

### Float64 cosine

Float32 cosine uses native ONNX `Cos`. For float64, `jnp.cos` and `lax.cos`
use the equivalent expression `1 - 2 * Sin(x / 2)²`. This supports older
ONNX Runtime CPU versions without a double-precision `Cos` kernel and avoids
losing the phase shift in `Sin(x + π/2)` for large arguments. The half-angle
formula can lose relative accuracy near cosine zeros; its regression checks
use an absolute tolerance of `2e-15` on selected finite float64 inputs, including
large arguments. NaN and infinity retain their NaN cosine results. These checks
cover ONNX Runtime CPU; validate the actual deployment provider separately.

### log1p, expm1, and related functions

ONNX has no `Log1p` or `Expm1` operator. `jnp.log1p`, `lax.log1p`,
`jnp.expm1`, `lax.expm1`, and `jax.nn.log1mexp` use compensated forms of
`Log(1 + x)` and `Exp(x) - 1`; the direct forms return zero or lose most digits
for small `|x|`. Two functions build on them. `jax.nn.log_sigmoid` uses JAX's
`min(x, 0) - log1p(exp(-|x|))`; `Log(Sigmoid(x))` returns `-inf` from `x = -20`
down on ONNX Runtime. `jnp.sinh` uses the expm1-based libm form instead of
`(Exp(x) - Exp(-x)) / 2` for every floating dtype, so it also runs on CUDA,
which has no `Sinh` kernel. `lax.sinh` keeps `Sinh` for float32 and uses the
same form for other floating dtypes, which have no ONNX Runtime float64 or
bfloat16 `Sinh` kernel. The compensated forms compute in the input dtype with
standard operators and rely on the runtime's `Log` being accurate near one.
bfloat16 is the exception: it is computed in float32 and rounded back, because
ONNX Runtime has no bfloat16 `Log` kernel; the model keeps its bfloat16 inputs
and outputs. Float16 and bfloat16 models keep their declared dtype with caller
x64 disabled or enabled. Their regression checks compare against a float64
reference: at most 8 ulp for float16, float32, and float64 sweeps with and
without graph optimizations and for every float16 input, and at most 1 ulp for
every bfloat16 input. They also cover subnormal inputs, NaN, infinities, the
`log1p` domain boundary at `-1`, and `sinh` up to its overflow threshold.
ONNX Runtime's CPU `Where` returns
`+0.0` when it selects `-0.0`, so exported `expm1(-0.0)` is `+0.0`;
`log1p(-0.0)` and `sinh(-0.0)` keep their sign. These checks cover ONNX Runtime
CPU; validate the actual deployment provider separately.

### Normalization export policy

`normalization_mode="auto"` follows a two-step policy. First, choose the
implementation with the best reproducible accuracy in a defined test
environment and lock its acceptance bounds. Then prefer a native ONNX operator
if it can replace that choice while satisfying the same bounds. Export applies
the plugin's current selection; it does not benchmark implementations for each
model. The current selection is an explicit graph for Flax NNX and Linen
GroupNorm, and Equinox, Flax NNX, and Linen RMSNorm and LayerNorm. **Fixed
comparative accuracy bounds currently cover only the selected LayerNorm cases
below.** Equivalent GroupNorm and RMSNorm bounds have yet to be established,
so the LayerNorm results must not be read as guarantees for those operators or
for other models, inputs, or hardware.

`normalization_mode="prefer_native"` requests a standard ONNX operator when
the plugin can map the operation, the builder supports the operator, and the
selected opset defines it: `LayerNormalization` from opset 17, fast-variance
`GroupNormalization` from opset 21, and `RMSNormalization` from opset 23. The
plugin falls back to its explicit graph when these conditions do not hold.
This is a representation choice: export does not measure numerical error or
fall back based on the `"auto"` accuracy limits. The selected native LayerNorm
cases have their own, looser acceptance limits in the table below. Masks,
distributed axis settings, unsupported reduction layouts, and some dtype
configurations can bypass the specialized module plugin and trace framework
operations instead.

Slow-variance GroupNorm remains explicit in every mode; native GroupNorm also
requires a supported floating dtype and a shape without statically known empty
dimensions. For symbolic dimensions that may become zero at runtime, select
`normalization_mode="force_decomposed"`. That mode chooses the explicit
primitive graph at export. Native operators can produce smaller graphs and may
be accelerated by a runtime, but they can also produce larger numerical
differences on high-offset or otherwise ill-conditioned inputs.

This choice controls the **exported graph**. A runtime may subsequently
optimize or fuse that graph. The explicit LayerNorm and RMSNorm paths square
with `Mul` instead of `Pow`; targeted tests check that ONNX Runtime does not
re-fuse these patterns into its native normalization kernels with
`ORT_ENABLE_ALL`. Other runtimes may rewrite the graphs differently. In the
tested CPU environment, the native `LayerNormalization` path has larger errors
on the selected rows with large outlier activations than the explicit graph.
GPU measurements are supplementary to the CPU acceptance gate. ONNX
`GroupNormalization` does not model Flax's negative-variance clamp or
reduction order, and deep models may amplify normalization roundoff. Validate
the chosen representation on representative inputs and the actual deployment
runtime.

ONNX Runtime 1.30 adds AVX2 kernels for native float32 LayerNorm and RMSNorm.
The LayerNorm kernel uses two-pass statistics on eligible x86 CPUs; native
accuracy therefore depends on the CPU, runtime version, and normalized width.
The selected native LayerNorm cases still exceed the explicit graph's stricter
acceptance bounds below. To measure the model-specific latency and JAX parity
tradeoff, use the [decoder benchmark](validation.md#decoder-normalization-benchmark).

The specialized explicit LayerNorm uses a two-pass variance for Equinox and
Flax NNX with `use_fast_variance=False`. Its constant-row safeguard preserves
exact centered zeros for constant rows when the computed mean is finite; the
final affine bias still applies. Fast-variance Flax NNX and Linen LayerNorm
instead follow the clamped `E[x²] - E[x]²` formula, which is sensitive to
large offsets. Flax Linen LayerNorm with `use_fast_variance=False` traces the
original JAX computation in every mode and does not use that constant-row
safeguard. It is outside the fixed comparative limits below. The specialized
explicit LayerNorm computes float16 and bfloat16 statistics in float32. For
float32 inputs, only the slow-variance reduction accumulates its squared centered
values in float64 and rounds the variance back to float32; the mean, squares,
epsilon, normalization, and affine math stay float32. This local work-dtype
choice is LayerNorm-specific and improves accuracy portability across runtime
reduction orders without guaranteeing identical results. The fixed comparisons
below cover float32 inputs;
validate other configurations for the model's inputs.

### Scope of the fixed LayerNorm limits

The [LayerNorm accuracy
test](https://github.com/enpasos/jax2onnx/blob/main/tests/extra_tests/test_layer_norm_precision.py)
exports at opset 23 and runs the same float32 inputs through ONNX Runtime's
`CPUExecutionProvider` with `ORT_ENABLE_ALL` and `ORT_DISABLE_ALL`. It uses
257 rows of 384 float32 features from `np.random.default_rng(0)`: standard
normal samples with channel 7 shifted by +1700, channel 123 by -900, and
channel 300 by +300 or -300 using the same generator. Epsilon is `1e-5`, with
the tested modules' default unit scale and zero bias. JAX x64 is disabled for
the tested functions; the independent reference uses float64. The
variants are Equinox LayerNorm, Flax NNX LayerNorm with slow or default fast
variance, and Flax Linen LayerNorm with default fast variance. For each case,
the test computes the **maximum absolute error over all outputs** against two
separate comparators: an independent float64 two-pass LayerNorm reference and
the corresponding JAX output. JAX parity therefore does not stand in for error
against the float64 reference.

The following values are **fixed acceptance limits**, not errors measured by a
particular CI run. Both limits in each row must hold for both optimization
settings:

| Export mode | LayerNorm variant | Maximum error vs. float64 reference | Maximum error vs. JAX |
| --- | --- | ---: | ---: |
| `auto`, `force_decomposed` | Equinox, Flax NNX slow variance | 4.1e-6 | 3.9e-6 |
| `auto`, `force_decomposed` | Flax NNX and Linen fast variance | 4.1e-6 | 5.8e-6 |
| `prefer_native` | Equinox, Flax NNX slow variance | 1.2e-5 | 1.2e-5 |
| `prefer_native` | Flax NNX and Linen fast variance | 1.2e-5 | 1.4e-5 |

The [GroupNorm stability
tests](https://github.com/enpasos/jax2onnx/blob/main/tests/extra_tests/test_group_norm_stability.py)
and [RMSNorm policy
tests](https://github.com/enpasos/jax2onnx/blob/main/tests/extra_tests/test_normalization_export_policy.py)
use case-specific JAX parity tolerances: for example, representative float32
GroupNorm cases use `rtol=atol=1e-5`; selected Equinox and NNX float32 RMSNorm
cases use `rtol=atol=5e-5`; and the selected float16 RMSNorm cases use
`rtol=atol=2e-3`. These checks do not compare against an independent float64
reference and do not establish fixed comparative bounds for GroupNorm or
RMSNorm.

The limits were set from measurements with ONNX Runtime 1.29 on an AMD Ryzen 9
9950X3D CPU using JAX 0.10.2 and 0.11.1, then rounded up to two significant
digits. The current lockfile's CPU accuracy jobs target Python 3.12 with JAX
and JAXLIB 0.10.2, Flax 0.12.8, and NumPy 2.4.6; and Python 3.13 with JAX and
JAXLIB 0.12.1, Flax 0.12.12, and NumPy 2.5.5. Both use Equinox 0.13.8, ONNX
1.23.2, ONNX IR 1.2.0, and ONNX Runtime 1.32.0. Each GitHub Actions accuracy
job records its actual dependency versions, runner image, and CPU hardware in
its job summary; use that record when interpreting a run. The CPU jobs are the
authoritative numerical acceptance gate. Changes to limits, reference
calculation, inputs, or test conditions require explicit justification and
before/after evidence. Tests must never derive or rewrite their own acceptance
bounds from the current run.

The opset only selects the ONNX schema contract; it does not assert support in a
particular runtime version. Validate the chosen `opset` and normalization mode
against the actual deployment runtime.

For example, [TensorRT 10.9's `GroupNormalization-21` importer](https://github.com/onnx/onnx-tensorrt/blob/d5dce67db7c2e64b07e055571f5ec06f7f254de2/onnxOpImporters.cpp#L2260-L2330)
internally uses a fixed rank-4 normalization core. Native GroupNorm export
therefore temporarily extends rank-2/3 inputs with singleton dimensions and
flattens the spatial dimensions of higher-rank inputs before restoring the
original shape. The standard `GroupNormalization` node and its channel-wise
`(C)` parameters remain visible and schema-conformant. TensorRT 10.15's newer
NormalizationV2 path does not require this physical-shape adaptation, but
parses the same rank-canonicalized models.

TensorRT's NormalizationV2 importer nevertheless has a separate correctness
defect for `GroupNormalization(num_groups=1)`: through at least TensorRT
10.16.1 it normalizes each channel independently instead of reducing over the
single group containing all channels. Use
`normalization_mode="force_decomposed"` for that TensorRT case until a fixed
version is verified; see [TensorRT #4756](https://github.com/NVIDIA/TensorRT/issues/4756)
and the still-open [onnx-tensorrt fix](https://github.com/onnx/onnx-tensorrt/pull/1052).

The ONNX schema function for native GroupNorm cannot execute zero-sized batch
or spatial dimensions in the checked runtimes. Statically known empty shapes
therefore fall back to the explicit graph even in `"prefer_native"` mode. If a
symbolic dimension may become zero at runtime, export with
`normalization_mode="force_decomposed"`.

### Integer arange on JAX 0.8.1

For an integer `dtype`, the exported `jnp.arange` follows the rule that JAX
uses from 0.8.2 on. The length comes from the original bounds, and the values
are `start + step * i` with `start` and `step` converted to the dtype first: an
integer bound wraps, a float bound saturates and is truncated toward zero.

JAX 0.8.1, the minimum supported version, passes such a call to NumPy, which
takes the step from the first two elements and rejects a bound outside the
dtype. With JAX 0.8.1 installed, `jnp.arange(0.5, 4, 0.5, dtype=jnp.int32)` is
`[0, 1, 2, 3, 4, 5, 6]` in JAX and seven zeros in the exported model, and
`jnp.arange(-3, 3.5, dtype=jnp.uint8)` raises `OverflowError` in JAX while the
model returns `[253, 254, 255, 0, 1, 2, 3]`.

On every JAX version, NaN bounds and float bounds at or beyond 2^63 are not
reproduced.

## Training Is Out of Scope

`jax2onnx` exports ONNX artifacts for inference-style execution. It does not
attempt to preserve JAX training loops, optimizer state, automatic
differentiation behavior, or Python-side training control flow. A gradient
that the exported function computes itself, for example with `jax.grad`, is
traced like any other computation. This includes gradients through `lax.scan`
and `lax.fori_loop`. Reverse-mode gradients through `lax.while_loop` are not
available, because JAX does not support them either.

## Coverage Pages

For current coverage information, see:

- [Supported Components](supported_components.md)
- [ONNX Operator Coverage](onnx_operator_coverage.md)
- [JAX LAX Coverage](jax_lax_coverage.md)
- [JAX NumPy Coverage](jax_numpy_coverage.md)
- [Flax API Coverage](flax_api_coverage.md)
- [Equinox NN Coverage](equinox_nn_coverage.md)
