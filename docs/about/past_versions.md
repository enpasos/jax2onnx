# Past Versions

This page lists the most important changes of each version. A version number links
to the complete release notes. The [Roadmap](roadmap.md) describes the current
version.

## 0.23

**[0.23.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.23.0)**, December 2026

- Weights, nodes and calls of functions have
  [the names of the program](../user_guide/readable_models.md), for example
  `encoder.kernel` instead of `const_0`.
- A call of an [`@onnx_function`](../user_guide/onnx_functions.md) computes what JAX
  computes at that moment, also if a weight changes between two calls. Lambdas, methods
  and transformed classes can be ONNX functions. Arguments and results can be any pytree.
- Transformations of Flax NNX such as `nnx.jit`, `nnx.scan` and `nnx.cond` work inside a
  model.
- The inputs and outputs of a model can be pytrees, for example a dictionary or an
  `nnx.State`. Random keys can be inputs.
- `to_onnx` raises `UnfaithfulExportError` if a model would lose a change of its
  variables.
- Corrected five kinds of programs that exported without an error but gave other results
  than JAX. The [release notes](https://github.com/enpasos/jax2onnx/releases/tag/v0.23.0)
  list the models to export again.
- `python -m jax2onnx.validation` checks an installation: it exports small models and
  compares them with JAX. `allclose` can run a model in Node.js, Chromium, Firefox or
  WebKit.
- Models need fewer nodes, mainly to read parts of an array.
- `pip install jax2onnx` no longer installs `netron`, `einops` and `huggingface-hub`.

## 0.22

**[0.22.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.22.0)**, December 2026

- Corrected many programs that exported without an error but gave other results than JAX.
  The [release notes](https://github.com/enpasos/jax2onnx/releases/tag/v0.22.0) list the
  models to export again.
- The [names of outputs](../user_guide/api.md#names-of-inputs-and-outputs) follow from the
  result of the function, for example `out_0`, and no longer from the last operation.
- `jnp.linalg.inv`, `solve`, `slogdet`, `svd`, `eigh` and `qr` work for matrices of every
  known size.
- Sorting, `jnp.split`, `lax.top_k`, and convolutions and windows with `padding="SAME"`
  work along axes of unknown size.
- `jax.grad` and `jax.vmap` reach into `jax.jit`, `lax.scan`, `lax.cond` and
  `jax.checkpoint`.
- Operations without a plugin export if JAX computes them with other operations, for
  example the solvers of Lineax and Diffrax.
- An export needs only the libraries that the model uses, and the first one starts several
  seconds earlier.
- Requires a JAX version
  [before 0.12.2](dependencies.md#jax-0122-does-not-work-with-flax-01212).

## 0.21

**[0.21.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.21.0)**, December 2026

- Added the export of
  [models quantized with lignax](../user_guide/quantization_qdq.md). ONNX Runtime can
  compute their matrix products with integers.
- `jax.vmap` over `lax.scan` or `lax.map` works if the batch size and the number of
  steps differ.
- Added gradients through `lax.scan` and `lax.fori_loop`.
- Samplers with `prng_mode="threefry"` work from opset 18. Keys from `jax.random.key`
  can be split, indexed and passed through loops and functions.
- Added two Hamiltonian Monte Carlo samplers in plain JAX as
  [examples](../user_guide/examples.md).

## 0.20

**[0.20.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.20.0)**, December 2026

- Added `prng_mode="threefry"`, which reproduces the
  [random numbers of JAX](../user_guide/api.md#random-numbers) from a key.
- `jax.image.resize` accepts a variable batch size, can compute sizes at run
  time, and supports `lanczos3` and `lanczos5`.
- Integer `jnp.arange` has the same length and values as in JAX for all integer
  types.
- `jax.vmap` over nested `lax.cond` calls runs in ONNX Runtime.
- Requires [ONNX IR 1.2.0](dependencies.md#why-jax2onnx-requires-onnx-ir-120).

## 0.19

**[0.19.2](https://github.com/enpasos/jax2onnx/releases/tag/v0.19.2)**, December 2026

- Fixed `jax.vmap` over matrix products, outer products, broadcasts, Equinox
  layers and `jax.nn.standardize`.
- Fixed reshapes in Fortran order, convolutions with a kernel per example, complex
  transposes, integer matrix products, signed shifts, `jnp.add`, `jnp.clip` and
  `jnp.select`.
- Each instance of an `@onnx_function` has its own output types and shapes.
- Added support for JAX 0.12.1.

**[0.19.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.19.1)**, November 2026

- Models with `bfloat16` only contain operators that
  [allow this type](dependencies.md#bfloat16-and-the-onnx-operator-schemas) at the
  target opset.
- LayerNorm in `float16` loads in ONNX Runtime before 1.30.
- `jax.nn.one_hot` returns zeros for an index outside the range.
- `jnp.cumprod` and `lax.cumprod` raise an error below opset 26.
- Fixed `hard_swish` at opset 13, RMSNorm below opset 18, window minima and
  `jax.random.bits` with a given width.

**[0.19.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.19.0)**, November 2026

- Added `to_onnx(..., state=...)`, which exports weights and buffers as
  [named inputs](../user_guide/state_inputs.md).
- Fixed the output layout of `nnx.LinearGeneral` and Linen `DenseGeneral`, and
  both layers without bias.
- `jnp.power` and the softmax functions convert the types of their inputs like
  JAX.
- `jnp.sort`, `jnp.argsort` and `lax.sort` place NaN after infinity
  ([#294](https://github.com/enpasos/jax2onnx/issues/294)).
- Fixed `jax.vmap` over softmax, `one_hot` and `lax.scatter`.
- Layout optimization keeps intermediate values that are outputs of the model.

## 0.18

**[0.18.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.18.0)**, November 2026

- **Breaking change:** Removed `enable_double_precision`. The settings of JAX now
  determine the precision. See the
  [migration guide](../user_guide/api.md#migration-from-v0171).
- Added matrix products in `int8` and `uint8`, and the
  [quantized MNIST example](../user_guide/quantized_mnist.md).
- Improved the accuracy of `float16` arithmetic, `log1p`, `expm1`, `sinh`,
  `log_sigmoid`, and of `atan2` and cosine in `float64`.
- Fixed the masks and sequence lengths of `jax.nn.dot_product_attention`.
- Calls share an [ONNX Function](../user_guide/onnx_functions.md) only if their
  state, configuration and precision agree.
- Added support for JAX 0.12 on Python 3.13 and 3.14.
- Added typed registration of plugins.
- Requires ONNX IR 1.0.0.

## 0.17

**[0.17.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.17.1)**, October 2026

- Fixed the options of GELU, ELU, CELU and LeakyReLU, so that the GELU of Keras
  can be exported again ([#270](https://github.com/enpasos/jax2onnx/issues/270)).
- Improved the accuracy of LayerNorm in `float32`
  ([#272](https://github.com/enpasos/jax2onnx/pull/272)).
- ONNX Runtime 1.31 can fuse transposed convolutions with batch normalization.

**[0.17.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.17.0)**, September 2026

- Convolutions with a dilated input are exported as `ConvTranspose`. Unsupported
  combinations raise an error.
- `normalization_mode="auto"` keeps the accuracy of JAX for LayerNorm and RMSNorm,
  and uses native operators where possible.
- GELU works below opset 20.
- Matrix products keep `float16` results and respect `preferred_element_type`.
- Improved the accuracy of cosine.
- Restored compatibility with JAX 0.11.1 and 0.11.2.

## 0.16

**[0.16.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.16.1)**, August 2026

- Exported models name the version of jax2onnx that created them.
- GitHub Actions run with fixed versions and minimal permissions.

**[0.16.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.16.0)**, August 2026

- Added `normalization_mode` for GroupNorm and RMSNorm of Flax.
- Normalization of constant inputs is numerically stable.
- Added support for ONNX IR 1.0.0.

## 0.15

**[0.15.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.15.1)**, August 2026

- Added explicit padding of Flax NNX convolutions, `jnp.split` with batches and
  empty parts, and Equinox adaptive pooling for sizes that do not divide evenly.
- Fixed normalization layers for further layouts, batch axes, opsets and dtypes.
- Fixed `jax.vmap` over `lax.while_loop`, and reductions over empty axes.

**[0.15.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.15.0)**, July 2026

- Added exports of [RL policies](../user_guide/rl_policy_deployment.md) with
  continuous and discrete actions.
- Added support for JAX 0.11 and Flax 0.12.8.

## 0.14

**[0.14.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.14.1)**, June 2026

- Added `Range` for `float16` and `bfloat16` at opset 27.
- Added resize methods of JAX 0.10.
- Requires JAX 0.8.1.

**[0.14.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.14.0)**, May 2026

- Added `export_mode="web"` and validation
  [in the browser](../user_guide/browser_wasm.md).
- Added more `bfloat16` operations.
- SiLU uses the operator `Swish` from opset 24.

## 0.13

**[0.13.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.13.1)**, May 2026

- Divided the converter into separate phases, with stricter checks of plugins and
  inputs.

**[0.13.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.13.0)**, April 2026

- Added support for JAX 0.10, Flax 0.12.7 and Equinox 0.13.7.
- Array, index, bit and shift operations keep the dtype of JAX.
- Added functions from `jax.lax` and `jax.numpy`, including linear algebra for
  small matrices.

## 0.12

**[0.12.5](https://github.com/enpasos/jax2onnx/releases/tag/v0.12.5)**, April 2026

- Added the [MaxDiffusion](../user_guide/sota_examples/maxdiffusion.md) example.
- Fixed resizing to fixed sizes, and variable dimensions in `lax.slice`, `gather`,
  `iota`, `rev` and `nnx.Conv`.

**[0.12.4](https://github.com/enpasos/jax2onnx/releases/tag/v0.12.4)**, March 2026

- Attention layers of Equinox and Flax NNX use the operator `Attention` from
  opset 23.
- Added the paddings `REFLECT`, `CIRCULAR` and `CAUSAL` of `nnx.Conv`.

**[0.12.3](https://github.com/enpasos/jax2onnx/releases/tag/v0.12.3)**, March 2026

- Unified the differentiation rules of the plugins.
- Added strict type checks for the JAX plugins.

**[0.12.2](https://github.com/enpasos/jax2onnx/releases/tag/v0.12.2)**, February 2026

- Added 141 plugins for `jax.lax`, `jax.nn`, `jax.numpy`, Flax NNX and Equinox.

**[0.12.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.12.1)**, February 2026

- Added `input_names` and `output_names`.
- Added plugins such as `space_to_depth`, `prelu`, `lax.atan2`, `lax.complex` and
  `lax.triangular_solve`.
- Added support for JAX 0.9.

**[0.12.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.12.0)**, February 2026

- Added `inputs_as_nchw` and `outputs_as_nchw`.
- Opset 23 is the default, with the operators `Attention` and `RotaryEmbedding`.

## 0.11

**[0.11.2](https://github.com/enpasos/jax2onnx/releases/tag/v0.11.2)**, January 2026

- The optimizer uses the standard passes of ONNX IR.
- Fixed exports of MaxDiffusion.

**[0.11.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.11.1)**, January 2026

- Added the [MaxText](../user_guide/sota_examples/maxtext.md) examples.

**[0.11.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.11.0)**, December 2025

- Added Flax Linen: basic layers, activations, attention and recurrent cells.

## 0.10

**[0.10.4](https://github.com/enpasos/jax2onnx/releases/tag/v0.10.4)**, December 2025

- Fixed `jax.vmap` over `jnp.reshape`, `jnp.transpose` and other functions.
- The optimizer removes repeated computations.

**[0.10.3](https://github.com/enpasos/jax2onnx/releases/tag/v0.10.3)**, December 2025

- Added the [DINOv3 example](../user_guide/sota_examples/dinov3/nnx_exports.md) in
  Flax NNX.

**[0.10.2](https://github.com/enpasos/jax2onnx/releases/tag/v0.10.2)**, December 2025

- Added the
  [GPT-OSS example](../user_guide/sota_examples/gpt_oss/getting_weights.md).
- Added `lax.top_k`, `lax.rsqrt`, `eqx.nn.RMSNorm` and softmax with a mask.
- Fixed scatter operations in `lax.cond` and `lax.scan`.

**[0.10.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.10.1)**, November 2025

- Added [complex numbers](../user_guide/known_limitations.md#complex-numbers) and
  [stack trace metadata](../user_guide/stacktrace_metadata.md).

**[0.10.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.10.0)**, October 2025

- Added the DINOv3 example in Equinox.
- Added `@onnx_function(unique=True)`.

## 0.9

**[0.9.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.9.0)**, October 2025

- The converter uses ONNX IR instead of protobuf objects and needs less memory.
- Added `return_mode`.

## 0.8

**[0.8.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.8.1)**, September 2025

- Added `lax.dynamic_update_slice` for any number of dimensions, `lax.pow`,
  `jnp.power`, and Equinox linear layers without bias.

**[0.8.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.8.0)**, August 2025

- Added the first Equinox layers: dropout, LayerNorm and linear.
- Added `lax.pad`.
- Fixed shapes and dtypes in `lax.scan` and `lax.fori_loop`.

## 0.7

**[0.7.5](https://github.com/enpasos/jax2onnx/releases/tag/v0.7.5)**, August 2025

- Added `lax.bitwise_not`, `lax.clamp`, `lax.ge`, `lax.rev` and `jnp.clip`.
- Extended attention, convolution, batch normalization, loops and other functions.

**[0.7.4](https://github.com/enpasos/jax2onnx/releases/tag/v0.7.4)**, August 2025

- Added `lax.cumsum` and `jnp.cumsum`.

**[0.7.3](https://github.com/enpasos/jax2onnx/releases/tag/v0.7.3)**, July 2025

- Improved variable dimensions in transformers.

**[0.7.2](https://github.com/enpasos/jax2onnx/releases/tag/v0.7.2)**, July 2025

- Added `jnp.split`, `lax.split`, `lax.logistic` and an example with
  `nnx.GRUCell`.

**[0.7.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.7.1)**, July 2025

- Added `jnp.select`, `jnp.stack`, `jnp.unstack`, `lax.select`, functions with a
  custom JVP rule, and many activation functions.
- Fixed the numeric comparison in the tests.

**[0.7.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.7.0)**, July 2025

- Added a GPT-2 example based on
  [nanoGPT](https://github.com/karpathy/nanoGPT/blob/master/model.py).
- Added `jnp.concatenate`, `jnp.take` and `nnx.Embed`.
- Published the exported models on Hugging Face.

## 0.6

**[0.6.5](https://github.com/enpasos/jax2onnx/releases/tag/v0.6.5)**, June 2025

- Added `lax.and`, `lax.rem` and `lax.remat2`.
- Improved the normalization layers of Flax NNX, loops, conditions and scatter
  operations.

**[0.6.4](https://github.com/enpasos/jax2onnx/releases/tag/v0.6.4)**, June 2025

- Improved `lax.scatter_mul`.

**[0.6.3](https://github.com/enpasos/jax2onnx/releases/tag/v0.6.3)**, June 2025

- Fixed `float64` in `lax.fori_loop` and `lax.while_loop`.
- Fixed `lax.scan` and `jnp.where`.

**[0.6.2](https://github.com/enpasos/jax2onnx/releases/tag/v0.6.2)**, June 2025

- Added `jnp.prod`.
- Fixed `nnx.Conv` and `lax.reshape`.

**[0.6.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.6.1)**, June 2025

- Added `lax.reduce_and`, `lax.reduce_or`, `lax.reduce_prod` and
  `lax.reduce_xor`.
- Improved `lax.cond` and `lax.select_n`.

**[0.6.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.6.0)**, May 2025

- Added `enable_double_precision`, which version 0.18.0 removed again.
- Improved `lax.scatter`.

## 0.5

**[0.5.2](https://github.com/enpasos/jax2onnx/releases/tag/v0.5.2)**, May 2025

- Added `jnp.where`, `jnp.arange` and `jnp.linspace`.

**[0.5.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.5.1)**, May 2025

- Extended `lax.while_loop`, `lax.cond`, `lax.fori_loop` and `lax.scan`.

**[0.5.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.5.0)**, May 2025

- Variable batch sizes use the
  [shape polymorphism](https://docs.jax.dev/en/latest/export/shape_poly.html) of
  JAX.
- Added `jnp.sign`, `jnp.abs` and `jnp.iota`.

## 0.4

**[0.4.4](https://github.com/enpasos/jax2onnx/releases/tag/v0.4.4)**, April 2025

- Added `lax.cos`, `lax.cosh`, `lax.sin`, `lax.sinh` and `lax.scatter`.

**[0.4.3](https://github.com/enpasos/jax2onnx/releases/tag/v0.4.3)**, April 2025

- Fixed the comparison of the outputs with JAX.

**[0.4.2](https://github.com/enpasos/jax2onnx/releases/tag/v0.4.2)**, April 2025

- Fixed ONNX Functions for modules without parameters.
- Removed `save_onnx`.

**[0.4.1](https://github.com/enpasos/jax2onnx/releases/tag/v0.4.1)**, April 2025

- Added ONNX Functions with the decorator `@onnx_function`.

## 0.3

**[0.3.2](https://github.com/enpasos/jax2onnx/releases/tag/v0.3.2)**, April 2025

- Lowered the minimum Python version to 3.10.

**[0.3.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.3.0)**, March 2025

- Simplified the registration of plugins.

## 0.2

**[0.2.0](https://github.com/enpasos/jax2onnx/releases/tag/v0.2.0)**, March 2025

- First version on PyPI. The export is based on the JAXPR.
- Added functions from `jax.lax`.

## 0.1

**0.1.0**, March 2025, not published on PyPI

- Exported first Flax NNX modules, including a vision transformer.
