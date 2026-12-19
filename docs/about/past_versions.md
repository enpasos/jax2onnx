# Past Versions

- **0.20.0** added `to_onnx(..., prng_mode="threefry")`, which reproduces
  `jax.random.bits`, `split` and `fold_in` from a key bit for bit at opset 18
  or later and builds float samples with `BitCast` from opset 26 (see
  [key-faithful random numbers](../user_guide/known_limitations.md#key-faithful-random-numbers)).
  Every `jax.image.resize` method can keep an unknown batch size, and
  `nearest`, `linear`, `cubic` and `cubic-pytorch` can compute resized sizes at
  runtime. Resizing selects the same pixels and result types as JAX and adds
  `lanczos3` and `lanczos5`. Integer `jnp.arange` keeps the length and the
  wrapped values of JAX for narrow and unsigned dtypes, and `jax.vmap` over
  nested `lax.cond` calls with a predicate per sample runs in ONNX Runtime.
  The release requires `onnx-ir>=1.2.0`, which keeps `+0.0` and `-0.0`
  attributes distinct and preserves state metadata in external tensors (see
  [why the minimum changed](dependencies.md#why-jax2onnx-requires-onnx-ir-120)).
- **0.19.2** fixed `jax.vmap` exports for dot and matrix products, outer
  products, broadcasting between samples of different ranks, Equinox layers
  and `jax.nn.standardize`. Reshapes now respect axis order, including
  Fortran-order reshapes and convolutions with a kernel per sample.
  The release also fixed complex transposes, integer matrix products,
  scalar `jnp.dot`, signed shifts, shape handling in `jnp.add` and `jnp.clip`,
  and the default argument to `jnp.select`. Each `@onnx_function` instance
  keeps its own output signature. A regression test compares mapped primitive
  exports against JAX. The release added support for JAX 0.12.1, including
  `lax.fmuladd` and the optional MaxText examples, and refreshed locked
  dependencies without changing the declared minimums. On JAX 0.12.1,
  [`jnp.modf` requires opset 26](../user_guide/known_limitations.md#sign-bit-functions-from-opset-26).
- **0.19.1**: Kept bfloat16 exports valid at the target opset: operators that
  ONNX admits for bfloat16 only from a later opset compute in float32 between
  bfloat16 values, and cases that casts cannot fix raise `NotImplementedError`
  with the required opset (see
  [bfloat16 and the ONNX operator schemas](dependencies.md#bfloat16-and-the-onnx-operator-schemas));
  exported bfloat16 window maxima and minima; made float16 LayerNorm exports
  load on ONNX Runtime before 1.30 by adapting parameter dtypes with `Cast`
  instead of `CastLike` (see
  [the float16 initializer optimizer](dependencies.md#the-float16-initializer-optimizer-before-onnx-runtime-130));
  exported `jax.nn.one_hot` as the comparison that defines it in JAX, so that
  indices outside the class range give rows of zeros; rejected `jnp.cumprod`
  and `lax.cumprod` below opset 26; typed `jax.random.bits` by the requested
  width; exported window minima taken with `lax.min`; kept
  `jax.nn.hard_swish` valid at opset 13 and RMSNorm valid below opset 18;
  documented that ONNX Runtime has no kernels for the opset-22 random
  operators; restored `scripts/emit_expect_graph.py`; and refreshed locked
  dependencies, including ONNX Runtime 1.32.0, with unchanged JAX, Flax,
  Equinox, ONNX and ONNX IR versions.
- **0.19.0**: Added `to_onnx(..., state=...)`, `StateInput` and
  `StateCaptureError` to export chosen weights and buffers as named graph
  inputs with saved defaults and caller-defined tensor metadata, with tied
  weights exported once, bit-identical defaults, `allow_unused_state=True` for
  unread declarations and `overridable=False` for fixed inference files (see
  [Model State as Inputs](../user_guide/state_inputs.md) and the
  [Equinox RoPE walkthrough](../user_guide/state_inputs_walkthrough.md));
  corrected `nnx.LinearGeneral` and Flax Linen `DenseGeneral` output layouts and
  exported layers without a bias; kept call-time `eqx.nn.Dropout` inference
  exports loadable; promoted `jnp.power` operands as JAX does, evaluated
  `jnp.stack` and `jnp.concatenate` under `jax.ensure_compile_time_eval()`,
  interpreted `axis` per sample under `vmap` for `jax.nn.softmax`,
  `jax.nn.log_softmax` and `jax.nn.one_hot`, promoted integer softmax inputs
  to floating point, and exported indexed updates under `vmap` for
  `lax.scatter` and its variants; sorted NaNs after positive infinity in
  `jnp.sort`, `jnp.argsort` and `lax.sort`
  ([#294](https://github.com/enpasos/jax2onnx/issues/294)); preserved reshape
  intermediates that are graph outputs and Max/Min broadcasts during layout
  optimization; shared stored floating weights across singleton broadcast
  views and reused constant parameter reshapes; respected the `Reshape` opset
  and literal zero dimensions; strengthened `expect_graph` attribute checks,
  required `ctx.bind_captured_arrays(...)` for captured constants and added a
  plugin discovery regression; and refreshed locked dependencies and
  documentation tools with unchanged declared minimum versions.
- **0.18.0**: Removed `enable_double_precision` from `to_onnx` and `allclose`
  (supplying any value now raises `TypeError`) and preserved the caller's JAX
  precision settings, prepared model dtypes, weak scalar promotion, constants,
  and explicit casts; shape-only inputs still default to FP32, while FP64
  models and typed inputs require preparation and validation under matching x64
  settings (see the [migration guide](../user_guide/api.md#migration-from-v0171));
  added INT8/UINT8 matrix products with INT32 accumulation, saturating
  floating-to-8-bit conversions, and integer reduction overflow semantics,
  plus a reproducible [W8A8 MNIST deployment](../user_guide/quantized_mnist.md)
  with a 73.9% smaller ONNX file and held-out accuracy changing from 97.96% to
  97.93%, while CPU inference was slower and memory use similar; preserved FP16
  arithmetic rounding, sequence and layout dtypes, improved FP64 `atan2`, cosine
  and selected pointwise convolutions, and stabilized `log1p`, `expm1`,
  `log1mexp`, related `sinh` implementations and `log_sigmoid`; corrected
  `jax.nn.dot_product_attention` mask combinations, fully masked rows and
  sequence-length handling, with FP32 logits and softmax for FP16/BF16 inputs;
  preserved dynamic keyword arguments, runtime flags, defaults and module
  instances through decorated functions and control flow, and made ONNX
  Function reuse account for model state, static configuration, weak types and
  local precision settings; supported JAX 0.12 on Python 3.13/3.14 while
  retaining the JAX 0.10.2 stack on Python 3.11/3.12; introduced typed plugin
  registration with explicit graph-value binding and diagnostics while
  retaining `register_primitive` compatibility; clarified input parameters,
  inference configuration, ONNX Runtime CPU validation and separate BF16 I/O
  validation; required opset 26 and compatible validation/runtime support for
  bit reinterpretation with `lax.bitcast_convert_type`, while same-dtype casts
  remain `Identity` at any opset; and raised the dependency minimum to
  `onnx-ir>=1.0.0`.
- **0.17.1**: Fixed positional and keyword activation options for JAX and Flax
  Linen GELU, ELU, CELU and LeakyReLU, restoring Keras GELU export and preserving
  positional CELU `alpha` ([#270](https://github.com/enpasos/jax2onnx/issues/270));
  stabilized Equinox and slow-variance Flax NNX float32 LayerNorm by accumulating
  squared centered values in float64 and rounding variance back to float32
  before epsilon, normalization and affine operations
  ([#272](https://github.com/enpasos/jax2onnx/pull/272)); strengthened normalization
  dtype checks at opsets 16 and 23, and corrected vmapped Equinox GroupNorm
  reference tolerances while retaining exact zero outputs for constant groups;
  added configurable FP16 decoder and standalone RMSNorm benchmarks with separate
  initialization, first-run and warmed timings; enabled ONNX Runtime 1.31
  ConvTranspose/BatchNorm fusion by folding eligible constant channel biases
  while preserving outputs, existing biases and padding; preserved FP16
  intermediate metadata in LinearGeneral and decoder exports when
  double-precision export is disabled; and refreshed validation tools to
  Torch 2.14.0, Black 26.5.1, mypy 2.3.1, Playwright 1.63.0 and Ruff pre-commit
  0.16.9, restoring strict documentation builds with mkdocstrings 1.0.7 and
  pymdown-extensions 12.2 compatibility.
- **0.17.0**: Added geometry-preserving input-dilated `ConvTranspose` export,
  with explicit errors for input dilation combined with non-unit
  `window_strides` and complex transposed convolutions, and rejected
  `batch_group_count > 1` in convolution lowerings;
  made GELU exports opset-aware with formula fallbacks below opset 20;
  restored JIT and gradient export compatibility with JAX 0.11.1/0.11.2;
  extended explicit normalization defaults through
  `normalization_mode="auto"`, added precision-faithful LayerNorm lowering
  and native Equinox RMSNorm at opset 23+, kept explicit RMSNorm graphs
  explicit under the tested ONNX Runtime CPU optimizations, and preserved
  NaN/infinity propagation in slow-variance LayerNorm and GroupNorm;
  improved cosine accuracy across dtypes while retaining ONNX Runtime 1.24.1
  compatibility; preserved FP16 matrix-product output types and honored
  `preferred_element_type`; added static/dynamic decoder examples and CPU
  normalization benchmarks, BF16 capability coverage, and fixed accuracy
  gates for selected float32 LayerNorm and cosine cases on both supported JAX
  stacks; and enabled CI for documentation changes, release tags, and
  manual runs with recorded commit, dependency, runner, and CPU details.
- **0.16.1**: Recorded the active `jax2onnx` producer version in exported ONNX
  metadata, including safe handling of source checkouts; hardened GitHub Actions
  with immutable action SHAs, least-privilege permissions, and Node 24-based
  checkout/setup-python releases; grouped Actions/npm dependency updates and
  rate-limited updates across Actions, Python, npm, and pre-commit while keeping
  major upgrades separate; retained JAX/JAXLIB 0.10.2 for Python 3.11/3.12 and 0.11.0 for Python
  3.13/3.14 with a CI guard for the modern stack; and refreshed validation and
  tooling to ONNX Runtime and `onnxruntime-web` 1.29.0, Playwright 1.62.1,
  pytest 9.1.1, and Ruff 0.16.4 with an explicit `E4`, `E7`, `E9`, and `F` lint
  baseline.
- **0.16.0**: Hardened the `onnx-ir` integration against 1.0.0 while retaining
  the declared `onnx-ir>=0.2.1` floor by replacing the private tape builder with
  a local adapter over public `onnx_ir.tape.Tape`, prohibiting private imports,
  and testing the required public surface; kept IR version 10 and external-data
  contracts unchanged; added `normalization_mode` (`auto`, `prefer_native`,
  `force_decomposed`) for Fast-Variance Flax GroupNorm and Flax RMSNorm;
  hardened native GroupNorm layouts, ranks, mapped axes, affine parameters, and
  empty shapes; stabilized slow-variance constant-group centering across
  Equinox and Flax; and expanded structural, checker, ONNX Runtime, dtype,
  opset, rank, symbolic-shape, function-body, and control-flow coverage and
  guidance.
- **0.15.1**: Added explicit Flax NNX convolution-padding support, batched
  `jnp.split` handling with zero-length outputs, and non-divisible Equinox
  adaptive pooling; hardened Equinox, Flax NNX, and Flax Linen normalization
  semantics across layouts, mapped batch axes, symbolic shapes, opsets, dtypes,
  and constant, near-constant, and high-offset inputs; preserved Equinox PRNG
  and batching behavior, added internal primitive lowerings, and corrected
  vmapped `while_loop` masking, captures, and initializer ownership;
  centralized opset-aware reductions with correct empty-axis, dtype, boolean,
  and fusion behavior; made IR rewrites, scatter-broadcast handling, and
  symbolic-shape metadata semantics-preserving; kept optional ORMQR discovery
  and generated-test execution portable; and expanded checker, runtime-parity,
  and structural regression coverage.
- **0.15.0**: Added deterministic continuous- and discrete-control RL policy exports for the documented inference-only `obs -> action` contract, with generated runtime-contract hooks and integrated deployment-readiness summaries covering optional shape inference, additional concrete batch sizes, output constraints, checker and strict shape-inference status, public I/O metadata, initializers, operator inventories, and dimension warnings without expanding the public API; added JAX 0.11 compatibility for `scan` flat-tree descriptors, merged `ClosedJaxpr`/`Jaxpr` behavior, relocated internal APIs, and the new `jnp.empty` lowering while retaining the declared `jax>=0.8.1` floor and Python 3.11 validation against the older JAX stack; accepted Flax 0.12.8 `out_sharding` in the NNX `LinearGeneral` monkey-patch; refreshed the validation and tooling stack to JAX `0.11.0`, Flax `0.12.8`, ONNX Runtime `1.28.0`, `onnxruntime-web` `1.27.0`, `protobufjs` `7.6.5`, and mypy `1.20.2` with Python 3.12 type checking; and made generated coverage-table updates validate every optional MaxText and MaxDiffusion target before writing, with explicit `--allow-removals` support for intentional deletions.
- **0.14.1**: Added targeted Opset 27 coverage by preserving the Opset 23 default while using native FP16/BF16 `Range` for `opset=27` exports and keeping older exports on the cast fallback, including new JAX 0.10 resize methods where the ONNX mapping is exact; centralized JAX internal API compatibility in a package-level compatibility layer, migrating direct `jax.core` / `jax.extend.core` usage across converter and plugin code and guarding `Literal` resolution across JAX layout differences so JAX internal API moves are handled in one place; validated declared lower bounds in CI by raising the installable minimum JAX version to `0.8.1` for Flax/NNX `0.12.1` compatibility, adding a minimum-dependency workflow job, and covering the lower-bound installer with focused tests; and refreshed the documented validation stack to JAX `0.10.2`, Equinox `0.13.8`, ONNX `1.22.0`, and ONNX Runtime `1.27.0`.
- **0.14.0**: Added browser/WASM deployment support through `export_mode="web"`, self-contained ONNX artifacts, `allclose_onnxruntime_web(...)`, Node.js and Chrome validation scripts, smoke/full Web runtime gates, and Browser/WASM documentation; hardened Web-facing shape/runtime parity cases including broadcast metadata, attention metadata, and JAX sort NaN ordering through ONNX `TopK`; expanded BF16 export confidence with Linen pool-add fixes plus capability-matrix coverage across representative JAX NumPy and Flax Linen operations; fixed JAX and Flax NNX SiLU/Swish exports with ONNX `Swish` emission for opset 24+; and refreshed the documented validation stack to JAX `0.10.1`, Equinox `0.13.8`, ONNX Runtime `1.26.0`, and documented `onnxruntime-web` versions.
- **0.13.1**: Made the IR-only converter easier to test and maintain by splitting the pipeline into focused phases and sharing lowering dispatch across conversion, ONNX Functions, control-flow subgraphs, and nested JAXPRs; added stronger guardrails for output binding, plugin metadata, input validation, nested-JAXPR errors, constant folding, stacktrace metadata, and primitive-call recording; tightened converter utilities, typing coverage, optimizer pass handling, NCHW layout adaptation, function-body handling, and `@onnx_function` registration; expanded regression tests for these paths; and moved maintainer-only workflows out of public docs.
- **0.13.0**: Updated the supported stack to JAX `0.10.0`, Flax `0.12.7`, Equinox `0.13.7`, and `onnx-ir` `0.2.1`; refreshed GPT-OSS compatibility; expanded attention export support; improved dtype fidelity across common array, indexing, bitwise, shift, and `iota` paths; broadened generated coverage for JAX, Flax Linen/NNX, and Equinox; added or hardened lowerings for NumPy, LAX, control flow, gather/scatter, sort/top-k, split, reduce, and small static linear algebra cases; and improved coverage documentation and consistency checks.
- **0.12.5**: Added lightweight MaxDiffusion UNet example coverage with an optional `maxdiffusion` dependency group and `run_all_checks.sh` integration; strengthened numeric validation for static resize exports, including exact small opset 9 linear resize weights and nearest-neighbour antialias parity; and fixed symbolic/dynamic index-path exports for `lax.slice`, `gather`, `iota`, `rev`, and reflect-padding `nnx.Conv` paths.
- **0.12.4**: Expanded attention coverage across Equinox and Flax NNX by exporting `eqx.nn.MultiheadAttention`, grouped-query `nnx.dot_product_attention` / `nnx.MultiHeadAttention`, and XSA-style attention blocks via native ONNX `Attention` on opset >= 23 with fallback paths for older opsets; and aligned Flax NNX `nnx.Conv` special padding export with upstream handling for `REFLECT`, `CIRCULAR`, and `CAUSAL`.
- **0.12.3**: Centralized autodiff registration/backfill utilities with explicit forwarding allowlists/blocklists and conversion-time transpose backfill controls; enforced JVP-to-transpose coverage policy while preserving explicit overrides; added framework guard tests plus `linear_transpose` regression coverage; completed strict typing cleanup across JAX plugin modules; refreshed `while_loop` structural/docs coverage; and updated documented JAX to `0.9.1`.
- **0.12.2**: Hardened performance and CI with a unified `scripts/run_all_checks.sh` flow, `pytest-xdist`, and faster full-check runtime (~9:38 -> ~3:30), while running full MaxText checks on Python 3.12; made MaxText setup/discovery more deterministic (`JAX2ONNX_MAXTEXT_SRC`, model selection, pinned checkout handling); expanded primitive coverage with 141 new plugin modules across `jax.lax` (+42), `jax.nn` (+12), `jax.numpy` (+68), Flax NNX (+6), and Equinox NN (+13); broadened LAX/NN lowerings and fixed `reduce`/`reduce_window` reducer lambda, `scan` graph-check, and reduction-pattern edge cases; refreshed coverage guides/scripts and MkDocs navigation; expanded Flax NNX (`combine_masks`, `flip_sequences`, `glu`, `hard_tanh`, `linear`, `log_sigmoid`, `lora`) plus Equinox NN coverage (pooling, normalization, embedding, recurrent, sequential, `prelu`, spectral/weight norm); and updated tooling/dependency docs for `onnx-ir 0.2.0`.
- **0.12.1**: Added configurable ONNX graph I/O names (`input_names` / `output_names`) for `to_onnx(...)`; expanded plugin coverage across `jax.lax`, `jax.nn`, `jax.numpy`, `jax.random`, Flax Linen/NNX, Equinox, and `dm_pix` (including `space_to_depth`, `prelu`, `lax.atan2`, and `lax.complex`); unblocked newer MaxText exports with `lax.triangular_solve` plus ORT-compat fixes; hardened converter/runtime edge cases (reduce, sort/topk, reshape, scatter); introduced autogenerated ONNX operator coverage docs/script; and refreshed the dependency stack (JAX `0.9.0.1`, Flax `0.12.4`, Equinox `0.13.4`, onnx-ir `0.1.16`, onnx `1.20.1`, onnxruntime `1.24.2`).
- **0.12.0**: Added NCHW boundary layout controls (`inputs_as_nchw` / `outputs_as_nchw`) for `to_onnx(...)` and `allclose(...)`, expanded coverage for `dm_pix.depth_to_space` and NNX residual/depth-to-space regressions, added `jax.numpy.mean -> ReduceMean`, stabilized symbolic `dim_as_value` and dynamic reshape folding (CLIP/MaxText paths), introduced opset >= 23 Attention/RotaryEmbedding with opset 23 as default, fixed gather/scatter regression cases (including `vmap(dynamic_slice_in_dim)` indexing), and refreshed compatibility floors (Python 3.11-3.14, `onnx`, `onnxruntime`, `dm-pix`).
- **0.11.2**: Replaced custom `ir_clone` logic with native `onnx-ir` `Graph.clone()`; unified the optimization pipeline around standard `onnx-ir` passes by removing redundant custom pass machinery; and hardened MaxDiffusion exports by fixing environment-dependent `UnboundLocalError` failures and correcting type annotations.
- **0.11.1**: Added a comprehensive MaxText model family example stack (DeepSeek, Gemma, GPT-3, Kimi, Llama, Mistral, Qwen) with stubbed dependencies and new primitives; stricter subgraph cleanup now produces cleaner, more minimal ONNX graphs.
- **0.11.0**: Initial Flax Linen support: core layers, activation coverage, attention stack, recurrent stack, and Linen examples (MLP/CNN/Sequential); modernized IR optimization pipeline: standard `onnx_ir` CSE pass adoption, removed legacy helpers/getattr patterns, and simplified tests with direct graph iteration.
- **0.10.4**: Fixed `vmap` batching for `jax.numpy.reshape`/`transpose` and other `jax.numpy` primitives; refactored the IR optimizer to use `onnx-ir` public APIs (`value.consumers()`, `graph.remove()`); added Common Subexpression Elimination (CSE) and Constant Lifting passes to `ir_optimizations.py`; added GitHub Actions CI for automated testing.
- **0.10.3**: Added a Flax/NNX DINOv3 VisionTransformer example stack (`plugins/examples/nnx/dinov3.py`) with deterministic rng helpers, rotary cache capture, and expect_graph coverage across ViT variants; introduced Equinox→NNX parity testing for DINOv3 (weight copy + forward check) to keep the Equinox and Flax paths aligned; example registry keys are now context-aware (`context::component`) with override warnings to avoid collisions between example stacks; documented NNX DINO exports (static/dynamic batch) and kept generated ONNX artifacts out of git via a dedicated `.gitignore`.
- **0.10.2**: Added the GPT-OSS export stack (Equinox + Flax/NNX reference modules, parity harnesses, exporter scripts, docs); new primitive coverage for `lax.top_k`, `lax.rsqrt`, and Equinox `RMSNorm`; masked softmax lowers `where`-masked calls to Softmax + Where while zeroing masked positions; scatter ops in `cond`/`scan` now preserve ONNX-compliant initializers/types via refreshed index helpers (fixing Issue #139); strengthened symbolic-dimension handling via DimExpr/shape-polynomial helpers to stabilize broadcast/loop/gather shapes; IR return-mode/input_param materialization fixed and legacy `serde_onnx` removed for deterministic IR-only outputs; tightened typing with shared `typing_support` protocols and helper scripts (`check_typing.sh`, `report_rng_traces.py`); dependency stack bumped to JAX 0.8.1 / Flax 0.12.1 with matching NNX plugin updates.
- **0.10.1**: Introduced complex-number support with a unified packed layout (`[..., 2]`) and broad plugin coverage (elementwise, conjugation, dot_general/matmul/conv, FFT via DFT); added stacktrace metadata toggles (`pkg.jax2onnx.callsite` / `pkg.jax2onnx.plugin`); enabled an Einsum fallback for `lax.dot_general`; tightened `lax.broadcast_in_dim` determinism (always emit Expand, preserve loop extent metadata); and rebuilt `lax.reduce_window_sum` using a Conv-based lowering covering strides, dilation, integer operands, and static base dilation.
- **0.10.0**: Expanded Equinox DINO exporter (new `equinox/eqx/nn` plugins and example), introduced shared lowering helpers (`_axis0_utils`, `_loop_extent_meta`, `jax/lax/gather_compile`, `jax/lax/gather_helpers`, `jax/image/resize`, `jax/numpy/outer`), refreshed control-flow and scatter/gather implementations, added `@onnx_function(unique=True)`, refactored the IR builder (`clone_graph`, live proxies), and bumped dependencies to JAX 0.8.0 / onnx-ir 0.1.11.
- **0.9.0** migrates from the ONNX proto builder to `onnx_ir`, adds a `return_mode` (`proto` / `ir` / `file`), and updates dependencies to JAX **0.7.2**, Flax **0.12.0**, Equinox **0.13.2**, onnx-ir **0.1.10**, and onnx **1.19.1**.
- **0.8.1** adds N-D `lax.dynamic_update_slice` with negative-index handling, sharpens grad/VJP paths for `jnp.cumsum`, introduces `lax.add_any` and the `lax.pow`/`jnp.power`/`jnp.pow` family with improved `lax.scan` dtype propagation, and supports `eqx.nn.Linear(use_bias=False)`.
- **0.8.0** adds initial Equinox support (`eqx.dropout`, `eqx.layer_norm`, `eqx.linear`, plus an `MlpExample`), stabilizes SSA/shape handling across `lax.scan` and `lax.fori_loop` to prevent dtype leaks, improves dtype propagation in `lax.gather` and `lax.concatenate`, and adds plugin support for `lax.pad`.
- **0.7.5** fixes tests for functions without arguments, adds support for `lax.bitwise_not`, `lax.clamp`, `lax.ge`, `jnp.clip`, `lax.rev`, and enhances support for `nnx.dot_product_attention`, `nnx.conv`, `nnx.batch_norm`, `lax.mul`, `lax.reduce_max`, `lax.scan`, `lax.slice`, `lax.while_loop`, `nn.gelu`, `jnp.arange`, `jnp.cumsum`, `jnp.select`, `jnp.where`, and `jnp.concatenate`.
- **0.7.4** adds support for `lax.cumsum` and `jnp.cumsum`, and improves `lax.scatter`.
- **0.7.3** improves polymorphism handling for transformers.
- **0.7.2** adds support for `jnp.split`, `lax.split`, `lax.logistic`, includes an example for `nnx.GRUCell`, and improves `lax.scatter` and `lax.while_loop`.
- **0.7.1** fixes a numeric equivalence bug in the test system, and adds support for `core.custom_jvp_generic`, `eqx.identity`, `jnp.select`, `jnp.stack`, `jnp.unstack`, `lax.select`, plus multiple `nn.*` activations (`identity`, `celu`, `elu`, `gelu`, `relu`, `leaky_relu`, `mish`, `selu`, `sigmoid`, `soft-sign`, `softmax`, `truncated_normal`).
- **0.7.0** introduces a GPT-2 example based on [nanoGPT](https://github.com/karpathy/nanoGPT/blob/master/model.py) with ONNX function support and attention masking, adds support for `jnp.concatenate`, `jnp.take`, `nnx.Embed`, and starts hosting ONNX models on Hugging Face.
- **0.6.5** improves support for `nnx.batch_norm`, `nnx.group_norm`, `nnx.layer_norm`, `nnx.rms_norm`, `lax.broadcast_in_dim`, `lax.cond`, `lax.fori_loop`, `lax.integer_pow`, `lax.scan`, `lax.scatter`, `lax.scatter_add`, `lax.scatter_mul`, and `lax.while_loop`; and adds support for `lax.and`, `lax.rem`, and `lax.remat2`.
- **0.6.4** improves support for `lax.scatter_mul`.
- **0.6.3** applies double-precision fixes for `lax.fori_loop` and `lax.while_loop`, and fixes bugs in `lax.scan` and `jnp.where`.
- **0.6.2** fixes bugs in `nnx.conv` and `lax.reshape`, and adds the `jnp.prod` primitive.
- **0.6.1** improves support for `lax.cond` and `lax.select_n`, introduces new primitives (`lax.reduce_and`, `lax.reduce_or`, `lax.reduce_prod`, `lax.reduce_xor`), and adds examples for `jnp.select` and `jnp.sort`.
- **0.6.0** introduces the `enable_double_precision` parameter (default `False`) to support physics simulations and enhances `lax.scatter` handling.
- **0.5.2** adds support for `jnp.where`, `jnp.arange`, and `jnp.linspace`.
- **0.5.1** expands subgraph coverage for `lax.while_loop`, `lax.cond`, `lax.fori_loop`, and `lax.scan`.
- **0.5.0** improves dynamic batch handling via [shape polymorphism](https://docs.jax.dev/en/latest/export/shape_poly.html) and adds `jnp.sign`, `jnp.abs`, and `jnp.iota`.
- **0.4.4** adds `lax.cos`, `lax.cosh`, `lax.sin`, `lax.sinh`, and `lax.scatter` support.
- **0.4.3** fixes ONNX validation for JAX callable outputs and cleans up newly exposed tests.
- **0.4.2** cleans up and fixes the initial ONNX function release.
- **0.4.1** introduces ONNX functions via the `@onnx_function` decorator, creating function instances directly in the call graph.
- **0.3.2** relaxes the minimum Python version to 3.10.
- **0.3.0** streamlines plugin registration and custom primitive integration.
- **0.2.0** (first PyPI release) rebases on `jaxpr`, improving usability and adding low-level `lax` components.
- **0.1.0** (initial approach, not released to PyPI) exports early `nnx` components and examples including a vision transformer.
