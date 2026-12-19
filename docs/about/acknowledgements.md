# Acknowledgements

## Special Thanks

✨ **[@yutomi7a](https://github.com/yutomi7a)** for exports that reproduce `jax.random` from the key ([#331](https://github.com/enpasos/jax2onnx/pull/331), [#336](https://github.com/enpasos/jax2onnx/pull/336)), for gradients through `lax.scan` and `lax.fori_loop` ([#339](https://github.com/enpasos/jax2onnx/pull/339)), for a Hamiltonian Monte Carlo example ([#342](https://github.com/enpasos/jax2onnx/pull/342)), and for finding and fixing an export bug in `jnp.arange` with integer dtypes ([#326](https://github.com/enpasos/jax2onnx/pull/326)).

✨ **[@danielkwalsh](https://github.com/danielkwalsh)** for finding and fixing a correctness bug in `jax.vmap` exports ([#318](https://github.com/enpasos/jax2onnx/pull/318)).

✨ **[@andife](https://github.com/andife)** for a thoughtful series of contributions strengthening export provenance, GitHub Actions security, and dependency maintenance.

✨ **[@clementpoiret](https://github.com/clementpoiret)** for initiating Equinox support, later returning to help harden the integration, for [Equimo](https://github.com/clementpoiret/equimo), which brings modern vision models—such as [DINOv3](https://ai.meta.com/dinov3/)—to JAX/Equinox, for steering [#290](https://github.com/enpasos/jax2onnx/discussions/290) to model state as named inputs and to the bfloat16 and float16 fixes that followed, and for the Q/DQ export of models quantized with lignax ([#341](https://github.com/enpasos/jax2onnx/pull/341)).

✨ **[@justinchuby](https://github.com/justinchuby)** for introducing **onnx-ir** as a scalable and more efficient way to handle ONNX model construction.  

✨ **[@atveit](https://github.com/atveit)** for introducing us to [gpt-oss-jax-vs-torch-numerical-comparison](https://github.com/atveit/gpt-oss-jax-vs-torch-numerical-comparison).

✨ **[@benmacadam64](https://github.com/benmacadam64)** for championing the complex-number handling initiative.

✨ **[@Artoriuz](https://github.com/Artoriuz)** for the original `depth_to_space` contribution and guidance on the associated NCHW/NHWC export path.

✨ **[@lutzroeder](https://github.com/lutzroeder)** for making shapes internal to ONNX function visible in his great Netron viewer.
- [ONNX: Function value_info support #1447](https://github.com/lutzroeder/netron/issues/1447)

✨ **[tumaer/JAXFLUIDS](https://github.com/tumaer/JAXFLUIDS)** for contributing valuable insights rooted in physics simulation use cases.

✨ **[@limarta](https://github.com/limarta)** for the elegant [jaxpr-to-ONNX demonstration](https://gist.github.com/limarta/855a88cc1c0163487a9dc369891147ab) that inspired this project.

## Contributors

**Example contributions:** [@burakssen](https://github.com/burakssen), [@Cadynum](https://github.com/Cadynum), [@clementpoiret](https://github.com/clementpoiret), [@PVirie](https://github.com/PVirie), [@Artoriuz](https://github.com/Artoriuz)

**Plugin contributions:** [@burakssen](https://github.com/burakssen), [@clementpoiret](https://github.com/clementpoiret), [@Clouder0](https://github.com/Clouder0), [@rakadam](https://github.com/rakadam), [@benmacadam64](https://github.com/benmacadam64), [@jakelee8](https://github.com/jakelee8), [@danielkwalsh](https://github.com/danielkwalsh), [@yutomi7a](https://github.com/yutomi7a)

## Community

Thanks to the community members involved in:

- [Flax Feature Request #4430](https://github.com/google/flax/issues/4430)
- [JAX Feature Request #26430](https://github.com/jax-ml/jax/issues/26430)
