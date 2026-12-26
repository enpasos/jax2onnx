# Acknowledgements

jax2onnx builds on the work and the ideas of many people. Thank you!

## Special thanks

- **[@yutomi7a](https://github.com/yutomi7a)** for reproducible `jax.random`
  exports ([#331](https://github.com/enpasos/jax2onnx/pull/331),
  [#336](https://github.com/enpasos/jax2onnx/pull/336)), gradients through loops
  ([#339](https://github.com/enpasos/jax2onnx/pull/339)), the Hamiltonian Monte
  Carlo examples ([#342](https://github.com/enpasos/jax2onnx/pull/342)), and
  fixes for integer `jnp.arange`
  ([#326](https://github.com/enpasos/jax2onnx/pull/326)), shifts of signed
  integers ([#346](https://github.com/enpasos/jax2onnx/pull/346)) and the shape of
  scalar results ([#357](https://github.com/enpasos/jax2onnx/pull/357)).
- **[@danielkwalsh](https://github.com/danielkwalsh)** for finding and fixing
  wrong results in `jax.vmap` exports
  ([#318](https://github.com/enpasos/jax2onnx/pull/318)).
- **[@andife](https://github.com/andife)** for a thoughtful series of
  contributions to export provenance, the security of the GitHub Actions and the
  maintenance of the dependencies.
- **[@clementpoiret](https://github.com/clementpoiret)** for pioneering Equinox
  support, for [Equimo](https://github.com/clementpoiret/equimo), for shaping
  [named state inputs and precision improvements](https://github.com/enpasos/jax2onnx/discussions/290),
  and for variable batch sizes in loops
  ([#335](https://github.com/enpasos/jax2onnx/pull/335)) and quantized models
  ([#341](https://github.com/enpasos/jax2onnx/pull/341)).
- **[@justinchuby](https://github.com/justinchuby)** for introducing ONNX IR as a
  scalable and efficient way to build ONNX models.
- **[@atveit](https://github.com/atveit)** for introducing us to
  [gpt-oss-jax-vs-torch-numerical-comparison](https://github.com/atveit/gpt-oss-jax-vs-torch-numerical-comparison).
- **[@benmacadam64](https://github.com/benmacadam64)** for championing the support
  of complex numbers.
- **[@Artoriuz](https://github.com/Artoriuz)** for the original `depth_to_space`
  contribution and for guidance on exports between the NCHW and NHWC layouts.
- **[@lutzroeder](https://github.com/lutzroeder)** for showing the shapes inside
  ONNX functions in the great viewer Netron
  ([#1447](https://github.com/lutzroeder/netron/issues/1447)).
- **[tumaer/JAXFLUIDS](https://github.com/tumaer/JAXFLUIDS)** for valuable insights
  from physics simulations.
- **[@limarta](https://github.com/limarta)** for the elegant
  [demonstration of JAXPR to ONNX](https://gist.github.com/limarta/855a88cc1c0163487a9dc369891147ab)
  that inspired this project.

## Contributors

- **Examples:** [@burakssen](https://github.com/burakssen),
  [@Cadynum](https://github.com/Cadynum),
  [@clementpoiret](https://github.com/clementpoiret),
  [@PVirie](https://github.com/PVirie),
  [@Artoriuz](https://github.com/Artoriuz),
  [@yutomi7a](https://github.com/yutomi7a)
- **Plugins:** [@burakssen](https://github.com/burakssen),
  [@clementpoiret](https://github.com/clementpoiret),
  [@Clouder0](https://github.com/Clouder0),
  [@rakadam](https://github.com/rakadam),
  [@benmacadam64](https://github.com/benmacadam64),
  [@jakelee8](https://github.com/jakelee8),
  [@danielkwalsh](https://github.com/danielkwalsh),
  [@yutomi7a](https://github.com/yutomi7a)

## Community

Thanks to everyone who took part in these discussions:

- [Flax feature request #4430](https://github.com/google/flax/issues/4430)
- [JAX feature request #26430](https://github.com/jax-ml/jax/issues/26430)
