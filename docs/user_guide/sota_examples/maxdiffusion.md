# MaxDiffusion

[MaxDiffusion](https://github.com/AI-Hypercomputer/maxdiffusion) is a library for
diffusion models in JAX. jax2onnx contains an example export of its UNet,
`FlaxUNet2DConditionModel`, which the Stable Diffusion models use.

## What the examples show

The [example models](../examples.md) list five exports, named after
configurations of MaxDiffusion: `base14`, `base21`, `base_2_base`, `base_xl` and
`base_xl_lightning`. They all export the same small UNet with random weights and
inputs of size 8 × 8. The tests compare its outputs with JAX.

The transformer models Wan, LTX-Video and Flux are not covered.

## Run the examples

You need Python 3.12 or newer, a
[checkout of jax2onnx](../../about/contributing.md), and a checkout of
MaxDiffusion:

```bash
git clone https://github.com/AI-Hypercomputer/maxdiffusion.git tmp/maxdiffusion
export JAX2ONNX_MAXDIFFUSION_SRC="$PWD/tmp/maxdiffusion"

poetry install --with maxdiffusion
poetry run python scripts/generate_tests.py
poetry run pytest -q tests/examples/test_maxdiffusion.py
```

| Variable | Meaning |
| --- | --- |
| `JAX2ONNX_MAXDIFFUSION_SRC` | Path of the MaxDiffusion checkout. Without it, the examples are skipped. |
| `JAX2ONNX_MAXDIFFUSION_MODELS` | Names of the configurations, separated by commas, or `all`. The default is `base_xl`. |

[SotA Example Maintenance](../../developer_guide/maintainer/sota_example_maintenance.md#maxdiffusion)
names a version of MaxDiffusion that is known to work.
