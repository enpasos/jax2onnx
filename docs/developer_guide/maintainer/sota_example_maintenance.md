# SotA Example Maintenance

SotA (state of the art) stands for the examples based on large published models.
This page describes how to test them. Run all commands in the root of the
repository.

## MaxText

[MaxText](../../user_guide/sota_examples/maxtext.md) changes often, so the tests
use a fixed version. This command needs Python 3.12 or newer:

```bash
JAX2ONNX_RUN_MAXTEXT=1 ./scripts/run_all_checks.sh
```

It clones MaxText into `tmp/maxtext`, switches to the tested version and installs
the Poetry group `maxtext`. It then runs the MaxText tests, followed by all other
tests.

Without the variable, or with an older Python version, the script skips MaxText.

## MaxDiffusion

[MaxDiffusion](../../user_guide/sota_examples/maxdiffusion.md) works in the same
way, with the folder `tmp/maxdiffusion` and the Poetry group `maxdiffusion`:

```bash
JAX2ONNX_RUN_MAXDIFFUSION=1 ./scripts/run_all_checks.sh
```

## Tested versions

| Library | Commit |
| --- | --- |
| MaxText | `17d805e3488104b5de96bd19be09491ff73c57c1` |
| MaxDiffusion | `b4f95730bf4f00c4fd9e3dd2fdda1b50484afda2` |

To move to a newer version:

1. Set `JAX2ONNX_MAXTEXT_REF` or `JAX2ONNX_MAXDIFFUSION_REF` to the new commit and
   run the tests.
2. Change the commit in `scripts/run_all_checks.sh`, in
   `scripts/generate_readme.sh` and on this page.
3. [Update the tables](coverage_generation.md#supported-components-and-examples).

These variables also control the two scripts:

| Variable | Default | Meaning |
| --- | --- | --- |
| `JAX2ONNX_MAXTEXT_SRC` | `tmp/maxtext` | Path of the checkout |
| `JAX2ONNX_MAXDIFFUSION_SRC` | `tmp/maxdiffusion` | Path of the checkout |
| `JAX2ONNX_MAXTEXT_MODELS`, `JAX2ONNX_MAXDIFFUSION_MODELS` | `all` | Names of the configurations, separated by commas |

## GPT-OSS

These comparisons show whether the Flax model, its export and the PyTorch
reference agree. They need the weights, the two-layer model and the additional
repository from the [GPT-OSS page](../../user_guide/sota_examples/gpt_oss/getting_weights.md).

**Flax and PyTorch.** The script prints the differences after each stage and
warns if the logits differ by more than 0.001:

```bash
poetry run python scripts/probe_flax_gpt_oss_parity.py \
  --prompt "France capital? Answer:" \
  --params ~/.cache/gpt_oss/gpt-oss-20b/flax_params_2layers.msgpack \
  --config ~/.cache/gpt_oss/gpt-oss-20b/flax_params_2layers.config.json \
  --torch-checkpoint ~/.cache/gpt_oss/gpt-oss-20b/original \
  --sequence-length 16
```

**Flax and ONNX.** Export the model with its intermediate results, then compare
them:

```bash
poetry run python scripts/export_flax_gpt_oss_to_onnx.py \
  --params ~/.cache/gpt_oss/gpt-oss-20b/flax_params_2layers.msgpack \
  --config ~/.cache/gpt_oss/gpt-oss-20b/flax_params_2layers.config.json \
  --output artifacts/gpt_oss_debug.onnx \
  --sequence-length 16 \
  --emit-hidden-states --emit-block-debug --skip-validation

poetry run python scripts/run_flax_gpt_oss_onnx.py \
  --prompt "France capital? Answer:" \
  --params ~/.cache/gpt_oss/gpt-oss-20b/flax_params_2layers.msgpack \
  --config ~/.cache/gpt_oss/gpt-oss-20b/flax_params_2layers.config.json \
  --onnx artifacts/gpt_oss_debug.onnx \
  --sequence-length 16 \
  --compare-hidden-states --compare-block-debug
```

**Choice of the experts.** Each layer sends a token to a few of its expert
networks. This script compares the choice in JAX and PyTorch for all layers and
the first four tokens:

```bash
poetry run python scripts/gpt_oss_routing_parity.py \
  --gpt-oss-path tmp/gpt-oss-jax-vs-torch-numerical-comparison \
  --jax-checkpoint ~/.cache/gpt_oss/gpt-oss-20b/original \
  --torch-checkpoint ~/.cache/gpt_oss/gpt-oss-20b/original \
  --max-tokens 4
```

## DINOv3

The tests use random weights and need no download. The second file copies the
weights of the Equinox model into the Flax NNX model and compares the outputs.
Run both after a change to one of the models:

```bash
poetry run python scripts/generate_tests.py
poetry run pytest -q tests/examples/test_nnx_dino.py \
  tests/extra_tests/examples/test_nnx_dino_parity.py
```
