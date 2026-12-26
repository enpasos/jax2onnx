# Artifact Publishing

ONNX models are not part of this repository. Do not commit `.onnx` or
`.onnx.data` files. The models that
[Supported Components](../../user_guide/supported_components.md) and
[Example Models](../../user_guide/examples.md) link to are in the Hugging Face
repository
[enpasos/jax2onnx-models](https://huggingface.co/enpasos/jax2onnx-models).

## Paths

The generated tests write their models to the folder `onnx/`. The published path
must be the same below this folder, because the links in the tables are derived
from it:

| | Example |
| --- | --- |
| Local file | `onnx/primitives/jnp/jnp_sin_basic.onnx` |
| Published file | `primitives/jnp/jnp_sin_basic.onnx` |

The first part of each link is `NETRON_BASE_URL` in `scripts/generate_readme.py`.

A model with large weights consists of two files, `<name>.onnx` and
`<name>.onnx.data`. It only loads if both are in the same folder.

## Publish a single model

1. Run the test that exports the model. It must pass.
2. Copy the `.onnx` file, and the `.onnx.data` file if there is one, to the same
   path in a clone of `jax2onnx-models`. Commit and push both.
3. Open the link from the table and check that Netron shows the model.

## Replace all models

`scripts/sync_onnx_models.sh` replaces all published models with the content of
`onnx/`. It needs Git LFS and a clone of `jax2onnx-models` next to the
`jax2onnx` folder.

First create all models: a complete test run, including
[MaxText and MaxDiffusion](sota_example_maintenance.md), writes most of them, and
`python -m jax2onnx.quickstart` the other ones. The script stops if a model that the
documentation links to is missing.

!!! warning
    The script deletes all `.onnx` and `.onnx.data` files in the clone, commits
    the new models and pushes with `--force`, without asking. It does not copy
    `.onnx.data` files. Add them by hand afterwards.
