# MaxText

[MaxText](https://github.com/AI-Hypercomputer/maxtext) is a library for large
language models in JAX. jax2onnx contains example exports for these model
families:

- DeepSeek 2 and 3
- Gemma 1, 2 and 3
- GPT-3
- Kimi K2
- Llama 2, 3, 3.1 and 3.3
- Mistral 7B
- OLMo 3
- Qwen 3, Qwen 3 Next and Qwen 3 Omni (text only)

The [example models](../examples.md) list one export for each configuration, with
a link to Netron.

## What the examples show

The examples export the architecture of each family in a small size: two layers,
an embedding size of 64, random weights and 32 input tokens. The tests check that
the export succeeds. They do not compare the outputs with JAX. If you export a
full model, [validate it](../validation.md) yourself.

## Run the examples

You need Python 3.12 or newer, a
[checkout of jax2onnx](../../about/contributing.md), and a checkout of MaxText:

```bash
git clone https://github.com/AI-Hypercomputer/maxtext.git tmp/maxtext
export JAX2ONNX_MAXTEXT_SRC="$PWD/tmp/maxtext"
export JAX2ONNX_MAXTEXT_MODELS=gemma-2b,llama2-7b

poetry install --with maxtext
poetry run python scripts/generate_tests.py
poetry run pytest -q tests/examples/test_maxtext.py
```

| Variable | Meaning |
| --- | --- |
| `JAX2ONNX_MAXTEXT_SRC` | Path of the MaxText checkout. Without it, an installed `MaxText` package is used if it is compatible. |
| `JAX2ONNX_MAXTEXT_MODELS` | Names of the configurations, separated by commas, or `all`. The default is a selection of Llama 2, Gemma and Mistral. |

MaxText changes often.
[SotA Example Maintenance](../../developer_guide/maintainer/sota_example_maintenance.md#maxtext)
names a version that is known to work.
