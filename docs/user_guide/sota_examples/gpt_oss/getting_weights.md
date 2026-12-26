# GPT-OSS

This page exports OpenAI's GPT-OSS 20B with its published weights. The model is
implemented in Flax NNX. The [example models](../../examples.md) also contain its
parts, such as attention and MLP blocks, with random weights.

Run all commands in the root of a
[repository checkout](../../../about/contributing.md). They work without a GPU.

## 1. Download the weights

```bash
poetry run hf download openai/gpt-oss-20b --include "original/*" \
  --local-dir ~/.cache/gpt_oss/gpt-oss-20b
```

The folder `original` then contains `config.json` and the `*.safetensors` files.

## 2. Convert the weights to Flax

The conversion uses the JAX loader of another repository:

```bash
git clone https://github.com/atveit/gpt-oss-jax-vs-torch-numerical-comparison \
  tmp/gpt-oss-jax-vs-torch-numerical-comparison

poetry run python scripts/export_flax_gpt_oss_params.py \
  --checkpoint ~/.cache/gpt_oss/gpt-oss-20b/original \
  --output ~/.cache/gpt_oss/gpt-oss-20b/flax_params.msgpack
```

This also writes `flax_params.config.json`. If the loader is in another folder,
pass the folder with `--gpt-oss-path`.

### Optional: use two layers only

A smaller model makes the first attempts much faster:

```bash
poetry run python - <<'PY'
from pathlib import Path
import json
import flax.serialization as serialization

root = Path("~/.cache/gpt_oss/gpt-oss-20b").expanduser()
params = serialization.msgpack_restore((root / "flax_params.msgpack").read_bytes())
names = ["embedding", "norm", "unembedding", "block_0", "block_1"]
small = {name: params[name] for name in names}
(root / "flax_params_2layers.msgpack").write_bytes(serialization.to_bytes(small))

config = json.loads((root / "flax_params.config.json").read_text())
config["num_hidden_layers"] = 2
(root / "flax_params_2layers.config.json").write_text(json.dumps(config, indent=2))
PY
```

In the next step, pass `flax_params_2layers.msgpack` with `--params` and
`flax_params_2layers.config.json` with `--config`.

## 3. Export to ONNX

```bash
mkdir -p artifacts
poetry run python scripts/export_flax_gpt_oss_to_onnx.py \
  --params ~/.cache/gpt_oss/gpt-oss-20b/flax_params.msgpack \
  --output artifacts/gpt_oss_flax.onnx \
  --sequence-length 16
```

- `--sequence-length` fixes the number of tokens that the model processes. Start
  with a small value.
- The script compares the result with JAX. If the memory is not sufficient, turn
  this off with `--skip-validation`.
- The weights are stored in `gpt_oss_flax.onnx.data`. Keep both files together.

## 4. Generate text with ONNX Runtime

This step uses neither JAX nor PyTorch:

```bash
poetry run python scripts/run_onnx_only.py \
  --onnx artifacts/gpt_oss_flax.onnx \
  --config ~/.cache/gpt_oss/gpt-oss-20b/flax_params.config.json \
  --prompt "France capital? Answer:" \
  --sequence-length 16 \
  --generate-steps 8 \
  --expand-functions \
  --runtime ort
```

`--sequence-length` must have the same value as in the export. The model does not
store intermediate results between tokens (it has no KV cache), so each new token
repeats the whole calculation.

## Equinox version

An older version of the example uses Equinox. It works in two steps, so that
PyTorch and the ONNX export do not need memory at the same time:

```bash
poetry run python scripts/export_eqx_gpt_oss_example_with_mapped_weights.py \
  --checkpoint ~/.cache/gpt_oss/gpt-oss-20b/original \
  --save-eqx ~/.cache/gpt_oss/gpt-oss-20b/eqx_gpt_oss_transformer.eqx \
  --seq-len 256 --dynamic-b --skip-onnx

poetry run python scripts/export_eqx_gpt_oss_example_with_mapped_weights.py \
  --eqx ~/.cache/gpt_oss/gpt-oss-20b/eqx_gpt_oss_transformer.eqx \
  --output ~/.cache/gpt_oss/gpt-oss-20b/eqx_gpt_oss_transformer.onnx \
  --seq-len 256 --dynamic-b
```

`--dynamic-b` keeps the batch size variable, `--dynamic-seq` the sequence length.
