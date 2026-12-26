# DINOv3 Weights Workflow

This page exports DINOv3 with the weights published by Meta. The model is the
Equinox implementation of the [Equimo](https://github.com/clementpoiret/Equimo)
project, which follows the [DINOv3 paper](https://arxiv.org/abs/2508.10104). The
weights are subject to the
[DINOv3 license](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m).

The [example models](../../examples.md) contain DINOv3 with random weights. For a
version in Flax NNX, see [Flax NNX Exports](nnx_exports.md).

Run all commands in the root of a
[repository checkout](../../../about/contributing.md).

## 1. Download the weights

1. Open the page of
   [dinov3-vits16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m),
   accept the license and request access. Meta sends you download links by email.
2. Download the file with the link from the email:

   ```bash
   mkdir -p ~/.cache/equimo/dinov3
   curl -L "https://dinov3.llamameta.net/..." \
     -o ~/.cache/equimo/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
   ```

## 2. Convert the weights to Equinox

Install PyTorch and the source code of Equimo. The published Equimo package does
not contain the conversion:

```bash
poetry install --with test
git clone https://github.com/clementpoiret/Equimo.git ~/.cache/equimo/repos/Equimo
poetry run pip install -e ~/.cache/equimo/repos/Equimo
poetry run pip install timm torchmetrics termcolor
```

Convert the file, then copy the weights into the example model of jax2onnx:

```bash
poetry run python scripts/convert_dinov3_from_equimo.py \
  --variant dinov3_vits16_pretrain_lvd1689m \
  --weights ~/.cache/equimo/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --output ~/.cache/equimo/dinov3/dinov3_vits16_pretrain_lvd1689m

poetry run python scripts/map_equimo_dino_weights.py \
  --variant dinov3_vits16_pretrain_lvd1689m \
  --weights ~/.cache/equimo/dinov3/dinov3_vits16_pretrain_lvd1689m.tar.lz4 \
  --output ~/.cache/equimo/dinov3/eqx_dinov3_vits16_mapped.eqx
```

## 3. Export to ONNX

```bash
poetry run python scripts/export_eqx_dino_example_with_mapped_weights.py \
  --eqx ~/.cache/equimo/dinov3/eqx_dinov3_vits16_mapped.eqx \
  --output ~/.cache/equimo/dinov3/eqx_dinov3_vit_S16.onnx \
  --img-size 224
```

The exported model takes one image at a time. Add `--dynamic-b` to keep the batch
size variable.

## 4. Compare with the original model

[Comparison with Meta](compare_meta_vs_jax2onnx.md) checks the ONNX file against
Meta's PyTorch model.
