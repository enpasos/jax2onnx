# Comparison with Meta

This page compares the exported DINOv3 model with Meta's PyTorch model on a real
image. First create the ONNX file with the
[DINOv3 Weights Workflow](getting_weights.md).

## Compare the outputs

```bash
curl -L -o /tmp/coco_39769.jpg \
  http://images.cocodataset.org/val2017/000000039769.jpg

poetry run python scripts/compare_meta_vs_jax2onnx.py \
  --image /tmp/coco_39769.jpg \
  --variant dinov3_vits16_pretrain_lvd1689m \
  --weights ~/.cache/equimo/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --onnx ~/.cache/equimo/dinov3/eqx_dinov3_vit_S16.onnx
```

The script compares two outputs: the CLS token and the mean of the patch
embeddings. For a correct export, the cosine similarity is close to 1 and the
largest absolute difference is below 1e-5.

## Find the cause of a difference

Add the Equinox model to see in which step a difference arises:

```bash
poetry run python scripts/compare_meta_vs_jax2onnx.py \
  --image /tmp/coco_39769.jpg \
  --variant dinov3_vits16_pretrain_lvd1689m \
  --weights ~/.cache/equimo/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --onnx ~/.cache/equimo/dinov3/eqx_dinov3_vit_S16.onnx \
  --eqx ~/.cache/equimo/dinov3/eqx_dinov3_vits16_mapped.eqx \
  --block-debug
```

| Result | Where to look |
| --- | --- |
| Meta and Equinox agree, Meta and ONNX differ | The export. Create the ONNX file again. |
| Meta and Equinox differ | The converted weights or the Equinox model. The table of blocks shows the first step with a difference. |
