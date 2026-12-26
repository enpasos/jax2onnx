# Flax NNX Exports

jax2onnx also contains DINOv3 as a Flax NNX model. This page exports it with
random weights, for example to inspect the graph. For the published weights, use
the [DINOv3 Weights Workflow](getting_weights.md).

```python
from flax import nnx

from jax2onnx import to_onnx
from jax2onnx.plugins.examples.nnx.dinov3 import VisionTransformer

model = VisionTransformer(
    img_size=224,
    patch_size=14,
    embed_dim=384,
    depth=12,
    num_heads=6,
    num_storage_tokens=0,
    rngs=nnx.Rngs(0),
)

to_onnx(
    model,
    [("B", 3, 224, 224)],
    return_mode="file",
    output_path="nnx_dinov3_vit_S14.onnx",
)
```

`"B"` keeps the batch size variable. Use `(1, 3, 224, 224)` for a fixed size.

The weights are stored in `nnx_dinov3_vit_S14.onnx.data`. Keep both files
together.
