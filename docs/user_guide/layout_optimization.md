# Layout Optimization

JAX image models usually store images as NHWC: batch, height, width, channels.
ONNX convolutions expect NCHW: batch, channels, height, width. The export inserts
`Transpose` nodes to convert between the two.

If your application already provides NCHW images, declare this with
`inputs_as_nchw` and `outputs_as_nchw`. The transposes at the start and the end
of the model then disappear:

```python
from collections import Counter

import jax
import jax.numpy as jnp

from jax2onnx import to_onnx

kernel = jnp.ones((3, 3, 3, 8))


def conv(x):  # x is NHWC
    return jax.lax.conv_general_dilated(
        x, kernel, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )


def count_transposes(model):
    return Counter(node.op_type for node in model.graph.node)["Transpose"]


nhwc = to_onnx(conv, [("B", 32, 32, 3)])
nchw = to_onnx(
    conv,
    [("B", 32, 32, 3)],  # still the NHWC shape of the JAX function
    inputs_as_nchw=[0],
    outputs_as_nchw=[0],
    input_names=["image"],
    output_names=["features"],
)
print(count_transposes(nhwc), count_transposes(nchw))  # 3 1
```

- The lists contain the positions of the inputs and outputs.
- `inputs` still describes the shapes that the JAX function sees.
- The model now takes images of shape `(B, 3, 32, 32)`.
- The remaining `Transpose` converts the constant kernel. ONNX Runtime evaluates
  it once when it loads the model.

For the comparison with JAX, pass the same lists to `allclose` together with NHWC
inputs. It converts them for ONNX Runtime.
