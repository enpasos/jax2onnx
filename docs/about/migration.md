# Migrating to 1.0

This page lists the changes between the versions 0.22 and 1.0 that can require a change
in your code. The [Roadmap](roadmap.md) describes everything else.

## Quick check

1. Export your models with the new version.
2. If an export raises `UnfaithfulExportError`, follow the choices in its message.
3. If your code uses the names of outputs, compare them with the table below.
4. Compare the results with JAX, for example with
   [`allclose`](../user_guide/validation.md).

The examples on this page use this model:

```python
from flax import nnx

from jax2onnx import to_onnx

model = nnx.Sequential(
    nnx.Linear(3, 3, rngs=nnx.Rngs(0)),
    nnx.BatchNorm(3, rngs=nnx.Rngs(0)),
)
```

## Names of outputs

Outputs were named after the last operation of the graph. Now their names follow from the
result of the function:

| Result of the function | 0.22 | 1.0 |
| --- | --- | --- |
| `jnp.sin(x)` | `jnp_sin_out_0` | `out_0` |
| `(jnp.sin(x), x + 1)` | `jnp_sin_out_0`, `add_out_0` | `out_0`, `out_1` |
| `{"mean": …, "std": …}` | Names of operations | `mean`, `std` |

Code that reads outputs by position works as before. To keep an old name, pass it in
`output_names`:

```python
import jax.numpy as jnp

to_onnx(lambda x: jnp.sin(x), [("B", 3)], output_names=["jnp_sin_out_0"])
```

## Models in training mode

BatchNorm layers in training mode were exported in inference mode, with a warning in the
log. Dropout layers became an ONNX `Dropout` node, which ONNX Runtime 1.25 to 1.32 removes
in a default session. Now the model computes what JAX computes. If a Flax NNX model would
lose its new statistics or random state, the export raises `UnfaithfulExportError`.

Switch to inference mode before the export:

```python
model.eval()
to_onnx(model, [("B", 3)])
```

To export the training behavior, see
[State that changes](../user_guide/faithful_inference.md#state-that-changes).

## Random numbers

The default of `prng_mode` was `"onnx"` and is now `"threefry"`. Models that draw random
numbers give the samples of JAX, contain more nodes and need opset 18 or newer. This call
uses the ONNX random operators, as before:

```python
to_onnx(model, [("B", 3)], prng_mode="onnx")
```

## Names inside the graph

Weights were called `const_0`, `const_1`, and so on. Now they have the names of the model,
such as `encoder.kernel`. The names of nodes changed, too. If another program looks up
weights by name, declare them as [state](../user_guide/state_inputs.md). These names stay
the same.

## ONNX functions

- **A model can contain more functions than before.** Functions that were imported by name
  or called through a table are now kept.
- **A Python number that is passed by position is no longer an input of the function.** It
  becomes a part of the function. Pass an array to keep the input.
- **Weights that change between two calls lead to two functions.** Before, both calls used
  the same weights.

## Comparisons with JAX

`allclose` now also compares dtypes. A check that passed before fails if, for example, the
model returns `int32` and the function `int64`. This happens if x64 mode is on for the
comparison, but was off for the export.

## Files

A call with `output_path` but without `return_mode="file"` writes no file, as before. It
now gives a warning. The options `inputs_as_nchw`, `outputs_as_nchw` and `export_mode`
work as before.
