# Migrating to 1.0

This page lists the changes between 0.22 and 1.0 that can require a change in
your code. The [release notes](roadmap.md) describe everything else.

## Quick check

1. Export your models with the new version.
2. If an export raises `UnfaithfulExportError`, follow the choices in its message.
3. If your code uses output names, compare them with the table below.
4. Compare the results with JAX, for example with
   [`allclose`](../user_guide/api.md).

## Output names

Outputs were named after the last operation of the graph. They now have fixed
names:

| Result of the function | 0.22 | 1.0 |
| --- | --- | --- |
| `jnp.sin(x)` | `jnp_sin_out_0` | `out_0` |
| `(jnp.sin(x), x + 1)` | `jnp_sin_out_0`, `add_out_0` | `out_0`, `out_1` |
| `{"mean": …, "std": …}` | names of operations | `mean`, `std` |

Code that reads outputs by position works as before. To keep an old name, pass
it in `output_names`:

```python
to_onnx(model, [("B", 3)], output_names=["jnp_sin_out_0"])
```

## Models in training mode

BatchNorm layers in training mode were exported in inference mode, with a warning
in the log. Dropout layers became an ONNX `Dropout` node, which default sessions of
ONNX Runtime 1.25 to 1.32 remove. Now the model computes what JAX computes. A Flax
NNX model that would lose its new running statistics or random state raises
`UnfaithfulExportError`.

Switch to inference mode before the export:

```python
model.eval()
to_onnx(model, [("B", 3)])
```

To export the training behavior, see
[State that changes](../user_guide/faithful_inference.md#state-that-changes).

## Random numbers

`prng_mode` was `"onnx"` by default and is now `"threefry"`. Models that draw
random numbers give the samples of JAX and contain more nodes. They need opset 18
or later. This call uses the ONNX random operators, as before:

```python
to_onnx(model, [("B", 3)], prng_mode="onnx")
```

## Names inside the graph

Weights were called `const_0`, `const_1`, … They now carry the names of the
model, such as `encoder.kernel`. Node names changed as well. If a tool looks up
weights by name, declare them as
[state](../user_guide/state_inputs.md). These names stay the same.

## ONNX functions

- A model can contain more functions than before, because functions that were
  imported by name or called through a table are now kept.
- A Python number that is passed by position becomes part of the function. It
  was an input before. Pass an array to keep an input.
- Weights that change between two calls lead to two functions. Before, both calls
  used the same weights.

## Comparisons with JAX

`allclose` now also compares the types of the results. A check that passed before
fails if, for example, the model returns `int32` and the function `int64`. This
happens when 64-bit types are enabled for the check but not for the export.

## NCHW and file options

Nothing changes for `inputs_as_nchw`, `outputs_as_nchw`, `export_mode` and
`return_mode`. A call with `output_path` but without `return_mode="file"` writes
no file, as before, and now gives a warning.
