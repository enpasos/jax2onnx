# Migrating to 1.0

This page lists the changes between the versions 0.24 and 1.0 that can require a change
in your code. If you use an older version, read the changes in
[0.24.0](roadmap.md#upcoming-version-0240) and [0.23.0](roadmap.md#current-version-0230)
as well.

## Quick check

1. Export your models with the new version.
2. If an export raises `UnfaithfulExportError`, follow the choices in its message.
3. Compare the results with JAX, for example with
   [`allclose`](../user_guide/validation.md).

The first examples on this page use this model:

```python
from flax import nnx

from jax2onnx import to_onnx

model = nnx.Sequential(
    nnx.Linear(3, 3, rngs=nnx.Rngs(0)),
    nnx.BatchNorm(3, rngs=nnx.Rngs(0)),
)
```

## Models in training mode

BatchNorm layers in training mode were exported in inference mode. Active Dropout layers
drew random numbers of their own, and `nnx.dot_product_attention` left out its dropout.
Version 0.24 gives a `FutureWarning` in these cases. Now the model computes what JAX
computes. If a Flax NNX model would lose its new statistics or random state, the export
raises `UnfaithfulExportError`.

Switch to inference mode before the export:

```python
model.eval()
to_onnx(model, [("B", 3)])
```

To export the training behavior, see
[State that changes](../user_guide/faithful_inference.md#state-that-changes).

## Dictionaries and lists in Flax NNX modules

If a model changes the content of a dictionary or list in one of its modules and would
lose the new content, the export raises `UnfaithfulExportError`. Version 0.24 gives a
`FutureWarning`. Return the new content, or
[pass the state](../user_guide/faithful_inference.md#state-that-changes). If you do not
need it, use a copy of the module:

```python
to_onnx(lambda x: nnx.clone(model)(x), [("B", 3)])
```

## Random numbers

The default of `prng_mode` was `"onnx"` and is now `"threefry"`. Models that draw random
numbers give the samples of JAX, contain more nodes and need opset 18 or newer. This call
uses the ONNX random operators, as before:

```python
to_onnx(model, [("B", 3)], prng_mode="onnx")
```

## Flags for dropout

A [flag in `input_params`](../user_guide/faithful_inference.md#a-flag-that-selects-the-mode-at-run-time)
becomes an input of the model if a dropout layer receives it. In two cases, the value was
fixed during the export: for the dropout of an attention layer, and for an `nnx.Dropout`
layer whose call also passes `rngs`. Version 0.24 gives a `FutureWarning` in these cases.
Now these layers depend on the input, too, so a model can have one more input:

```python
attention = nnx.MultiHeadAttention(
    num_heads=2, in_features=4, dropout_rate=0.1, decode=False, rngs=nnx.Rngs(0)
)
shape = ("B", 5, 4)
switchable = to_onnx(attention, [shape], input_params={"deterministic": True})
print([value.name for value in switchable.graph.input])  # ['in_0', 'deterministic']
```

To keep the former inputs, fix the flag in the function:

```python
fixed = to_onnx(lambda x: attention(x, deterministic=True), [shape])
print([value.name for value in fixed.graph.input])  # ['in_0']
```

## Comparisons with JAX

`allclose` returns `False` if a dtype is different. Version 0.24 only gives a warning. An
example is a model that returns `int32` while the function returns `int64`. This happens
if x64 mode is on for the comparison, but was off for the export.
