# Faithful Inference

An exported model computes what the JAX function computes. This includes state, random
numbers and [precision](api.md#dtypes-and-precision). Where ONNX cannot do the same, the
export stops with an `UnfaithfulExportError`.

## The error

The error names the operation, explains the difference and lists the ways to proceed:

```python
from flax import nnx
import jax

from jax2onnx import UnfaithfulExportError, to_onnx


class Model(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(30, 20, rngs=rngs)
        self.norm = nnx.BatchNorm(20, rngs=rngs)
        self.dropout = nnx.Dropout(0.1, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.dropout(self.norm(self.linear(x)))


model = Model(nnx.Rngs(0))
try:
    to_onnx(model, [("B", 30)])
except UnfaithfulExportError as error:
    print(error)
```

```text
nnx.BatchNorm at 'norm' in training mode: it normalizes with the statistics of the
current batch and updates the running statistics. The exported model would lose that
update.
To proceed, choose one:
  - export inference behavior: call model.eval() before the export, or pass
    use_running_average=True
  - make the changing state an input and an output of the model with nnx.split and
    nnx.merge, as shown in
    https://enpasos.github.io/jax2onnx/user_guide/faithful_inference/#state-that-changes
```

A script can read `error.operation`, `error.difference` and `error.choices`. The error is
a `NotImplementedError`.

## Inference or training mode

Layers such as BatchNorm and Dropout behave differently during training. The export uses
the mode of the model. For inference, set it before the export:

| Library | Inference mode |
| --- | --- |
| Flax NNX | `model.eval()`, or the arguments `deterministic=True` and `use_running_average=True` |
| Flax Linen | The arguments `deterministic=True` and `use_running_average=True` |
| Equinox | `eqx.nn.inference_mode(model)` |

```python
model.eval()
inference = to_onnx(model, [("B", 30)])
```

## State that changes

An ONNX model has no memory. A value that must survive until the next call is therefore
an output of one call and an input of the next one.

**Flax NNX.** A module changes its variables in place. Take these variables out of the
module with `nnx.split`, and return them after the call:

```python
graphdef, params, state = nnx.split(Model(nnx.Rngs(0)), nnx.Param, ...)


def step(state: nnx.State, x: jax.Array) -> tuple[jax.Array, nnx.State]:
    model = nnx.merge(graphdef, params, state)
    y = model(x)
    return y, nnx.state(model, nnx.Not(nnx.Param))


training = to_onnx(step, [state, ("B", 30)], input_names=["state", "x"])
print([value.name for value in training.graph.input])
# ['state.dropout.rngs.count', 'state.dropout.rngs.key', 'state.norm.mean',
#  'state.norm.var', 'x']
```

The model returns `y`, followed by the new state in the same order. The parameters remain
constants. A key consists of its two `uint32` words, which `jax.random.key_data` returns.

**Flax Linen.** The function `apply` returns the changed variables itself:

```python
from flax import linen as nn
import jax.numpy as jnp

norm = nn.BatchNorm(use_running_average=False)
variables = norm.init(jax.random.key(0), jnp.ones((2, 20)))


def linen_step(batch_stats, x):
    y, updates = norm.apply(
        {"params": variables["params"], "batch_stats": batch_stats},
        x,
        mutable=["batch_stats"],
    )
    return y, updates["batch_stats"]


linen_training = to_onnx(linen_step, [variables["batch_stats"], ("B", 20)])
```

**Equinox.** Layers with state take and return an `eqx.nn.State`:

```python
import equinox as eqx

layer, layer_state = eqx.nn.make_with_state(eqx.nn.BatchNorm)(
    20, axis_name="batch", mode="batch"
)


def equinox_step(state, x):
    return jax.vmap(layer, axis_name="batch", in_axes=(0, None), out_axes=(0, None))(
        x, state
    )


equinox_training = to_onnx(equinox_step, [layer_state, ("B", 20)])
```

All three ways also work if a module is an [ONNX function](onnx_functions.md). Its new
state is then a further output of the function.

For arrays that do not change during a call, such as weights, use
[Model State as Inputs](state_inputs.md).

## Random numbers

By default, the same key gives the same random bits as in JAX.
[Random numbers](api.md#random-numbers) shows how to pass a new key with each call.

## A flag that selects the mode at run time

A flag in `input_params` becomes an input of the model if a dropout layer, an attention
layer with dropout or an [ONNX function](onnx_functions.md) receives it as an argument of
the same name. For a layer, this is `deterministic` in Flax and `inference` in Equinox:

```python
dropout = nnx.Dropout(0.1, rngs=nnx.Rngs(0))


def drop(x: jax.Array, deterministic: bool) -> jax.Array:
    return dropout(x, deterministic=deterministic)


switchable = to_onnx(drop, [("B", 30)], input_params={"deterministic": True})
print([value.name for value in switchable.graph.input])  # ['in_0', 'deterministic']
```

If the flag is false, the model uses the `Dropout` operator of ONNX. It draws its own mask
with the same rate and does not follow the key of JAX. A flag that Python code needs, as in
`if deterministic:`, keeps the value that it has during the export.

jax2onnx recognizes the flag by its name and its value. A layer that always receives this
value under the same name follows the flag, too. To prevent this, export with the other
value.

## Compare with JAX

`allclose` accepts pytrees and keys as JAX does:

```python
import numpy as np

from jax2onnx import allclose

to_onnx(
    step,
    [state, ("B", 30)],
    return_mode="file",
    output_path="step.onnx",
)
x = np.random.default_rng(0).normal(size=(4, 30)).astype(np.float32)
matches, message = allclose(step, "step.onnx", [state, x])
assert matches, message
```

[Validation](validation.md) describes the checks before a deployment, and
[Numerical Accuracy](numerical_accuracy.md#known-differences) lists the inputs for which
ONNX Runtime and JAX differ.
