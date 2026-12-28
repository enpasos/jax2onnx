# Faithful Inference

An exported model should compute what the JAX function computes. Some layers behave
differently during training, and some functions change state, for example a cache. This
page shows how to export both.

## Inference or training mode

BatchNorm, Dropout and similar layers have a mode for training and one for inference. Set
the mode for inference before the export:

| Library | Inference mode |
| --- | --- |
| Flax NNX | `model.eval()`, or the arguments `deterministic=True` and `use_running_average=True` |
| Flax Linen | The arguments `deterministic=True` and `use_running_average=True` |
| Equinox | `eqx.nn.inference_mode(model)` |

In training mode, these layers can differ from JAX:

| Layer in training mode | Exported model |
| --- | --- |
| BatchNorm of Flax | Uses the stored statistics, as in inference mode |
| Dropout | Draws its own mask in each run and ignores the key |
| `nnx.dot_product_attention` with dropout | Leaves the dropout out |

From version 1.0, they compute the same as in JAX. The export then stops if a Flax NNX
model would lose its new statistics or its new random state.
[State that changes](#state-that-changes) shows how the model can return them. Until then, a
`FutureWarning` names the layers that are affected.

## State that changes

An ONNX model has no memory. If the exported function changes a variable of a Flax NNX
module, the model would lose this change. The export then stops with an
`UnfaithfulExportError`. It names the module, explains the difference and lists the ways
to proceed:

```python
from flax import nnx
import jax

from jax2onnx import UnfaithfulExportError, to_onnx

attention = nnx.MultiHeadAttention(2, 8, decode=True, rngs=nnx.Rngs(0))
attention.init_cache((1, 5, 8))
try:
    to_onnx(attention, [(1, 1, 8)])
except UnfaithfulExportError as error:
    print(error)
```

```text
nnx.MultiHeadAttention: it assigns a new value to a Cache of the model while it runs. The
exported model would lose that value.
To proceed:
  - make the changing state an input and an output of the model with nnx.split and
    nnx.merge, as shown in
    https://enpasos.github.io/jax2onnx/user_guide/faithful_inference/#state-that-changes
```

A script can read `error.operation`, `error.difference` and `error.choices`. The error is
a `NotImplementedError`.

If only the content of a dictionary or list in a module changes, the export gives a
`FutureWarning`. From version 1.0, this is an error, too.

A value that must survive until the next call becomes an output of one call and an input
of the next one.

**Flax NNX.** Take the variables that change out of the module with `nnx.split`, and
return them after the call:

```python
graphdef, params, cache = nnx.split(attention, nnx.Param, ...)


def step(cache: nnx.State, token: jax.Array) -> tuple[jax.Array, nnx.State]:
    model = nnx.merge(graphdef, params, cache)
    y = model(token)
    return y, nnx.state(model, nnx.Not(nnx.Param))


decoder = to_onnx(step, [cache, (1, 1, 8)], input_names=["cache", "token"])
print([value.name for value in decoder.graph.input])
# ['cache.cache_index', 'cache.cached_key', 'cache.cached_value', 'token']
```

The model returns `y`, followed by the new cache in the same order. The parameters remain
constants.

**Flax Linen.** The function `apply` returns the changed variables itself:

```python
from flax import linen as nn
import jax.numpy as jnp

layer = nn.MultiHeadDotProductAttention(2, decode=True)
variables = layer.init(jax.random.key(0), jnp.ones((1, 5, 8)))


def linen_step(cache, token):
    y, updates = layer.apply(
        {"params": variables["params"], "cache": cache}, token, mutable=["cache"]
    )
    return y, updates["cache"]


linen_decoder = to_onnx(linen_step, [variables["cache"], (1, 1, 8)])
```

**Equinox.** Layers with state take and return an `eqx.nn.State`:

```python
import equinox as eqx

norm, norm_state = eqx.nn.make_with_state(eqx.nn.BatchNorm)(
    20, axis_name="batch", mode="batch"
)


def equinox_step(state, x):
    return jax.vmap(norm, axis_name="batch", in_axes=(0, None), out_axes=(0, None))(
        x, state
    )


equinox_model = to_onnx(equinox_step, [norm_state, ("B", 20)])
```

All three ways also work if a module is an [ONNX function](onnx_functions.md). Its new
state is then a further output of the function.

For arrays that do not change during a call, such as weights, use
[Model State as Inputs](state_inputs.md).

## A flag that selects the mode at run time

A flag in `input_params` becomes an input of the model if a dropout layer or an
[ONNX function](onnx_functions.md) receives it as an argument of the same name. For a
dropout layer, this is `deterministic` in Flax and `inference` in Equinox:

```python
dropout = nnx.Dropout(0.1, rngs=nnx.Rngs(0))


def drop(x: jax.Array, deterministic: bool) -> jax.Array:
    return dropout(x, deterministic=deterministic)


switchable = to_onnx(drop, [("B", 30)], input_params={"deterministic": True})
print([value.name for value in switchable.graph.input])  # ['in_0', 'deterministic']
```

If the flag is false, the model draws its own mask with the same rate. The flag keeps the
value that it has during the export if

- Python code needs it, as in `if deterministic:`,
- only an attention layer receives it, or
- the call of an `nnx.Dropout` layer also passes `rngs`.

From version 1.0, the flag becomes an input of the model in the last two cases, too. Until
then, a `FutureWarning` announces this.

jax2onnx recognizes the flag by its name and its value. A layer that always receives this
value under the same name follows the flag, too. To prevent this, export with the other
value.

## Compare with JAX

`allclose` accepts pytrees and keys as JAX does:

```python
import numpy as np

from jax2onnx import allclose

to_onnx(step, [cache, (1, 1, 8)], return_mode="file", output_path="step.onnx")
token = np.random.default_rng(0).normal(size=(1, 1, 8)).astype(np.float32)
matches, message = allclose(step, "step.onnx", [cache, token])
assert matches, message
```

[Validation](validation.md) describes the checks before a deployment, and
[Numerical Accuracy](numerical_accuracy.md#known-differences) lists the inputs for which
ONNX Runtime and JAX differ.
