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

From version 1.0, they compute the same as in JAX. The new statistics and the new random
state of a Flax NNX model are then [passed on to the next run](#state-that-changes). Until
then, a `FutureWarning` names the layers that are affected.

## State that changes

An ONNX model has no memory. If a call changes the state of a model, for example the cache
of an attention layer, the new state must be an output of one run and an input of the next
one.

**Flax NNX.** A module changes its own variables. Each array that a call changes becomes an
input and an output of the exported model:

```python
from flax import nnx

from jax2onnx import to_onnx

attention = nnx.MultiHeadAttention(2, 8, decode=True, rngs=nnx.Rngs(0))
attention.init_cache((1, 5, 8))
decoder = to_onnx(attention, [(1, 1, 8)], input_names=["token"], output_names=["y"])

print([value.name for value in decoder.graph.input])
# ['token', 'state.cache_index', 'state.cached_key', 'state.cached_value']
print([value.name for value in decoder.graph.output])
# ['y', 'new_state.cache_index', 'new_state.cached_key', 'new_state.cached_value']
```

The state at the export is the default value of these inputs, so the first run does not need
them. Pass the new state of each run to the next one:

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession(decoder.SerializeToString())
names = [value.name for value in session.get_outputs()]
tokens = np.random.default_rng(0).normal(size=(5, 1, 1, 8)).astype(np.float32)

state: dict[str, np.ndarray] = {}
for token in tokens:
    results = dict(zip(names, session.run(None, {"token": token, **state})))
    y = results.pop("y")
    state = {name.removeprefix("new_"): value for name, value in results.items()}
```

`session.get_inputs()` lists only `token`. The state is listed by
`session.get_overridable_initializers()`. ONNX Runtime warns that the state "will not be
treated as constant value/weight". This is expected, because the state changes. Ignore the
advice to move it out of the graph inputs: `session.run` would then reject the new state.

For ONNX Runtime Web,
[remove the default values](browser_wasm.md#models-that-change-their-state).

If every run may start with the same state, use a copy of the module in the exported
function: `lambda x: nnx.clone(attention)(x)`. The model then has no inputs and outputs for
the state.

**Flax Linen.** The function `apply` takes the variables and returns the changed ones:

```python
from flax import linen as nn
import jax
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

### Pass the state of a Flax NNX module yourself

This lets you choose the names of the state, or a variable batch size. Take the variables
that change out of the module with `nnx.split`, and return them after the call:

```python
graphdef, params, cache = nnx.split(attention, nnx.Param, ...)


def step(cache: nnx.State, token: jax.Array) -> tuple[jax.Array, nnx.State]:
    model = nnx.merge(graphdef, params, cache)
    y = model(token)
    return y, nnx.state(model, nnx.Not(nnx.Param))


def any_batch_size(array: jax.Array) -> jax.ShapeDtypeStruct:
    shape = ("B", *array.shape[1:]) if array.ndim else ()
    return jax.ShapeDtypeStruct(shape, array.dtype)


step_model = to_onnx(
    step,
    [jax.tree.map(any_batch_size, cache), ("B", 1, 8)],
    input_names=["cache", "token"],
)
print([value.name for value in step_model.graph.input])
# ['cache.cache_index', 'cache.cached_key', 'cache.cached_value', 'token']
```

The model returns `y`, followed by the new cache in the same order. The parameters remain
constants.

### If the export stops

An exported model can only pass on arrays that keep their shape and dtype. The export
otherwise raises an `UnfaithfulExportError`, which names the module and the state:

| The call | What to do |
| --- | --- |
| Makes the state longer, for example a cache that starts empty | Use an array with room for all entries, and count those in use |
| Reads the state in Python code, for example `if self.calls > 3:` | Use JAX operations such as `jnp.where` |
| Creates the state, if only the first call does this | Call the model once before the export |
| Replaces a variable by a new one | Write into the variable that exists: `self.mean[...] = mean` |

A script can read `error.operation`, `error.difference` and `error.choices`. The error is
a `NotImplementedError`.

### Models that do not pass on their state yet

Models that version 0.23 could already export keep their inputs and outputs until version
1.0. A `FutureWarning` appears if such a model does not return its new state. This
concerns

- a bound Flax Linen model with variables that it may change,
- a Flax NNX module that changes only the content of a dictionary or list,
- a module that is an argument of the exported function, and
- new state that is also a result or an argument of the exported function.

From version 1.0, these models pass on their state, or the export stops as described above.
Until then, return the state yourself. If every run may start with the same state, call a
copy of the Flax NNX module, or `apply` of Flax Linen. The inputs and outputs then stay the
same in version 1.0.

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

`allclose` also compares the new state:

```python
from jax2onnx import allclose

to_onnx(attention, [(1, 1, 8)], return_mode="file", output_path="decoder.onnx")
matches, message = allclose(attention, "decoder.onnx", [tokens[0]])
assert matches, message
```

It accepts pytrees and keys as JAX does, for example `[cache, tokens[0]]` for the function
`step`.

[Validation](validation.md) describes the checks before a deployment, and
[Numerical Accuracy](numerical_accuracy.md#known-differences) lists the inputs for which
ONNX Runtime and JAX differ.
