# Faithful Inference

An exported model computes what the JAX callable computes. It keeps the
callable's handling of state, random numbers and
[precision](api.md#dtypes-and-precision). Where ONNX cannot do that, the export
stops with `UnfaithfulExportError` instead of writing a model that behaves
differently.

The error names the operation, explains the difference and lists the ways to
proceed. Exporting a Flax NNX model in training mode gives, for example:

```text
UnfaithfulExportError: nnx.BatchNorm at 'blocks.0.norm' in training mode: it
normalizes with the statistics of the current batch and updates the running
statistics. The exported model would lose that update.
To proceed, choose one:
  - export inference behavior: call model.eval() before the export, or pass
    use_running_average=True
  - make the changing state an input and an output of the model with nnx.split
    and nnx.merge, as shown in
    https://enpasos.github.io/jax2onnx/user_guide/faithful_inference/#state-that-changes
```

`UnfaithfulExportError` is a `NotImplementedError` with the attributes
`operation`, `difference` and `choices`, so a build script can report them:

```python
from jax2onnx import UnfaithfulExportError, to_onnx

try:
    to_onnx(model, [("B", 30)])
except UnfaithfulExportError as error:
    print(error.operation, error.difference, *error.choices, sep="\n")
```

## Inference or training behavior

Layers such as BatchNorm and Dropout behave differently during training. The
export follows the mode the model is in. For inference, switch it before the
export:

| Framework | Inference mode |
| --- | --- |
| Flax NNX | `model.eval()`, or `deterministic=True` and `use_running_average=True` |
| Flax Linen | `deterministic=True` and `use_running_average=True` as module or call arguments |
| Equinox | `eqx.nn.inference_mode(model)` |

## State that changes

An ONNX model has no memory: every value that must survive until the next call
is an output of one call and an input of the next one. JAX programs that pass
their state explicitly export as they are. Arguments and results may be
pytrees; every array in them becomes a named input or output of the model.

A Flax NNX module updates its variables in place. Take the changing variables
out of the module with `nnx.split`, and return them after the call:

```python
from flax import nnx
import jax

from jax2onnx import to_onnx


class Model(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(30, 20, rngs=rngs)
        self.norm = nnx.BatchNorm(20, rngs=rngs)
        self.dropout = nnx.Dropout(0.1, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.dropout(self.norm(self.linear(x)))


graphdef, params, state = nnx.split(Model(nnx.Rngs(0)), nnx.Param, ...)


def step(state: nnx.State, x: jax.Array) -> tuple[jax.Array, nnx.State]:
    model = nnx.merge(graphdef, params, state)
    y = model(x)
    return y, nnx.state(model, nnx.Not(nnx.Param))


onnx_model = to_onnx(step, [state, ("B", 30)], input_names=["state", "x"])
```

The model has the inputs `state.dropout.rngs.count`, `state.dropout.rngs.key`,
`state.norm.mean`, `state.norm.var` and `x`. It returns `y`, followed by the
new state in the same order as the state inputs. The parameters stay in the
model as constants. A PRNG key travels as its two `uint32` words, which
`jax.random.key_data` returns.

Flax Linen returns the changed collections itself:

```python
def step(batch_stats, x):
    y, updates = model.apply(
        {"params": params, "batch_stats": batch_stats},
        x,
        mutable=["batch_stats"],
    )
    return y, updates["batch_stats"]
```

Equinox layers with state take and return an `eqx.nn.State`, which is a pytree:

```python
def step(state, x):
    return jax.vmap(model, axis_name="batch", in_axes=(0, None), out_axes=(0, None))(
        x, state
    )
```

To replace arrays that do *not* change during a call, such as weights, use
[Model State as Inputs](state_inputs.md) instead.

## Random numbers

By default the exported model computes JAX's own Threefry generator, so a key
gives the same random bits as in JAX. Pass the key as an input to draw different
numbers on each call; see [Random Numbers](api.md#random-numbers).

`prng_mode="onnx"` asks for the random operators of ONNX. They ignore the key:
the samples follow the same distribution but differ from JAX, and the runtime
decides whether they repeat.

## Flags that select the mode at run time

A flag passed through `input_params` can become an input of the model:

```python
to_onnx(model, [("B", 30)], input_params={"deterministic": True})
```

With `deterministic=True` the model computes what JAX computes. With
`deterministic=False` it uses the ONNX `Dropout` operator. That operator draws
its own mask with the same rate and sharing as the layer, but does not follow
the JAX key.

## Calls into Python

An ONNX model cannot call back into Python:

- `jax.debug.print` and `jax.debug.callback` are left out, with a warning. The
  results do not depend on them.
- `jax.pure_callback` and `jax.experimental.io_callback` stop the export. Compute
  the result with JAX operations, or export the parts before and after the call as
  separate models.
- `eqx.error_if` uses such a call to raise its error. To export the model without
  these checks, set the environment variable `EQX_ON_ERROR=off` before you import
  Equinox.

## Values for which runtimes differ

ONNX leaves some cases open that JAX defines. The exported graph is the same for
all inputs, so these depend on the runtime. ONNX Runtime 1.32 on CPU behaves as
follows:

| Input | JAX | ONNX Runtime |
| --- | --- | --- |
| NaN in `max`, `min`, `argmax`, `argmin` or max pooling | The result is NaN, or the position of the NaN | A NaN that is not the first value can be ignored |
| A float outside the range of `int32`, `uint32` or `int64`, or NaN, in `astype` | Saturates; NaN gives 0 | Another integer, which depends on the CPU |
| An embedding layer, or `jnp.take` with an input of the model as positions, for a [position outside of the array](known_limitations.md#positions-outside-of-an-array) | Gives NaN, or the smallest integer | The run fails; `jnp.take(x, i, axis=0, mode="fill")` exports the JAX behavior |
| A float32 number below `1.2e-38`, or a float64 number below `2.2e-308`, as input or result | Counts as 0 | Keeps its value |
| `jax.nn.sigmoid(x)` in float32 for `x` below about -10 | Accurate to 7 digits | Has an absolute error near 6e-8 and is 0 from -18 on, so its logarithm is `-inf`. `jax.nn.log_sigmoid` is accurate |
| A float32 sum or mean over more than about 100,000 numbers | Adds them in groups, so the relative error stays near 1e-7 | Adds them one after the other. The relative error can reach 1e-4 for 100,000 numbers and 1 % for ten million. It stays small if each axis is summed on its own |
| `0.0` and `-0.0` in `max`, `min`, `where`, `sign`, `relu`, `cumsum` and similar functions | The sign of the zero follows IEEE 754 | The zero can have the other sign, which matters for `1 / x` or `jnp.arctan2` |
| `0.0` and `-0.0` in `lax.top_k` | `-0.0` comes after `0.0` | Both count as equal |

Results of floating-point arithmetic can also differ by rounding; see
[Numerical Differences](known_limitations.md#numerical-differences).

## Check a model

Compare the exported file with the JAX callable on representative inputs. A
pytree or a typed key is passed as in JAX:

```python
from jax2onnx import allclose

matches, message = allclose(step, "model.onnx", [state, x])
assert matches, message
```

See [Validation & Deployment Readiness](validation.md) for the checks before a
deployment.
