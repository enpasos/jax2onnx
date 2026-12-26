# Model State as Inputs

By default, `to_onnx` stores the weights of a model as unnamed constants. With
`state=`, you choose arrays that become **named graph inputs with a saved
default value**. The model still runs without feeding them, but you can now find
a weight by its name, replace it at run time, or continue training from the file.

## Quick start

```python
import equinox as eqx
import jax
import jax.numpy as jnp

from jax2onnx import StateInput, to_onnx

model = eqx.nn.MLP(8, 4, 16, 2, key=jax.random.key(0))

onnx_model = to_onnx(
    model,
    inputs=[(8,)],
    state=[StateInput(model.layers[0].weight, "layers_0_weight")],
)
```

`layers_0_weight` is now an input of the graph, and the current weight is its
default. All other weights remain constants.

To declare all weights, take the names from their paths in the model:

```python
keystr = jax.tree_util.keystr

state = [
    StateInput(
        leaf,
        keystr(path, simple=True, separator="_"),  # layers_0_weight
        metadata={"pkg.example.path": keystr(path), "pkg.example.trainable": "true"},
    )
    for path, leaf in jax.tree_util.tree_leaves_with_path(model)
    if eqx.is_inexact_array(leaf)
]

onnx_model = to_onnx(model, inputs=[(8,)], state=state)
```

`metadata` is optional. The file stores it with the weight, and jax2onnx does not
interpret it.

### Pass the model itself

The declared arrays must be leaves of the exported callable, in the sense of a
JAX pytree:

- **Equinox and Flax NNX:** export `model`, not `lambda x: model(x)`.
- **Flax Linen and plain functions:** bind the parameters with
  `jax.tree_util.Partial`:

  ```python
  def predict(params, x):
      return jnp.tanh(x @ params["w"])


  params = {"w": jnp.ones((8, 4))}
  linear = to_onnx(
      jax.tree_util.Partial(predict, params),
      inputs=[(8,)],
      state=[StateInput(params["w"], "w")],
  )
  ```

## Common cases

**The call has more arguments.** Fix them with `Partial`, too:

```python
fn = jax.tree_util.Partial(lambda model, x: model(x, key=None), model)
onnx_model = to_onnx(fn, inputs=[(8,)], state=state)
```

**Several layers share a weight.** Declare the array once. It becomes one input.
If you create the entries from the paths, group the paths by array first:

```python
paths_by_array: dict[int, tuple[jax.Array, list[str]]] = {}
for path, leaf in jax.tree_util.tree_leaves_with_path(model):
    if eqx.is_inexact_array(leaf):
        name = keystr(path, simple=True, separator="_")
        paths_by_array.setdefault(id(leaf), (leaf, []))[1].append(name)

state = [
    StateInput(leaf, names[0], metadata={"pkg.example.names": ";".join(names)})
    for leaf, names in paths_by_array.values()
]
```

**The model does not use an array.** The export then raises an error, because
this is often a mistake. If it is intended, for example for a skipped
classification head, set `allow_unused_state=True`. The file then omits the
array.

## Run the model and replace weights

ONNX Runtime uses the saved values unless you feed others:

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession(
    onnx_model.SerializeToString(), providers=["CPUExecutionProvider"]
)
x = np.zeros((8,), np.float32)

session.run(None, {"in_0": x})  # saved weights
session.run(None, {"in_0": x, "layers_0_bias": np.ones((16,), np.float32)})
```

`session.get_inputs()` lists only `in_0`. The weights are listed by
`session.get_overridable_initializers()`. ONNX Runtime warns that they "will not
be treated as constant value/weight". This is expected.

## Fixed inference files

ONNX Runtime cannot optimize weights that may change. In our measurements, this
made inference about a quarter to a third slower. If the weights are final,
set `overridable=False`. They keep their name and metadata, but are no longer
inputs:

```python
fixed = [
    StateInput(entry.array, entry.name, entry.metadata, overridable=False)
    for entry in state
]
fixed_model = to_onnx(model, inputs=[(8,)], state=fixed)
```

For 4-bit weights, `allow_layout_change=True` also lets the export reorder the
stored values for a faster kernel; see
[Fixed four-bit kernels](quantization_qdq.md#fixed-four-bit-kernels).

## What changes in the file

The computation stays the same. Only the chosen arrays look different:

| | Without `state=` | With `state=` |
| --- | --- | --- |
| Graph inputs | `in_0` | `in_0`, then the state inputs in the declared order |
| A weight | Constant `const_0` | Input `layers_0_weight` with a default value of the same name |
| Metadata | None | `metadata_props` of the default value |

The export does not combine a state array with other constants in advance.
Operations such as a transpose of a weight therefore remain in the graph.

## Limits

- **Training information is not stored.** The file does not record gradients or
  `jax.lax.stop_gradient`. Use metadata for your own labels.
- **NumPy arrays are rejected.** Convert them in the model with `jnp.asarray`.
- **Some operations need a constant.** If you pass state there, the export
  raises an error.
- **Other runtimes** may treat default values of inputs differently from ONNX
  Runtime.
- **`float16` weights** can crash ONNX Runtime before version 1.30; see
  [float16 state inputs](known_limitations.md#float16-state-inputs).
- **`bfloat16` weights** need a runtime with `bfloat16` kernels; see
  [bfloat16](known_limitations.md#bfloat16).

## Guarantees

A model exported with `state=` computes the same as the exported callable with
the declared arrays as additional arguments. In detail:

| ID | Guarantee |
| --- | --- |
| K1 Entries | `array` is a non-empty `jax.Array` with a real, integer or boolean dtype. Names are valid C identifiers, unique, and different from all other input and output names. Each array object is declared once. Metadata maps non-empty strings to strings; keys that start with `pkg.jax2onnx.` are reserved. Violations raise an error before tracing. |
| K2 Location | Arrays are found by identity, not by value. All leaves that hold the same array object become one input. Equal but separate arrays stay separate. An array that is not a leaf of the callable raises `StateCaptureError`. |
| K3 No access to values | The program cannot read the values of declared arrays during the export. `float(w)`, or Python control flow that depends on the values, raises the error of JAX. The file contains no value that was computed from state. |
| K4 No second copy | If a declared array also reaches the program as a captured constant, the export raises `StateCaptureError`. |
| K5 Use | Each declared array must be used; otherwise, the export raises an error and names it. With `allow_unused_state=True`, the file omits it. |
| K6 Interface | The graph inputs are the data inputs, followed by the state inputs in the declared order. A state input has the dtype and shape of its array and keeps its weak type while tracing. With `overridable=False`, the array is an initializer only. |
| K7 Default | Each array is stored once under its name, bit for bit. Only `overridable=False` together with `allow_layout_change=True` permits a new order of a 4-bit kernel and its block parameters, or moving them into the only loop body that uses them. An array that JAX would narrow, such as `float64` without x64 mode, raises an error. |
| K8 Metadata | The stored array has exactly the declared metadata, for every `return_mode`, with external data and with `export_mode="web"`. |
| K9 Independence | Two exports that differ only in the values of state differ only in the stored values. |
| K10 Results | With data `x` and replaced state `s`, the file gives the same result as JAX with `x` and `s`, within the tolerances of an ordinary export. |
| K11 Unsupported uses | The export raises an error if a module decorated with `@onnx_function` reads a declared array from itself, or if `inputs_as_nchw` refers to state. Passing state as an argument to a decorated function works. |
| K12 Repeatable | `state=None` and `state=()` give the same bytes as an export without the option. Repeated exports give identical bytes. |

Each guarantee has a test with its ID in
[test_state_inputs_contract.py](https://github.com/enpasos/jax2onnx/blob/main/tests/extra_tests/test_state_inputs_contract.py).
The [walkthrough](state_inputs_walkthrough.md) applies them to a complete model.

## Saving an IR model

`to_onnx(..., return_mode="file")` writes the file for you. If you use
`return_mode="ir"` instead, save the model with `onnx_ir.save`. It keeps the
metadata of the weights, also if they are stored in a separate file.

## Reference

::: jax2onnx.converter.state_inputs.StateInput

::: jax2onnx.converter.state_inputs.StateCaptureError
