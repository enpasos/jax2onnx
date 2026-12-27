# State Inputs Walkthrough

This page applies [Model State as Inputs](state_inputs.md) to a complete model.
You export it with named weights, replace a weight, rebuild the Python model from
the file, and save the result of a training step.

The model is a small Equinox attention block with rotary position embeddings
(RoPE). Its code is in
[scripts/state_inputs_rope.py](https://github.com/enpasos/jax2onnx/blob/main/scripts/state_inputs_rope.py).
Only `StateInput` and `to_onnx` belong to jax2onnx. The other functions are
example code that you can adapt.

## Run the complete example

You need a [checkout of the repository](../about/contributing.md):

```bash
poetry install
poetry run python -m scripts.state_inputs_rope --output-dir /tmp/state-inputs-rope
```

The script performs all steps of this page, compares the results with JAX, and
writes `attention.onnx` and `report.json`. With `--external-data`, it stores the
weights in a second file, `attention.onnx.data`.

## The declared weights

| Input name | Field in the Python model | Shape | Label |
| --- | --- | --- | --- |
| `shared_weight` | `shared_weight` | `(4, 4)` | Trainable |
| `independent_weight` | `independent_weight` | `(4, 4)` | Trainable |
| `rope_rotations` | `rope.rotations` | `(3, 2, 2)` | Frozen |
| `shared_frozen` | `q_projection.matrix` and `k_projection.matrix` | `(4, 4)` | Frozen |

- `shared_frozen` is one array object that two fields hold. It becomes one input.
- `independent_weight` starts with the same values as `shared_weight`, but it is a
  separate array. It becomes a separate input.
- `shared_weight` is used in four places. All of them read the same input.

## Steps

Run the following blocks one after another in a Python session, started in the
root of the repository with `poetry run python`.

### 1. Prepare the model and data

```python
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx import StateInput, to_onnx
from scripts.state_inputs_rope import (
    SmallAttention,
    adamw_step,
    read_state,
    reconstruct,
    runtime,
    save_reload,
    state_inputs,
)

model = SmallAttention(key=jax.random.key(0))
x = jnp.linspace(-0.8, 0.9, 12, dtype=jnp.float32).reshape(3, 4)
inputs = [jax.ShapeDtypeStruct(x.shape, x.dtype)]

# An ordinary export has only the data input.
ordinary = to_onnx(model, inputs=inputs, input_names=["x"])
print([value.name for value in ordinary.graph.input])  # ['x']
```

`x` holds three tokens with four features each.

### 2. Declare the state

```python
state = state_inputs(model)
for entry in state:
    print(entry.name, entry.array.shape, dict(entry.metadata))
```

`state_inputs` returns one `StateInput` for each row of the table above. The entry
for the RoPE array looks like this:

```python
rope_entry = StateInput(
    model.rope.rotations,
    "rope_rotations",
    metadata={
        "pkg.example.path": "rope.rotations",
        "pkg.example.trainable": "false",
    },
)
```

The labels in `metadata` are a convention of this example. jax2onnx stores them
without interpreting them.

### 3. Export

```python
proto = to_onnx(model, inputs=inputs, input_names=["x"], state=state)
print([value.name for value in proto.graph.input])
# ['x', 'shared_weight', 'independent_weight', 'rope_rotations', 'shared_frozen']
```

The file contains the same operators and weights as the ordinary export, and it
returns the same outputs. Only the weights are now inputs with the declared names
and labels.

### 4. Save and reload the file

```python
output_dir = Path("/tmp/state-inputs-walkthrough")
output_dir.mkdir(parents=True, exist_ok=True)
path = output_dir / "attention.onnx"

proto = save_reload(proto, path, external_data=False)
```

`save_reload` also runs the ONNX checker and compares all weights and labels with
the model in memory. Without these checks,
`to_onnx(..., return_mode="file", output_path=path)` is enough.

### 5. Replace a weight

```python
session = runtime(proto)
feed = {"x": np.asarray(x)}

default_output = session.run(None, feed)[0]
np.testing.assert_allclose(default_output, model(x), rtol=2e-5, atol=2e-6)

print([item.name for item in session.get_inputs()])  # ['x']
print([item.name for item in session.get_overridable_initializers()])
# ['shared_weight', 'independent_weight', 'rope_rotations', 'shared_frozen']

replacement = np.asarray(model.shared_weight) + np.float32(0.2)
changed_output = session.run(None, {**feed, "shared_weight": replacement})[0]
assert not np.allclose(changed_output, default_output)
```

The replacement must have the same shape and dtype. It applies to this call only
and does not change the file or the Python model.

### 6. Rebuild the Python model

```python
stored = read_state(proto)
for entry in stored:
    print(entry.name, entry.metadata)

rebuilt = reconstruct(model, stored)
np.testing.assert_allclose(rebuilt(x), model(x), rtol=2e-5, atol=2e-6)
```

`read_state` reads the weights and labels from the file. `reconstruct` uses the
path labels to put the arrays into the Python model. The file does not contain
the Python code of the model, so you still need its class.

### 7. Train and save the new weights

```python
updated, loss = adamw_step(model, stored, x, jnp.zeros_like(x))
trained = reconstruct(model, updated)
print(loss)

trained_proto = to_onnx(
    trained, inputs=inputs, input_names=["x"], state=state_inputs(trained)
)
trained_proto = save_reload(
    trained_proto, output_dir / "attention-trained.onnx", external_data=False
)
np.testing.assert_allclose(
    runtime(trained_proto).run(None, feed)[0], trained(x), rtol=2e-5, atol=2e-6
)
```

The training step uses JAX and the arrays from the file. The example reads its own
labels and passes only the two trainable arrays to the optimizer. The second file
contains the new weights as defaults.

### 8. Inspect the file

Open `attention.onnx` in [Netron](https://netron.app/) and select
`shared_weight` to see where it is used. You can also read the labels in Python:

```python
import onnx

saved = onnx.load(path)
state_names = {value.name for value in saved.graph.input}
for tensor in saved.graph.initializer:
    if tensor.name in state_names:
        print(tensor.name, {p.key: p.value for p in tensor.metadata_props})
```

## Why the names must be declared before the export

An ordinary export names the weights after the model. This does not replace a
declaration:

- If several fields share an array, it has the name of only one of them.
- Some weights are stored in another form, for example expanded to a larger
  shape.
- The names can change with a new version of jax2onnx.

The values cannot tell either where a weight came from: here, two different
weights start with the same values.

## Adapt the example

- `state_inputs`, `read_state`, `reconstruct`, `save_reload` and `adamw_step` are
  written for this model. Change them for yours.
- The file does not store gradient rules, optimizer state or the training mode of
  layers such as dropout.
- For a file that is only used for inference, declare the weights with
  [`overridable=False`](state_inputs.md#fixed-inference-files). This makes it
  faster.
