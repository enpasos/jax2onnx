# RL Policy Deployment

A trained reinforcement-learning policy is deployed as a small function that
turns an observation into an action. Export only this function. Training state,
random keys and the environment stay outside.

## Define the policy

The exported function should be deterministic: use the mean instead of a sample,
and the most likely action instead of a random one.

```python
import jax
import jax.numpy as jnp

OBS_DIM, HIDDEN, ACTIONS = 17, 32, 6
k1, k2 = jax.random.split(jax.random.key(0))
w1 = jax.random.normal(k1, (OBS_DIM, HIDDEN)) * 0.1  # stands for trained weights
w2 = jax.random.normal(k2, (HIDDEN, ACTIONS)) * 0.1


def continuous_policy(obs):
    mean = jnp.tanh(obs @ w1) @ w2
    return jnp.tanh(mean)  # keeps each action between -1 and 1


def discrete_policy(obs):
    logits = jnp.tanh(obs @ w1) @ w2
    return jnp.argmax(logits, axis=-1).astype(jnp.int32)
```

If your actor has flags such as `deterministic=True` or
`use_running_average=True`, set them in the exported function.

## Export

Fixed names keep the interface stable for the application that loads the model:

```python
from jax2onnx import to_onnx

for name, policy in (
    ("continuous", continuous_policy),
    ("discrete", discrete_policy),
):
    to_onnx(
        policy,
        [("B", OBS_DIM)],
        input_names=["obs"],
        output_names=["action"],
        return_mode="file",
        output_path=f"{name}_policy.onnx",
    )
```

## Validate

Run the [general checks](validation.md) first. Then check the interface and the
actions with several batch sizes:

```python
import numpy as np
import onnxruntime as ort

from jax2onnx import allclose

for name, policy in (
    ("continuous", continuous_policy),
    ("discrete", discrete_policy),
):
    path = f"{name}_policy.onnx"
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["obs"]
    assert [o.name for o in session.get_outputs()] == ["action"]

    for batch in (1, 2, 7):
        rng = np.random.default_rng(batch)
        obs = rng.normal(size=(batch, OBS_DIM)).astype(np.float32)
        matches, message = allclose(policy, path, inputs=[obs], rtol=1e-5, atol=1e-5)
        assert matches, message

        (action,) = session.run(None, {"obs": obs})
        if name == "continuous":
            assert np.abs(action).max() <= 1.0
        else:
            assert action.shape == (batch,)
            assert ((action >= 0) & (action < ACTIONS)).all()
```

An input named `key` or `rng`, or a random operator in the graph, shows that the
policy still samples its actions.

## Beyond a simple policy

- **Recurrent policies** need their state as an input and an output:
  `obs, h -> action, h_next`.
- **Environments and training steps**, such as `env.step` or a PPO update, are not
  covered here.

The [example models](examples.md) `ContinuousTanhPolicy` and
`DiscreteArgmaxPolicy` follow this pattern.
