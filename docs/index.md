# jax2onnx

[![CI](https://github.com/enpasos/jax2onnx/actions/workflows/ci.yml/badge.svg)](https://github.com/enpasos/jax2onnx/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/jax2onnx.svg)](https://pypi.org/project/jax2onnx/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

`jax2onnx` converts [JAX](https://docs.jax.dev/) functions and
[Flax NNX](https://flax.readthedocs.io/en/latest/),
[Flax Linen](https://flax-linen.readthedocs.io/en/latest/) and
[Equinox](https://docs.kidger.site/equinox/) models to
[ONNX](https://onnx.ai/).

![jax2onnx converts JAX, Flax and Equinox models to ONNX](images/jax2onnx.svg)

```bash
pip install jax2onnx
```

```python
import jax.numpy as jnp

from jax2onnx import to_onnx


def model(x):
    return jnp.tanh(x) + 1.0


to_onnx(model, [("B", 32)], return_mode="file", output_path="model.onnx")
```

`("B", 32)` is the shape of the input. The name `"B"` keeps that dimension
variable, so the exported model accepts any batch size.

## Features

- **One call.** `to_onnx(...)` exports a JAX function or a model.
- **Variable sizes.** Dimensions given by a name stay dynamic.
- **Readable graphs.** [`@onnx_function`](user_guide/onnx_functions.md) turns a
  function or module into a named ONNX function, so the model keeps its
  structure in [Netron](https://netron.app/).
- **Named weights.** [`state=`](user_guide/state_inputs.md) exports weights as
  named inputs with saved defaults.
- **Quantized models.** Models quantized with lignax export as
  [Q/DQ graphs](user_guide/quantization_qdq.md).
- **Browser deployment.** [`export_mode="web"`](user_guide/browser_wasm.md)
  writes a single file for ONNX Runtime Web.
- **Extensible.** A small [plugin](developer_guide/plugin_system.md) adds
  support for a JAX primitive.

## Where to go next

| Goal | Page |
| --- | --- |
| Export a first model | [Getting Started](user_guide/getting_started.md) |
| Check a model before deployment | [Validation](user_guide/validation.md) |
| Look up an export option | [API Reference](user_guide/api.md) |
| Find out whether an operation is supported | [Supported Components](user_guide/supported_components.md), [Known Limitations](user_guide/known_limitations.md) |
| See example models | [Example Models](user_guide/examples.md) |
| Contribute | [Contributing](about/contributing.md), [Architecture](developer_guide/architecture.md) |
| See what is planned or changed | [Roadmap](about/roadmap.md), [Past Versions](about/past_versions.md) |
