# Compatibility

From version 1.0.0, a program that uses jax2onnx keeps working with every later
1.x release. This page says what that covers. Tests in
[`test_compatibility.py`](https://github.com/enpasos/jax2onnx/blob/main/tests/extra_tests/framework/test_compatibility.py)
check the points of the first two sections.

## The Python interface

These names can be imported from `jax2onnx`:

| Name | Purpose |
| --- | --- |
| `to_onnx` | Export a function or model |
| `onnx_function` | Turn a function or class into an ONNX function |
| `allclose`, `allclose_onnxruntime_web` | Compare an exported model with JAX or between runtimes |
| `StateInput` | Declare a weight or buffer as a model input |
| `UnfaithfulExportError`, `StateCaptureError` | Errors that a program may want to catch |

In 1.x, their parameters keep their names, order, meaning and default values.
This includes the default `opset=23`. The errors keep their base classes,
`NotImplementedError` and `ValueError`.

A minor release can add a parameter with a default value, or accept further
values.

## The exported model

The interface of a model follows from the exported function alone:

- **Inputs.** Every array among the arguments is one input, in the order of the
  arguments. Inputs are named `in_0`, `in_1`, … Arrays inside a pytree add their
  path, for example `in_0.encoder.mean`. `input_names` replaces the names of the
  arguments.
- **Outputs.** Every array in the result is one output. A single result is called
  `out_0`, and a tuple gives `out_0`, `out_1`, … In a dictionary, dataclass or
  named tuple, outputs carry the names of the keys or fields. `output_names`
  replaces them.
- **Declared state.** `StateInput` names its input.
- **Types and shapes.** Dtypes are those of JAX. Symbolic dimensions keep the name
  that you gave them.
- **Operators.** The nodes are standard ONNX operators of the requested opset, or
  calls of functions that the model contains. No custom operator has to be
  installed.

The results agree with JAX up to rounding. [Known Limitations](../user_guide/known_limitations.md)
lists the exceptions.

## Supported versions

A minor release can require newer versions of Python, JAX, ONNX Runtime or
another [dependency](dependencies.md). A patch release does not.

## What can change in any release

- **The inside of a graph:** which operators it uses, how many nodes it has, and
  the names of nodes, weights and intermediate values. To rely on the name of a
  weight, declare it as [state](../user_guide/state_inputs.md).
- **The last digits of a result,** and results that did not agree with JAX before.
- **Error messages, warnings and log output.** An operation that raised an error
  can export in a later release.
- **Modules inside the package,** such as `jax2onnx.converter` and
  `jax2onnx.plugins`. If you write your own plugins, pin the minor version, for
  example `jax2onnx~=1.0.0`.

## How something is removed

A parameter or name that is going away first gives a `DeprecationWarning`, for at
least one minor release. The warning names the replacement. It is removed in 2.0
at the earliest.
