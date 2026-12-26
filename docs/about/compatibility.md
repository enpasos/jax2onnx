# Compatibility

From version 1.0.0, a program that uses jax2onnx also works with every later 1.x version.
This page describes what that covers.
[Tests](https://github.com/enpasos/jax2onnx/blob/main/tests/extra_tests/framework/test_compatibility.py)
check the first two sections.

## The Python interface

These names can be imported from `jax2onnx`:

| Name | Purpose |
| --- | --- |
| `to_onnx` | Export a function or model |
| `onnx_function` | Keep a function or class as an ONNX function |
| `allclose`, `allclose_onnxruntime_web` | Compare an exported model with JAX, or ONNX Runtime Web with ONNX Runtime |
| `StateInput` | Declare a weight as an input of the model |
| `UnfaithfulExportError`, `StateCaptureError` | Errors that a program may want to catch |

In 1.x, their parameters keep their names, order, meaning and default values. This
includes the default `opset=23`. The errors keep their base classes, `NotImplementedError`
and `ValueError`.

A minor version can add a parameter with a default value, or accept further values.

## The exported model

The inputs and outputs of a model follow from the exported function alone:

- **Inputs.** Every array among the arguments is one input, in the order of the arguments.
  They are called `in_0`, `in_1`, and so on. An array in a pytree adds its path, for
  example `in_0.encoder.mean`. `input_names` replaces the names of the arguments.
- **Outputs.** Every array in the result is one output. A single result is called `out_0`,
  and a tuple gives `out_0`, `out_1`, and so on. The arrays of a dictionary, a dataclass or
  a named tuple have the names of the keys or fields. `output_names` replaces all names.
- **Declared state.** `StateInput` sets the name of its input.
- **Dtypes and shapes.** The dtypes are those of JAX. A variable dimension keeps the name
  that you gave it.
- **Operators.** The nodes are standard operators of the requested opset, or calls of
  functions that the model contains. No additional operator has to be installed.

The results agree with JAX, except for rounding and the
[known differences](../user_guide/numerical_accuracy.md#known-differences).

## Supported versions

A minor version can require newer versions of Python, JAX, ONNX Runtime or another
[dependency](dependencies.md). A patch version cannot.

## What can change in any version

- **The inside of a graph:** its operators, the number of nodes, and the names of nodes,
  weights and intermediate values. To rely on the name of a weight, declare it as
  [state](../user_guide/state_inputs.md).
- **The last digits of a result,** and results that did not agree with JAX before.
- **Error messages, warnings and log output.** An operation that raised an error can be
  supported in a later version.
- **Modules inside the package,** such as `jax2onnx.converter` and `jax2onnx.plugins`. If
  you write plugins, fix the minor version, for example with `jax2onnx~=1.0.0`.

## How something is removed

A parameter or name that will be removed first gives a `DeprecationWarning` in at least
one minor version. The warning names the replacement. The removal follows in version 2.0
at the earliest.
