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
| `allclose` | Compare an exported model with JAX |
| `StateInput` | Declare a weight as an input of the model |
| `UnfaithfulExportError`, `StateCaptureError` | Errors that a program may want to catch |

In 1.x, their parameters keep their names, order, meaning and default values. This
includes the default `opset=23`. Only the parameter `record_primitive_calls_file` of
`to_onnx` [can change](#what-can-change-in-any-version). The errors keep their base
classes, `NotImplementedError` and `ValueError`.

A minor version can add a parameter with a default value, or accept further values.

## The exported model

The inputs and outputs of a model follow from the exported function alone:

- **Inputs and outputs.** Every array among the arguments is one input, and every array in
  the result is one output. Their order is that of `jax.tree.leaves`. Declared
  [state](../user_guide/state_inputs.md) comes after the arguments, followed by
  [state that the model changes](../user_guide/faithful_inference.md#state-that-changes),
  in the order of the names. A
  [flag](../user_guide/faithful_inference.md#a-flag-that-selects-the-mode-at-run-time) from
  `input_params` comes last. The new state comes after the results.
- **Names.** The [default names](../user_guide/api.md#names-of-inputs-and-outputs) follow
  from the arguments and the result, and for changing state from its place in the model.
  `input_names`, `output_names` and `StateInput` set other names.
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
- **Two tools for debugging and tests:** the parameter `record_primitive_calls_file` of
  `to_onnx`, and the function
  [`allclose_onnxruntime_web`](../user_guide/api.md#jax2onnx.user_interface.allclose_onnxruntime_web).
  To compare ONNX Runtime Web with JAX, `allclose` has the parameter `runtime`, which stays.
- **Modules inside the package,** such as `jax2onnx.converter` and `jax2onnx.plugins`. If
  you write plugins, fix the minor version, for example with `jax2onnx~=1.0.0`.

## How something is removed

A parameter or name that will be removed first gives a `DeprecationWarning` in at least
one minor version. The warning names the replacement. The removal follows in version 2.0
at the earliest.
