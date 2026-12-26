# ONNX IR Typing

The code of jax2onnx is typed, and so is the public API of `onnx_ir`. mypy can
therefore find mistakes such as a missing method or a wrong input of a node:

```bash
./scripts/check_typing.sh
```

The script also lists the functions that provide random keys for
[test cases](../plugin_system.md#modules-with-weights).

## Types to use

| Object | Type |
| --- | --- |
| `ctx` in the `lower` method of a plugin | `NativeLoweringContext` |
| `eqn` in the `lower` method | `JaxprEqn` from `jax2onnx._compat.jax` |
| `builder` in a function that only adds nodes or constants | `IRBuilderAPI` |
| `ctx` in code that creates bodies or functions | `ConverterContext` |
| Origin of a variable dimension | `SymbolicDimOrigin` |
| Values, nodes, graphs, attributes and dtypes | `ir.Value`, `ir.Node`, `ir.Graph`, `ir.Attr` and `ir.DataType` |

The types without a prefix are in `jax2onnx.converter.typing_support`.

Older plugins use `LoweringContextProtocol` and `IRBuilderProtocol`. The second one
accepts every operator name as a method, so mypy cannot find a misspelled operator
or attribute there.

## Rules

- **Annotate** all functions and all variables at module level.
- **Use the attributes and methods of `onnx_ir`:** `node.inputs`, `value.shape`,
  `value.dtype`, `value.producer()`, `value.is_graph_output()`.
- **Do not guess the type of an object.** A pre-commit hook rejects calls such as
  `getattr(node, "inputs")` and `isinstance(x, ir.Graph)` in `converter/`.
- **Avoid `Any` and `cast`.** If several modules need the same conversion, add a
  typed function to `plugins/_ir_shapes.py` or `ir_utils.py`.
- **Do not write stubs** for `onnx_ir`. The package contains its types.

`getattr` is fine where the type is not known in advance: in patches that support
several versions of JAX or Flax, and in `plugins/_post_check_onnx_graph.py`, which
reads both `onnx_ir` models and ONNX files. This command lists all places in
`converter/` and `plugins/`:

```bash
poetry run python scripts/audit_ir_dynamic_access.py
```

mypy does not check `plugins/examples/maxtext/`, `plugins/examples/maxdiffusion/`
and `sandbox/`, because they need code that is not part of this repository or
contain experiments.
