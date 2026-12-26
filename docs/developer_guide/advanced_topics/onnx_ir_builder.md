# ONNX IR Builder

`ctx.builder` adds nodes and constants to the current graph. It is an `IRBuilder`,
a thin layer on top of [`onnx_ir.tape.Tape`](https://onnx.ai/ir-py/api/ir_tape.html).

The examples on this page use a separate builder, so that you can run them. In a
plugin, `ctx.builder` takes its place:

```python
import numpy as np
import onnx_ir as ir

from jax2onnx.converter.ir_builder import IRBuilder

builder = IRBuilder(opset=23)
x = ir.val("x", dtype=ir.DataType.FLOAT, shape=[2, 3])
builder.inputs.append(x)
```

<a id="typed-emission-pattern"></a>

## Add a node

`op` adds a node with one output and returns the output:

```python
y = ir.val("y", dtype=ir.DataType.FLOAT, shape=[3, 2])
builder.op("Transpose", [x], {"perm": ir.AttrInt64s("perm", [1, 0])}, output=y)
```

`op_multi_out` adds a node with several outputs:

```python
first = ir.val("first", dtype=ir.DataType.FLOAT, shape=[1, 3])
second = ir.val("second", dtype=ir.DataType.FLOAT, shape=[1, 3])
builder.op_multi_out(
    "Split", [x], {"axis": 0, "num_outputs": 2}, outputs=[first, second]
)
```

- **Outputs.** Pass the value from `ctx.allocate_value_for_var`, or a new value for
  an intermediate result. The builder does not determine dtypes and shapes, so set
  them on every new value. An output must not belong to another node yet.
- **Attributes.** Numbers and strings can be passed directly. For lists, tensors
  and graphs, use the classes of `onnx_ir`, for example `ir.AttrInt64s`,
  `ir.AttrTensor` and `ir.AttrGraph`.
- **Missing inputs.** Pass `None` for an optional input that is left out before
  another one:

```python
upper = builder.add_initializer_from_scalar(name="upper", value=np.float32(1.0))
clipped = ir.val("clipped", dtype=x.dtype, shape=x.shape)
builder.op("Clip", [x, None, upper], output=clipped)
```

## Add a constant

| Method | Use |
| --- | --- |
| `builder.add_initializer_from_array(name=..., array=...)` | NumPy array |
| `builder.add_initializer_from_scalar(name=..., value=...)` | Single number |
| `builder.const_i64(name, values)` | `INT64` vector, for example a shape |

- Always pass `name=`. Use `ctx.fresh_name(...)` to get a unique name.
- The same name with the same content returns the existing constant. The same name
  with other content raises `ValueError`.
- In the main graph, constants are stored as initializers. In the body of a
  function or loop, the builder creates `Constant` nodes, because ONNX Functions
  cannot have initializers. Therefore, do not add initializers to a graph directly.

## Dtypes and local work values

Values and constants keep the dtype of the JAX program. If an operator needs
another dtype, cast its input to a new value and cast the result back. Do not
change the original value, because other nodes may read it:

```python
from jax2onnx.plugins._utils import cast_value_to_dtype


def lower_in_float32(ctx, op_type, value, output):
    work_input = cast_value_to_dtype(ctx, value, ir.DataType.FLOAT, name_hint="work")
    work_output = ir.val(
        ctx.fresh_name("work_out"), dtype=ir.DataType.FLOAT, shape=value.shape
    )
    ctx.builder.op(op_type, [work_input], output=work_output)
    ctx.builder.op("Cast", [work_output], {"to": int(output.dtype)}, output=output)
```

- Setting `value.dtype` or `value.type` does not convert anything. Only a `Cast`
  node does.
- Use `Cast`, never `CastLike`. Versions of ONNX Runtime before 1.30 can
  [crash](../../about/dependencies.md#the-float16-initializer-optimizer-before-onnx-runtime-130)
  on `CastLike`.
- Every cast to a smaller dtype rounds. Cast back once at the end, not after every
  node, unless JAX rounds there, too.

## Short form

Many plugins use a shorter form, in which the operator is the name of the method:

```python
total = builder.Add(x, x, _outputs=["total"])
total.dtype = ir.DataType.FLOAT
total.shape = ir.Shape([2, 3])
```

`_outputs` is the number of outputs or a list of their names, never a single
string. `_domain` and `_version` set the domain and opset of the operator. All
other keyword arguments become attributes, also `name=`. Prefer `op` and
`op_multi_out` in new code: they accept existing output values, and mypy can check
them.

## Values belong to one graph

A node or value belongs to exactly one graph. To use a graph as a body, copy it
first:

```python
body = builder.graph.clone(allow_outer_scope_values=True)
```

The copy may still refer to values of the enclosing graph. Use it only where these
values are visible.

## Checks

The pre-commit hooks and the tests reject code in `converter/` and `plugins/` that

- imports `onnx`, or private modules of `onnx_ir` such as `onnx_ir._tape`,
- creates an initializer without `name=`,
- passes a string as `_outputs`,
- creates a `CastLike` node.

To check your changes without a commit, run:

```bash
poetry run python scripts/check_ir_builder_usage.py
```
