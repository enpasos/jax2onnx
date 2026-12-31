# Plugin System

A plugin translates one JAX primitive into ONNX nodes. This page shows how to
write and test a plugin. [Architecture](architecture.md) describes where the
converter calls it.

<a id="primitive-plugins"></a>

## A simple plugin

The plugin for `jax.lax.neg` needs only one method:

```python
import jax

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import NativeLoweringContext
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.neg_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.neg.html",
    onnx=[{"component": "Neg", "doc": "https://onnx.ai/onnx/operators/onnx__Neg.html"}],
    since="0.2.0",
    context="primitives.lax",
    component="neg",
    testcases=[
        {
            "testcase": "neg",
            "callable": lambda x: -x,
            "input_shapes": [(3,)],
            "post_check_onnx_graph": EG(["Neg:3"], no_unused_inputs=True),
        }
    ],
)
class NegPlugin(PrimitiveLeafPlugin):
    def lower(self, ctx: NativeLoweringContext, eqn: JaxprEqn) -> None:
        x = ctx.require_value_for_var(eqn.invars[0])
        output = ctx.allocate_value_for_var(
            eqn.outvars[0], name_hint=ctx.fresh_name("neg_out")
        )
        result = ctx.builder.op("Neg", [x], output=output)
        ctx.bind_value_for_var(eqn.outvars[0], result)
```

1. `require_value_for_var` returns the graph value of an input.
2. `allocate_value_for_var` creates the value of the output. It has the dtype and
   the shape that JAX determined.
3. `builder.op` adds a node that writes into this value.
4. `bind_value_for_var` connects the result with the JAX variable.

`jaxpr_primitive` is the name of the primitive in the JAXPR. To see the names in
your model, set the environment variable `J2O_PRINT_JAXPR=1`. The other arguments
of the decorator are for [tests and documentation](#test-cases).

The first export loads the plugins for JAX and for the installed libraries. A plugin
can also be part of your own project: import it before you call `to_onnx`. Each
primitive can have only one plugin. A second one replaces the first without a message.

- **Keep the import fast.** Do not create models or JAX arrays when the file is
  imported. A test fails if loading the plugins compiles a JAX program.
- **Optional libraries** such as Flax have a folder of their own and an entry in
  `plugins/_optional_libraries.py`. Do not import them outside of this folder.

## The `lower` method

- **Bind every output** to a value of the current graph. Only outputs that the
  JAXPR marks as unused can be left out.
- **Take dtypes and shapes from JAX**, that is, from `var.aval`. If an operator
  does not support the dtype,
  [cast locally](advanced_topics/onnx_ir_builder.md#dtypes-and-local-work-values).
- **Check `ctx.opset`** if an operator or attribute needs a newer opset. Use other
  operators for older opsets, or raise `NotImplementedError` and name the required
  opset.
- **Raise `NotImplementedError` for unsupported parameters.** An error is better
  than a wrong result.
- **Do not consider the installed ONNX Runtime.** The file must run with every
  supported version.
- **Do not import `onnx`.** Use `onnx_ir`.

The context `ctx` provides these methods:

| Method or property | Use |
| --- | --- |
| `require_value_for_var(var)` | Get an input. Literals become constants. |
| `allocate_value_for_var(var)` | Create an output |
| `bind_value_for_var(var, value)` | Connect an output with its value |
| `builder` | Add nodes and constants; see [ONNX IR Builder](advanced_topics/onnx_ir_builder.md) |
| `fresh_name(base)` | Create a unique name for a value |
| `cast_like(value, other)` | Cast to the dtype of another value |
| `try_evaluate_const(var)` | Get the number of an input as a NumPy array if it is known at export, otherwise `None` |
| `opset`, `normalization_mode` | Settings of the export |
| `get_symbolic_dim_origin(dim)` | Find the value and the axis that a variable dimension comes from |
| `bind_captured_arrays(vars, arrays)` | Bind the constants of a body; see [Subgraph Inputs](advanced_topics/subgraph_input_handling.md#constants-in-bodies) |

Older plugins use `register_primitive`, `get_value_for_var` or
`LoweringContextProtocol`. These still work, but should not be used in new
plugins.

### Variable dimensions

A dimension can be an expression such as `B` or `2*B + 1`. Converting it with
`int(dim)` raises an error.

- If an operator needs such a size at run time, for example as the shape of a
  `Reshape`, create it with `_lower_i64_vector(ctx, dims, name)` from
  `plugins/jax/lax/_index_utils.py`. The function accepts numbers and expressions.
- Dimensions with different names are independent, even if their sizes are equal
  in a test. Do not use the number of loop steps in place of the batch size. Test
  with batch sizes below and above the number of steps.

### Less code with existing helpers

- **A formula in JAX.** If JAX functions can compute a primitive, call
  `lower_decomposition(ctx, eqn, formula)` from `plugins/jax/core/_decomposition.py`
  in `lower`. Write repeated steps as `jax.lax.scan`, so that the graph does not grow
  with the size of the array.
- **Positions.** The model limits every position in `x[i]` to the array, as JAX does.
  If a formula uses only valid positions, lower it inside `with_valid_positions()`
  from `plugins/jax/lax/_positions.py`.
- **Padding.** Use `pad_spatial_axes` from `plugins/_paddings.py` for convolutions and
  pools, and `lower_pool` from `plugins/_pooling.py` for pooling layers. Do not write
  `auto_pad`: runtimes
  [calculate it differently](../about/dependencies.md#gaps-that-the-export-avoids).

## Define your own primitive

ONNX has operators for which JAX has no primitive. For example, `Shrink` moves all
values towards 0 by a limit and stops at 0. Written with JAX functions, it exports
as six nodes. This script exports it as one:

```python
import jax.numpy as jnp

from jax2onnx import to_onnx
from jax2onnx._compat.jax import JaxprEqn, Primitive, ShapedArray, batching
from jax2onnx.converter.typing_support import NativeLoweringContext
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)

shrink_p = Primitive("my_project.shrink")


def shrink(x, limit=0.5):
    return shrink_p.bind(x, limit=limit)


@shrink_p.def_impl
def shrink_impl(x, *, limit):
    return jnp.sign(x) * jnp.maximum(jnp.abs(x) - limit, 0)


@shrink_p.def_abstract_eval
def shrink_abstract_eval(x, *, limit):
    return ShapedArray(x.shape, x.dtype)


def shrink_batch(args, axes, **params):
    return shrink_p.bind(*args, **params), axes[0]


batching.primitive_batchers[shrink_p] = shrink_batch


@register_native_primitive(jaxpr_primitive=shrink_p.name)
class ShrinkPlugin(PrimitiveLeafPlugin):
    def lower(self, ctx: NativeLoweringContext, eqn: JaxprEqn) -> None:
        x = ctx.require_value_for_var(eqn.invars[0])
        output = ctx.allocate_value_for_var(eqn.outvars[0])
        limit = eqn.params["limit"]
        result = ctx.builder.op(
            "Shrink", [x], {"lambd": limit, "bias": limit}, output=output
        )
        ctx.bind_value_for_var(eqn.outvars[0], result)


model = to_onnx(lambda x: shrink(x) + 1, [("B", 4)])
assert [node.op_type for node in model.graph.node] == ["Shrink", "Add"]
```

| Part | Purpose |
| --- | --- |
| `bind` | Adds the primitive to the JAXPR. Arrays are positional, options are keyword arguments. Options must be hashable. |
| `def_impl` | Computes the result outside of an export, and defines the [gradient](#vmap-and-gradients) |
| `def_abstract_eval` | Tells JAX the dtype and shape of the result |
| `primitive_batchers` | Makes [`jax.vmap`](#vmap-and-gradients) work |

The plugins of jax2onnx define the primitive as `_PRIM` and the rule for dtype and
shape as `abstract_eval` in the class. The effect is the same.

## Patch a public function

A plugin can also translate an existing function such as `jnp.sin` or a layer such
as `nnx.Linear` as a whole. For this, it replaces the function by one that binds
the plugin's own primitive. The patch is active only during tracing, and only in the
thread that exports:

```python
from jax2onnx.plugins._patching import MonkeyPatchSpec


def shrink_patches():
    return [
        MonkeyPatchSpec(
            target="my_project.layers",
            attr="shrink",
            make_value=lambda original: shrink,
        )
    ]
```

The plugin returns this list from its class method `binding_specs()`.
[`plugins/jax/numpy/sin.py`](https://github.com/enpasos/jax2onnx/blob/main/jax2onnx/plugins/jax/numpy/sin.py)
is a complete example. For `jax.numpy`, the helper `jnp_binding_specs` creates the
list.

- **Keep the signature** of the original function, including positional and
  keyword arguments and defaults.
- **Call `original`** for arguments that the plugin does not support, or raise
  `NotImplementedError`. The converter then traces the original function. It does the
  same if a call has an argument that the patch does not declare, or if the patch
  needs a number that the model calculates, as in `int(x)`.
- **Weakly typed results need no code.** If the original function returns one, as
  `jnp.full((4,), 2.0)` does, the converter makes the result of the patch weakly typed,
  too.
- **64-bit types need no code.** A model can calculate a part in `jax.enable_x64()`. The
  rules of a primitive run in the mode of the call. The lowering runs in x64 mode if an
  operand or a result has 64 bits. After the part, a call in which all operands have 64
  bits uses the original function.
- **`def_impl` must accept exactly what the patch binds**, and compute the same as the
  original function. JAX calls it when the inputs of a recorded primitive are known.
- **Do not call the patched function** in `def_impl` or `def_abstract_eval`. It
  would call itself. Use the original function.

## `vmap` and gradients

jax2onnx derives missing rules from `def_impl`. You do not have to write rules for
gradients.

**Batching rule.** Write one only to keep an ONNX operator such as `Gemm` under
`jax.vmap`. Raise `NotImplementedError` for cases that the rule does not cover. The
derived rule then handles them. A wrong rule can produce wrong numbers without an
error.

| Primitive | Rule |
| --- | --- |
| Elementwise with one operand | `bind` again and keep the axis, as above |
| Elementwise with several operands | `broadcast_batcher_compat` from `plugins/jax/_batching_utils.py` |
| Any other | Move the mapped axis to the front and adapt all axis parameters, or apply `jax.vmap` to the original function |

`tests/extra_tests/test_vmap_consistency_guard.py` applies `jax.vmap` to the test
cases of all primitives and compares the export with JAX.

**Gradients.** If JAX cannot differentiate `def_impl`, register a rule with
`register_jvp_rule` from `plugins/jax/_autodiff_utils.py`, as `lax.fori_loop` does.
`tests/extra_tests/test_derivative_guard.py` compares the gradients with JAX.

## Primitives owned by another library

A primitive without a plugin is exported through its `def_impl`, if that function
consists of JAX operations. It needs a plugin only if the model should contain other
operators.

A library can define its own primitives and leave only the translation to jax2onnx.
Such a plugin needs no patches. Refer to the primitive by its name and do not
import the library, so that the plugin also loads without it.
[`plugins/lignax`](https://github.com/enpasos/jax2onnx/blob/main/jax2onnx/plugins/lignax/export_ops.py)
is an example.

For quantization, use the functions in `plugins/_qdq_utils.py`. They work for every
library:

| Function | Use |
| --- | --- |
| `quantize_linear`, `dequantize_linear` | Add the two ONNX operators and check the opset |
| `zero_point_like` | Create the zero point of a symmetric quantization. It must [always be present](../about/dependencies.md#gaps-that-the-export-avoids). |
| `is_dequantized(kernel)` | Check whether the kernel of a layer is quantized |
| `dense_on_dequantized_kernel` | Compute a dense layer in a form that ONNX Runtime can run with integers |

## Test cases

Tests are generated from the `testcases` of all plugins and examples. A test
exports the function, checks the graph, runs the model in ONNX Runtime and compares
the result with JAX.

```bash
poetry run python scripts/generate_tests.py
poetry run pytest -q tests/primitives/test_lax.py::Test_neg
```

Generate the tests again after you add a component. The generated files are not
committed.

One entry can create several tests:

- one with `float32` and one with `float64` (its name ends in `_f64`),
- if a shape contains `"B"`: one with a variable batch size (its name contains
  `_dynamic`) and one with the fixed size 3.

### Fields of the decorator

| Field | Meaning |
| --- | --- |
| `jaxpr_primitive` | Name of the primitive |
| `context`, `component` | Group and name, for example `primitives.lax` and `neg`. They determine the test file and the test class. |
| `jax_doc`, `onnx` | Links for the generated coverage tables |
| `since` | First version of jax2onnx with this component |
| `description` | Short description |
| `testcases` | List of test cases |

### Fields of a test case

| Field | Meaning |
| --- | --- |
| `testcase` | Name of the test and of the ONNX file |
| `callable` | Function to export |
| **Inputs** | |
| `input_shapes` | Shapes. The test uses random numbers of these shapes. |
| `input_dtypes` | Dtypes for `input_shapes`. The default is `float32`. |
| `input_values` | Fixed arrays, used instead of `input_shapes` |
| **Options of the export** | |
| `opset_version`, `input_params`, `input_names`, `output_names`, `inputs_as_nchw`, `outputs_as_nchw`, `normalization_mode`, `prng_mode` | Passed to `to_onnx` |
| **Selection of tests** | |
| `run_only_f32_variant`, `disable_float64_test` | No test with `float64` |
| `run_only_f64_variant` | Only the test with `float64` |
| `run_only_dynamic` | Only the test with a variable batch size |
| **Checks** | |
| `post_check_onnx_graph` | Expected structure; see [expect_graph](advanced_topics/expect_graph_reference.md) |
| `expected_output_shapes`, `expected_output_dtypes` | Expected outputs. `x64_expected_output_shapes` replaces the shapes in the test with `float64`. |
| `rtol`, `atol` | Tolerances. The default is 1e-5 for `float32` and 1e-7 for `float64`. With the suffix `_f32` or `_f64`, they apply to one of both tests. |
| `expected_number_of_function_instances` | Expected number of ONNX Functions |
| `runtime_input_values`, `post_check_onnx_runtime` | Additional inputs, and a function that checks the outputs of ONNX Runtime |
| `check_onnx_load`, `check_onnx_shape_inference`, `check_deployment_readiness_report` | Additional checks with the tools of ONNX |
| `skip_numeric_validation` | No comparison with JAX. Allowed only for cases that are listed in `test_do_not_skip_numeric_validation.py`. |

In a `callable`, write `lambda x: jnp.sin(x)` instead of `jnp.sin`. The second form
keeps the function from before the patch, so the test would not use the plugin.

### Modules with weights

A test case must not create a module when the file is imported. Use
`construct_and_call`, which creates it separately for each test:

```python
from flax import nnx

from jax2onnx.plugins.plugin_system import (
    construct_and_call,
    register_example,
    with_requested_dtype,
    with_rng_seed,
)

linear_test = {
    "testcase": "small_linear",
    "callable": construct_and_call(
        nnx.Linear,
        in_features=4,
        out_features=8,
        dtype=with_requested_dtype(),
        rngs=with_rng_seed(0),
    ),
    "input_shapes": [("B", 4)],
}
```

| Placeholder | Replaced by |
| --- | --- |
| `with_requested_dtype()` | `float32` or `float64`, depending on the test |
| `with_rng_seed(seed)` | `nnx.Rngs(seed)` |
| `with_prng_key(seed)` | `jax.random.PRNGKey(seed)` |

### Examples

A model that consists of supported parts needs no plugin. To test it and to list it
among the [example models](../user_guide/examples.md), register it:

```python
register_example(
    component="SmallLinear",
    description="A single linear layer.",
    context="examples.nnx",
    children=["nnx.Linear"],
    since="0.22.0",
    testcases=[linear_test],
)
```

`children` names the components that the example uses. The test cases have the same
fields as above.

## Errors and their causes

| Message or symptom | Cause |
| --- | --- |
| `No plugins registered for primitive '...'` | There is no plugin with this name, and JAX cannot trace the `def_impl` of the primitive. The name can differ from `jaxpr_primitive`, the file can fail to import (see the log), or a patch is missing. |
| `... has unbound input` | The body of a loop or function uses a value that was not passed to it; see [Subgraph Inputs](advanced_topics/subgraph_input_handling.md) |
| `... did not bind output` | `lower` does not call `bind_value_for_var` for an output |
| `... to disconnected value` | The bound value is not the output of a node in this graph. Pass it as `output=`. |
| Endless recursion during tracing | `def_abstract_eval`, `def_impl` or a patch calls the patched function |
| Only the test with `float64` fails | The module is not created with `with_requested_dtype()`, or ONNX Runtime has [no kernel](../about/dependencies.md#onnx-runtime-kernel-gaps) |
