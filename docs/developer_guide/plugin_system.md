# Plugin System

The plugin system is the extension point that keeps primitive-specific lowering
out of the converter core. A plugin teaches `jax2onnx` how to recognize a JAX
primitive or high-level callable during tracing, and how to lower the resulting
JAXPR equation into `onnx_ir`.

Read this page together with:

- [Architecture Overview](architecture.md) for the core/plugin boundary.
- [ONNX IR Builder Guide](advanced_topics/onnx_ir_builder.md) for builder and
  metadata rules.
- [Expect Graph Reference](advanced_topics/expect_graph_reference.md) for
  structural testcase checks.
- [ONNX Functions](../user_guide/onnx_functions.md) for user-facing
  `@onnx_function` behavior.

## Responsibilities

| Layer | Owns |
| --- | --- |
| `conversion_api` | Plugin discovery/activation, JAXPR tracing, equation dispatch, value binding checks, model finalization. |
| `PrimitiveLeafPlugin` | Primitive metadata, optional tracing-time bindings, abstract eval, and ONNX IR lowering. |
| `FunctionPlugin` | `@onnx_function` registration, function-body tracing, `FunctionScope` lowering, call-site emission. |
| `register_example` | Example/test metadata that does not introduce a new primitive. |
| Generated tests/docs | Numeric checks, structural checks, component coverage, examples, and ONNX operator coverage derived from metadata. |

The converter dispatches by `eqn.primitive.name`. It does not choose how a
primitive maps to ONNX. That mapping belongs in the plugin.

## Registry and Activation

Plugins live under `jax2onnx/plugins/`. Registration happens as a side effect of
importing a plugin module, once per process:

- `import_conversion_plugins()` runs before an export. It imports the plugins
  for JAX and for the libraries that can be imported. A library that a model can
  do without has its own folder and an entry in `_optional_libraries.py`. Code
  outside that folder must not import it; a patch target such as
  `"flax.linen.gelu"` is skipped when the library is missing.
- `import_all_plugins()` also imports `plugins/examples/`. Tests, documentation
  and scripts use it.

Every first export pays for what a module does while it loads. Build test models
with `construct_and_call(...)` and write test inputs as NumPy arrays. A test
fails if loading the plugins compiles a JAX program.

There are three main registries:

| Registry | Key | Value |
| --- | --- | --- |
| `PLUGIN_REGISTRY` | JAXPR primitive name string | `PrimitiveLeafPlugin` or `FunctionPlugin` instance |
| `ONNX_FUNCTION_PLUGIN_REGISTRY` | qualified Python target name | `FunctionPlugin` reference |
| `EXAMPLE_REGISTRY` | `{context}::{component}` | example metadata from `register_example(...)` |

During conversion, `_activate_plugin_worlds()` does this:

1. import the plugins that an export can need;
2. apply registered function patches through `apply_monkey_patches()`;
3. enter every `PrimitiveLeafPlugin.plugin_binding()` context;
4. bind leaf-plugin abstract eval where needed;
5. derive the missing derivative and batching rules of custom primitives;
6. trace with `jax.make_jaxpr`;
7. restore all patches when tracing exits.

Nested ONNX Function body tracing uses a matching activation path so function
bodies see the same primitive bindings as the top-level trace.

## Primitive Plugins

Most primitive support is implemented as a subclass of `PrimitiveLeafPlugin`
registered with `@register_native_primitive(...)`. The complete example below matches `NegPlugin` in
`jax2onnx/plugins/jax/lax/neg.py`: require the input, allocate an output with
the traced dtype and shape, emit into that value, and bind it explicitly.

```python
import jax

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import NativeLoweringContext
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import PrimitiveLeafPlugin, register_native_primitive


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
        x_var = eqn.invars[0]
        out_var = eqn.outvars[0]

        x_val = ctx.require_value_for_var(x_var)
        out_spec = ctx.allocate_value_for_var(
            out_var, name_hint=ctx.fresh_name("neg_out")
        )

        result = ctx.builder.op("Neg", [x_val], output=out_spec)
        ctx.bind_value_for_var(out_var, result)
```

This is the common shape. More complex plugins may also define a custom JAX
primitive (`_PRIM`), `abstract_eval`, batching rules, JVP/transpose rules, and
binding specs.

## Registering Metadata

`@register_native_primitive(...)` stores every keyword argument as plugin metadata and
registers the plugin instance under `jaxpr_primitive`.

This decorator declares `lower(ctx, eqn) -> None`: the lowering binds its own
outputs. Registration stores the bound method directly, without inspecting its
signature, annotation, or return value. All first-party primitive plugins use
this contract. `FunctionPlugin` uses the same explicit registry entry point.

`@register_primitive(...)` remains available for legacy extensions, including
`lower(ctx, eqn, params)` and returned-value lowerings. Raw assignments to
`PLUGIN_REGISTRY[name]` also pass through the legacy adapter, unless the same
object was explicitly registered as native and its identity is still known.
Registry reads and snapshots return the original plugin objects. The weak
identity catalog preserves native aliases/restoration without retaining removed
plugins; objects without weak-reference support still register natively, while
later raw assignments use the legacy adapter. Native code should use the
explicit decorator or `PLUGIN_REGISTRY.register_canonical(name, plugin)`.

Important top-level metadata fields:

| Field | Purpose |
| --- | --- |
| `jaxpr_primitive` | Registry key. Must match `eqn.primitive.name`. |
| `jax_doc` | Source documentation for the JAX/Flax API. Used by generated docs. |
| `onnx` | List of ONNX components this lowering emits or depends on. |
| `since` | First jax2onnx version that supports the component. |
| `context` | Grouping namespace such as `primitives.lax` or `primitives.nnx`. |
| `component` | Stable component name used for generated tests and docs. |
| `description` | Optional human-readable summary. |
| `children` | For examples, child components used by the example. |
| `testcases` | Generated test inputs, expectations, and structural checks. |

Avoid duplicate `jaxpr_primitive` keys. The registry is mutable, so a later
import can overwrite an earlier entry; that is not a supported extension model.

## Binding Specs

A plugin only needs binding specs when ordinary JAX tracing would not emit the
primitive you want to lower. Direct `jax.lax` primitives often do not need
patching. High-level APIs such as `jax.numpy.*`, Flax NNX modules, or custom
wrappers often do.

New primitive plugins should implement:

```python
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec


class SomePlugin(PrimitiveLeafPlugin):
    @classmethod
    def binding_specs(cls) -> list[AssignSpec | MonkeyPatchSpec]:
        return [
            AssignSpec("jax.numpy", "some_prim", cls._PRIM, delete_if_missing=True),
            MonkeyPatchSpec(
                target="jax.numpy",
                attr="some_function",
                make_value=lambda original: make_wrapper(original, cls._PRIM),
            ),
        ]
```

Use `AssignSpec` to install or expose a primitive object. Use `MonkeyPatchSpec`
to wrap an existing function or method so tracing calls `cls._PRIM.bind(...)`.

Patch rules:

- Patches must be scoped. They are applied only while tracing and restored on
  exit.
- Preserve the public function's positional and keyword calling conventions.
  Bind tensor arguments as primitive operands and static options as named
  parameters. For example, a GELU wrapper with signature
  `wrapper(x, approximate=True)` must call
  `primitive.bind(x, approximate=approximate)` even when the caller passes
  `approximate` positionally; forwarding both values as operands changes the
  primitive's arity and loses the requested option during lowering.
- For a call that the plugin cannot lower, the wrapper calls the original
  implementation or raises `NotImplementedError`. The converter then traces the
  original function, whose simpler operations may have an ONNX equivalent. The same
  happens if a call passes an argument that the wrapper does not declare, and if the
  wrapper needs a number that is not known during tracing, as in
  `int(upper)` for a calculated bound of `lax.fori_loop`.
- Results that JAX types weakly, such as `jnp.full((2,), 2.0)`, need no extra code.
  The patch wrapper compares such calls with the original function and restores the
  weak type. If the dtype differs, it traces the original function instead.
- The wrapper runs only in the thread that exports a program. A call from another
  thread reaches the original function.
- Do not seed, allocate modules, or capture mutable state inside the patch
  wrapper.
- `patch_info()` exists for older compatibility paths. Prefer
  `binding_specs()` for new primitive plugins.

## Abstract Eval, Batching, and Autodiff

Custom primitives must be usable by JAX before the converter can lower them.
A primitive that is emitted during tracing needs abstract eval and an
implementation (`def_impl`) that calls the original function.

JAX transforms a patched function in one of two ways:

- `jax.grad(f)` or `jax.vmap(f)` calls the patched function directly. Without a
  rule of its own, the patch declines the call, and JAX transforms the original
  function.
- `jax.jit`, `lax.scan`, `lax.cond` and `jax.checkpoint` record the primitive
  first. JAX then transforms the recorded primitive. `derive_missing_rules` in
  `jax2onnx/plugins/jax/_autodiff_utils.py` derives the rule from `def_impl`.

Guidelines:

- Define `abstract_eval(*avals, **params)` on the plugin when the output shape
  or dtype can be inferred from abstract values.
- Do not call the patched public function from `abstract_eval`; that can recurse
  back into the same primitive.
- `def_impl` must compute exactly what the original function computes, for every
  operand that the patch or the batching rule binds.
- Do not write derivative rules. JAX knows the derivative of the original function.
  `tests/extra_tests/test_derivative_guard.py` differentiates a recorded testcase
  of each component and compares the export with JAX.
- Register a batching rule only if it keeps the ONNX operator, for example `Gemm`.
  Raise `NotImplementedError` in the cases that it does not cover. The derived rule
  takes them.
- A batching rule must keep the mapped axis apart from the axes of each sample.
  Rebind the primitive unchanged only when it is elementwise and its operands
  share one shape. Otherwise move the mapped axis to the front and shift axis
  parameters, align operands of lower rank behind that axis, or delegate to
  `jax.vmap` of the original implementation; then report batch axis 0.
  `tests/extra_tests/test_vmap_consistency_guard.py` wraps every primitive
  testcase in `jax.vmap` and compares the export with JAX.
- A primitive whose implementation cannot be differentiated registers its rule with
  `register_jvp_rule`, as `lax.fori_loop` does.

## Lowering Contract

New native lowerings receive a `NativeLoweringContext` and a JAXPR equation.
Its builder exposes the closed `IRBuilderAPI`, so direct `ctx.builder` calls
are checked without an extra annotation. The context provides public value,
constant, naming, and symbolic-shape operations; converter bookkeeping belongs
to the internal `ConverterContext` contract. The existing
`LoweringContextProtocol` name remains a compatibility alias for older plugins
that use dynamic builder shorthand or internal context state.

The lowering contract is strict:

1. all non-literal inputs must already be bound before `lower(...)` runs;
2. the plugin emits connected `onnx_ir` nodes and values;
3. every non-drop output var must be bound before the equation completes;
4. the canonical method returns `None`; the plugin binds its outputs explicitly.

`PluginRegistry` preserves original plugin objects for metadata and tracing
activation, while preparing one typed `(ctx, eqn) -> None` call at registration.
`register_native_primitive` or `register_canonical` explicitly declares the
canonical contract; annotations alone do not select it. The equation loop calls
that method directly and checks graph ownership; it does
not inspect signatures or interpret returned values.

Existing extensions with `lower(ctx, eqn, params)`, unannotated or return-style
`lower` methods, and `get_handler(converter)` use a registration adapter. The
adapter binds returned values and preserves partial bindings and drop variables.
Only this legacy boundary resolves old name-only value aliases to the actual
graph value. Native bindings must point to values owned by the current graph;
a foreign or detached value with the same name cannot satisfy that contract.
`PLUGIN_REGISTRY` remains a mutable mapping of original objects, including
assignment, lookup, iteration, aliases, removal, and dictionary snapshots.

Core context methods used most often:

| API | Use |
| --- | --- |
| `ctx.lookup_value_for_var(var)` | Read an existing binding without allocating nodes or initializers. Returns `None` for unbound vars and literals. |
| `ctx.require_value_for_var(var, ...)` | Require an input binding; materialize literals in the current graph or Function scope. A missing non-literal binding is an error. |
| `ctx.allocate_value_for_var(var, ...)` | Reuse an unproduced placeholder or allocate a fresh writable output, preserving existing values and their metadata. |
| `ctx.get_value_for_var(var, ...)` | Compatibility convenience that combines lookup, literal materialization, and output allocation. Prefer explicit require/allocate operations in new lowerings. |
| `ctx.bind_value_for_var(var, value)` | Bind an equation output var to a produced `ir.Value`. |
| `ctx.bind_const_for_var(var, array)` | Bind a JAXPR constvar. Top-level graphs use initializers; Function bodies use `Constant` nodes. |
| `ctx.bind_captured_arrays(vars, arrays)` | Bind the `consts` of a traced JAXPR. Every scope binds its captures here, so an array declared through `to_onnx(state=...)` cannot enter the graph as a constant unnoticed. |
| `ctx.fresh_name(base)` | Create deterministic per-context names. |
| `ctx.builder` | Emit ONNX IR nodes through the project builder wrapper. |
| `ctx.try_evaluate_const(var)` | Evaluate a known constant producer when a lowering needs static data. |
| `ctx.ensure_external_flag(name, var)` | Route dynamic call parameters into graph/function inputs where needed. |

Lowering guardrails:

- Emit normal nodes through `ctx.builder`.
- Prefer typed `builder.op(..., output=value)` or
  `builder.op_multi_out(..., outputs=[...])` when emitting into allocated values.
  Existing dynamic shorthand must pass `_outputs=[...]`, never `_outputs="name"`.
- Stamp or preserve dtype/shape metadata on produced values.
- Reuse pre-allocated output values when identity matters.
- Keep converter/plugins IR-only; do not import ONNX protobuf types in lowering
  code.
- Use shared shape/constant helpers when available instead of ad hoc tensor
  construction.

The core validates both sides of the equation. `assert_eqn_inputs_bound` catches
unbound inputs before the plugin runs. `assert_eqn_outputs_bound` catches missing
or disconnected outputs after it runs. `finalize_eqn_lowering_outputs` remains a
legacy compatibility helper for callers that supply returned values.
For optimizer work, use the
[graph rewrite reference](advanced_topics/ir_optimizer.md#graph-rewrite-reference)
to preserve graph outputs, metadata, and ownership through public IR mutation APIs.

### Lowering through JAX Operations

A primitive that a JAX formula can express needs no ONNX nodes of its own.
`lower_decomposition(ctx, eqn, formula, **params)` in
`plugins/jax/core/_decomposition.py` traces the formula for the operands of the
equation and lowers it with the registered plugins. It raises an error if the
formula returns other shapes or types than the primitive.

If a formula takes one step per row or column, write the steps as
`jax.lax.scan`. The scan exports as a `Loop`, and the number of nodes stays the
same for every size. `plugins/jax/lax/_matrix_formulas.py` does this for matrix
factorizations.

A formula can read `x[i]` at positions that are always valid. Lower it inside
`with_valid_positions()` from `plugins/jax/lax/_positions.py` then. Without this context,
the model moves every position into the array, as JAX does for `x[i]`.

### Paddings and Unknown Sizes

`pad_spatial_axes(...)` in `plugins/_paddings.py` translates the padding of a convolution
or a pool. It returns the attributes of the ONNX operator. If no attribute can express the
padding, or if a supported runtime calculates it wrongly, a `Pad` node adds the elements.
Do not write `auto_pad` by hand: runtimes calculate it differently for dilated windows and
for windows smaller than the stride (see the [kernel gaps](../about/dependencies.md)).

`lower_pool(...)` in `plugins/_pooling.py` exports a pooling layer as one `MaxPool` or
`AveragePool`. The layers of Flax and Equinox share it.

`_lower_i64_vector(ctx, values, name)` in `plugins/jax/lax/_index_utils.py` turns a list
of numbers and unknown sizes, such as `[3, H // 2]`, into one INT64 vector. Known numbers
become a constant.

### Primitives Owned by Another Library

A primitive without a plugin is exported through its `def_impl`, if this function consists
of JAX operations (`plugins/jax/core/_own_implementation.py`). Write a plugin only if the
model needs other operators.

A library can define its own JAX primitive, including abstract evaluation and
batching, and leave only the ONNX lowering to jax2onnx. Register such a plugin
under the primitive's name. It needs no binding specs and no tracing-time patch,
and the lowering must not import the library: registration happens by name, so
the plugin loads whether or not the library is installed. Only testcases need
the library; leave them empty when its import fails. `plugins/lignax` is the
reference implementation.

For quantization, emit nodes through `plugins/_qdq_utils.py`. Its functions take
IR values and ONNX parameters, check the target opset and know nothing about the
library. A new binding only translates its operands:

- `quantize_linear(...)` and `dequantize_linear(...)` emit the two nodes;
- `zero_point_like(...)` builds the explicit zero point of a symmetric
  quantization. It is required; see the
  [kernel gaps](../about/dependencies.md#onnx-runtime-kernel-gaps).

A layer plugin does not need to know the library either. When
`is_dequantized(kernel)` holds, it lowers through
`dense_on_dequantized_kernel(...)`, the dense form that ONNX Runtime turns into
`QGemm` or `MatMulIntegerToFloat`. `eqx.nn.Linear` and Flax `nnx.Linear` do so.

## Function Plugins and `@onnx_function`

`@onnx_function` registers a `FunctionPlugin` under the primitive name
`onnx_fn::<qualified-target-name>`. It is user-facing, but its implementation is
part of the plugin system.

During tracing, the function plugin patches the target callable or class
`__call__` so a function primitive appears in JAXPR. During lowering, it:

1. resolves the original callable or instance;
2. builds a `FunctionKey` from target name, input avals, and capture signature;
3. reuses a cached `ir.Function` when the key matches;
4. otherwise creates a `FunctionScope` child `IRContext`;
5. maps parent inputs and dynamic call parameters to function inputs;
6. retraces and lowers the callable body inside the child context;
7. emits constants as `Constant` nodes because ONNX Function bodies cannot own
   initializers;
8. attaches the resulting `onnx_ir.Function` to the parent model;
9. emits a call-site node in the parent graph.

`FunctionScope.end(outputs)` finalizes the graph once and returns the native
function stored by the registry and attached to the enclosing context. Its
graph owns the formal inputs, outputs, and nodes; there is no parallel
`FunctionDef` snapshot. A native graph clone preserves ownership independently
of the construction context, including names, metadata, and opset imports.

The native entry point `_lower_in_context` reads as preparation, registry lookup,
optional body construction, and call emission. `DynamicCapture` stores each
parameter's name, tracing spec, and bound parent `ir.Value`; `FunctionCaptures`
keeps these records in signature order beside static kwargs and fingerprints.
No partially populated dictionaries are passed between phases. Dynamic keyword
values travel as regular JAX primitive operands, with hashable index references
preserving their keyword names. JAX can therefore track their dependencies
through control flow, dead-code elimination, and batching. The shared argument
decoder reconstructs positional arguments and keywords at each boundary;
Function captures require no private tracer-frame lookup. Static Python
configuration stays in primitive parameters.

Static configuration uses value-based cache keys for supported scalars, arrays,
and recursive containers. Mutable built-in containers and NumPy arrays are
snapshotted when the primitive is bound. Array digests accelerate lookup;
exact content comparison determines equality. Object-array addresses and
`repr` strings do not establish equivalence. Opaque configuration values
conservatively receive separate function definitions and must remain stable
during conversion. Abstract evaluation decodes parameters inside its tracing
closure: only regular operands become JAX abstract inputs, while static modes,
booleans, and shape configuration remain Python values.

The initial export trace may promote declared `input_params` to runtime flags.
Function-body tracing already receives those flags as explicit operands, so
explicit Python constants in that body remain constants. Control-flow children
inherit this policy from their enclosing context. This prevents an inner call
such as `deterministic=False` from selecting a same-named outer flag.
Omitted keywords in Function bodies retain the callee's Python defaults;
forward a flag explicitly when the callee should receive it.

`IRContext.create_child_context(scope="function" | "control_flow")` owns the
common settings and recording/registry inheritance. Function scopes mirror
inputs into fresh formal values and remap symbolic origins; control-flow scopes
retain lexical origins and publish local function definitions to the enclosing
model. The child never receives the parent's parameter-to-IR-value dictionary.
Function tracing uses `try/finally` to restore activation state even on failure.
Only `If` permits lazy lexical capture of variables and external BOOL call
parameters; Loop and scan keep their explicit carried-input contracts. See
[control-flow body inputs](advanced_topics/subgraph_input_handling.md).

`unique=True` changes the capture signature from object identity to a stable
fingerprint of the callable/function state, so equivalent blocks can share one
Function body while different state produces separate bodies. Namespace and type
overrides are validated at registration time to avoid registry collisions.

Keep user-facing usage details in [ONNX Functions](../user_guide/onnx_functions.md).
Keep implementation details here and in tests under `tests/extra_tests/converter/`.

## Example Metadata

Use `register_example(...)` when you want generated tests and docs for a
composition of existing primitives, without introducing a new primitive.

```python
from jax2onnx.plugins.plugin_system import (
    construct_and_call,
    register_example,
    with_rng_seed,
)


register_example(
    component="CNN",
    description="A simple convolutional neural network.",
    context="examples.nnx",
    children=["nnx.Conv", "nnx.Linear", "nnx.avg_pool", "nnx.relu"],
    since="0.2.0",
    testcases=[
        {
            "testcase": "simple_cnn",
            "callable": construct_and_call(CNN, rngs=with_rng_seed(0)),
            "input_shapes": [("B", 28, 28, 1)],
            "expected_output_shapes": [("B", 10)],
        }
    ],
)
```

Examples are stored in `EXAMPLE_REGISTRY`, then consumed by the same generated
test and documentation tooling as primitive metadata.

## Testcase Metadata

Generated tests load all plugin and example metadata, expand dynamic/concrete
variants, expand f32/f64 variants, convert via public `to_onnx(...)`, run
optional structural checks, and run numeric validation when concrete
`input_values` are available.

Common testcase fields:

| Field | Purpose |
| --- | --- |
| `testcase` | Stable generated test/model name. |
| `callable` | Function or `construct_and_call(...)` object. |
| `input_shapes` | Shape specs; `"B"` triggers dynamic plus concrete variants unless restricted. |
| `input_dtypes` | Dtypes paired with `input_shapes`. |
| `input_values` | Concrete values used for tracing specs and numeric validation. |
| `input_params` | Keyword parameters supplied to the callable and optionally materialized as graph inputs. |
| `expected_output_shapes` | Output shape assertions after export. |
| `expected_output_dtypes` | Output dtype assertions after export. |
| `post_check_onnx_graph` | `expect_graph(...)` structural predicate. |
| `runtime_input_values` | Additional concrete input sets for ONNX Runtime contract checks. |
| `post_check_onnx_runtime` | Callable invoked with runtime inputs and ONNX outputs for per-example contracts. |
| `run_only_dynamic` | Skip the concrete variant for symbolic-shape tests. |
| `run_only_f32_variant` | Skip generated f64 variant. |
| `run_only_f64_variant` | Generate only the f64 variant. |
| `disable_float64_test` | Keep f32 only for tests that cannot safely run in f64. |
| `opset_version` | Override the default opset for this testcase. |
| `inputs_as_nchw` / `outputs_as_nchw` | Request public IO layout bridges. |
| `input_names` / `output_names` | Public graph IO name overrides. |
| `skip_numeric_validation` | Keep export/structure checks but skip runtime allclose. |
| `check_onnx_load` | Run ONNX checker after serialization. |
| `check_onnx_shape_inference` | Run ONNX shape inference after serialization. |
| `check_deployment_readiness_report` | Build the internal deployment-readiness summary and require checker plus shape inference success. |
| `expected_number_of_function_instances` | Assert expected FunctionProto count for ONNX Function tests. |

`callable_factory` is no longer supported. Use `construct_and_call(...)` so the
test generator can instantiate a fresh callable under the requested dtype.

## Deterministic Callable Helpers

Use these helpers from `jax2onnx.plugins.plugin_system` in metadata:

| Helper | Use |
| --- | --- |
| `construct_and_call(Constructor, *args, **kwargs)` | Store a module constructor and instantiate it per generated dtype. |
| `with_requested_dtype()` | Placeholder argument resolved to the generated dtype. |
| `with_rng_seed(seed)` | Placeholder that builds fresh `nnx.Rngs(seed)` per instantiation. |
| `with_prng_key(seed)` | Placeholder that builds a fresh JAX PRNG key per instantiation. |

Do not treat dtype/RNG placeholders as methods on the factory object; they are
constructor arguments resolved later by the generated test harness.

Pass placeholders as constructor arguments instead:

```python
construct_and_call(
    MyModule,
    dtype=with_requested_dtype(),
    rngs=with_rng_seed(0),
)
```

This keeps module construction deterministic across f32/f64 variants and avoids
import-time RNG state.

## Generated Coverage

Primitive and example metadata is the source for:

- generated pytest classes under `tests/primitives/` and `tests/examples/`;
- `docs/user_guide/supported_components.md`;
- `docs/user_guide/examples.md`;
- `docs/user_guide/onnx_operator_coverage.md`.

Keep metadata user-oriented. It should describe supported components, examples,
ONNX operators, and durable tests. Release plans, temporary audits, and
one-off migration notes belong outside generated user documentation.

## Review Checklist

Before adding or changing a plugin:

- Verify the JAXPR primitive name.
- Keep primitive semantics in the plugin, not in `conversion_api`.
- Use `binding_specs()` only when tracing needs a custom primitive.
- Implement abstract eval, batching, and AD support needed by the testcase.
- Emit IR through `ctx.builder` with sequence-valued `_outputs`.
- Preserve dtype/shape metadata on produced values.
- Add focused `expect_graph(...)` checks for durable structure.
- Use `construct_and_call(...)` and RNG/dtype placeholders for module examples.
- Run the focused generated pytest target for the component.
- Run builder/policy checks when touching lowering infrastructure.

## Failure Modes

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `No plugins registered for primitive ...` | Plugin module was not imported, wrong `jaxpr_primitive`, or binding did not emit the intended primitive. The primitive also has no `def_impl` that JAX can trace. | Check plugin import path, registry key, and `binding_specs()`. The cause of the error shows why `def_impl` was not used. |
| JAX tracing recurses or hangs | `abstract_eval` or a patch wrapper calls the patched public function again. | Call a `lax.*` helper, the stored original implementation, or pure shape logic. |
| `unbound input` before lowering | A nested body/function input was not mapped, or a literal/const was not bound. | Fix body input wiring or use `require_value_for_var` to expose the missing var. |
| `did not bind output` | Lowering forgot to bind or return a produced value. | Bind every non-drop outvar or return the exact `ir.Value` sequence. |
| `disconnected value` | Lowering bound a placeholder that is not produced by a graph node/input/initializer. | Emit the node with that value as output, or bind the actual produced value. |
| Extra graph inputs remain | Lowering introduced unused inputs or function params. | Add focused structural checks and inspect pruning/signature rules. |
| f64 variant fails unexpectedly | Callable construction or metadata ignores generated dtype. | Use `construct_and_call(...)` with `with_requested_dtype()` placeholders. |
