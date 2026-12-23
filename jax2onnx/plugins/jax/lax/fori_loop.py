# jax2onnx/plugins/jax/lax/fori_loop.py

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, ClassVar, cast

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir
from jax import tree_util
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._patching import AssignSpec, MonkeyPatchSpec
from jax2onnx.plugins.jax.lax._control_flow_utils import (
    LoopCallParameters,
    builder_cast,
    builder_identity,
    builder_loop,
    clone_value_for_subgraph,
    create_loop_header_inputs,
    lower_jaxpr_eqns,
    make_subgraph_context,
    relax_value_to_rank_only,
)
from jax2onnx.plugins.jax.lax._index_utils import _scalar_i64
from jax2onnx._compat.jax import ClosedJaxpr, Jaxpr, Primitive, ad, jaxpr_as_fun
from jax2onnx.plugins.jax._autodiff_utils import register_jvp_rule
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    construct_and_call,
    register_native_primitive,
    with_requested_dtype,
)


def _canon_int(value: int | np.integer) -> np.integer:
    use_int64 = bool(jax.config.read("jax_enable_x64"))
    return np.int64(value) if use_int64 else np.int32(value)


def model_fn(x: Any) -> Any:
    steps = 5

    def body_func(index: Any, args: tuple[Any, Any]) -> tuple[Any, Any]:
        x_val, counter = args
        x_val = x_val + 0.1 * x_val**2
        counter = counter + 1
        return x_val, counter

    return jax.lax.fori_loop(0, steps, body_func, (x, 0))


def _fori_loop_example(dtype: Any) -> Callable[[], jax.Array]:
    def call() -> jax.Array:
        return jax.lax.fori_loop(
            0,
            5,
            lambda i, args: (args[0] + 0.1 * args[0] ** 2, args[1] + 1),
            (jnp.array([1.0], dtype=dtype), 0),
        )[0]

    return call


def _fori_loop_loss(w: Any, b: Any, x: Any) -> Any:
    # ``w`` and ``b`` are closure values of the body, so their cotangents
    # accumulate across iterations; the index enters through ``i``.
    def body(i: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        value, total = carry
        value = jnp.sin(value * w) + b * i.astype(value.dtype)
        return value, total + jnp.sum(value * value)

    value, total = jax.lax.fori_loop(1, 5, body, (x, jnp.zeros((), x.dtype)))
    return jnp.sum(value) + total


def _fori_loop_grad(w: Any, b: Any, x: Any) -> Any:
    return jax.grad(_fori_loop_loss, argnums=(0, 1, 2))(w, b, x)


def _fori_loop_jvp(w: Any, b: Any, x: Any) -> Any:
    return jax.jvp(lambda x_in: _fori_loop_loss(w, b, x_in), (x,), (jnp.ones_like(x),))


def _fori_loop_nested_grad(w: Any, x: Any) -> Any:
    def loss(w_in: Any, x_in: Any) -> Any:
        def outer(i: Any, carry: Any) -> Any:
            return jax.lax.fori_loop(0, 2, lambda j, c: jnp.tanh(c * w_in), carry)

        return jnp.sum(jax.lax.fori_loop(0, 3, outer, x_in))

    return jax.grad(loss, argnums=(0, 1))(w, x)


def _fori_loop_int_operands_loss(w: Any, x: Any) -> Any:
    # A boolean mask, an index array and an integer counter enter the loop as
    # non-scalar integer or boolean operands, which have no float tangent.
    mask = jnp.arange(3) % 2 == 0
    order = jnp.array([2, 0, 1])

    def body(i: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        value, counts = carry
        value = jnp.where(mask, jnp.sin(value * w), value[order] * 0.5)
        return value, counts + i

    value, counts = jax.lax.fori_loop(0, 3, body, (x, jnp.zeros((3,), dtype=jnp.int32)))
    return jnp.sum(value) + jnp.sum(counts).astype(value.dtype)


def _fori_loop_grad_int_operands(w: Any, x: Any) -> Any:
    return jax.grad(_fori_loop_int_operands_loss, argnums=(0, 1))(w, x)


def _fori_loop_jvp_int_operands(w: Any, x: Any) -> Any:
    return jax.jvp(
        lambda x_in: _fori_loop_int_operands_loss(w, x_in), (x,), (jnp.ones_like(x),)
    )


def _build_body_graph(
    parent_ctx: LoweringContextProtocol,
    jaxpr: Jaxpr,
    state_prototypes: "Sequence[ir.Value]",
    *,
    lower: int,
    num_consts: int,
) -> tuple[ir.Graph, LoopCallParameters]:
    body_ctx = make_subgraph_context(parent_ctx, prefix="fori_body")
    call_params = LoopCallParameters(parent_ctx, body_ctx)
    builder = getattr(body_ctx, "builder", None)
    if builder is None:
        raise AttributeError("Subgraph context missing builder for fori_loop body")

    iter_input, cond_input = create_loop_header_inputs(body_ctx)

    # Bind the iteration index, casting to the requested dtype when needed.
    iter_var = jaxpr.invars[0]
    iter_dtype: np.dtype[Any] = np.dtype(iter_var.aval.dtype)
    iter_enum = numpy_dtype_to_ir(iter_dtype)
    iter_value = iter_input
    if lower != 0:
        lower_const = _scalar_i64(body_ctx, int(lower), "fori_lower")
        iter_value = body_ctx.builder.Add(
            iter_input,
            lower_const,
            _outputs=[body_ctx.fresh_name("fori_iter_offset")],
        )
        iter_value.type = ir.TensorType(ir.DataType.INT64)
        _stamp_type_and_shape(iter_value, ())
        _ensure_value_metadata(body_ctx, iter_value)
    if iter_enum != ir.DataType.INT64:
        cast_iter = builder_cast(
            body_ctx,
            iter_value,
            iter_enum,
            name_hint="loop_iter_cast",
        )
        _stamp_type_and_shape(cast_iter, ())
        _ensure_value_metadata(body_ctx, cast_iter)
        iter_value = cast_iter
    body_ctx.bind_value_for_var(iter_var, iter_value)

    # Bind loop-carried state inputs (skip the iteration index).
    state_inputs: list[ir.Value] = []
    for inner_var, prototype in zip(jaxpr.invars[1:], state_prototypes):
        aval = inner_var.aval
        dtype_enum = numpy_dtype_to_ir(aval.dtype)
        shape_tuple = tuple(getattr(aval, "shape", ()))
        state_input = clone_value_for_subgraph(
            body_ctx,
            prototype,
            name_hint="carry",
        )
        if len(state_inputs) < num_consts:
            body_ctx.name_capture(state_input, prototype, parent_ctx)
        body_ctx.builder.inputs.append(state_input)
        state_inputs.append(state_input)
        body_ctx.bind_value_for_var(inner_var, state_input)
        for axis, dim in enumerate(shape_tuple):
            if isinstance(dim, (int, np.integer)):
                continue
            body_ctx.record_symbolic_dim_origin(dim, state_input, axis)
        state_input.type = ir.TensorType(dtype_enum)
        _stamp_type_and_shape(state_input, shape_tuple)
        _ensure_value_metadata(body_ctx, state_input)
        relax_value_to_rank_only(state_input)

    # Lower body equations inside the nested context.
    lower_jaxpr_eqns(body_ctx, jaxpr, source="fori_loop")

    # Collect loop-carried outputs from the body jaxpr.
    # Captured values are explicit, unchanged Loop state. Only the original
    # user state is returned by the JAX primitive.
    loop_outputs: list[ir.Value] = [
        builder_identity(body_ctx, value, name_hint="loop_const_out")
        for value in state_inputs[:num_consts]
    ]
    for out_var in jaxpr.outvars:
        out_val = body_ctx.get_value_for_var(
            out_var, name_hint=body_ctx.fresh_name("loop_state_out")
        )
        aval = getattr(out_var, "aval", None)
        if aval is not None:
            out_shape = tuple(getattr(aval, "shape", ()))
            out_dtype = numpy_dtype_to_ir(aval.dtype)
            out_val.type = ir.TensorType(out_dtype)
            _stamp_type_and_shape(out_val, out_shape)
        _ensure_value_metadata(body_ctx, out_val)
        relax_value_to_rank_only(out_val)
        loop_outputs.append(out_val)

    # Propagate the loop condition unchanged (fixed-trip Loop).
    cond_out = builder_identity(
        body_ctx,
        cond_input,
        name_hint="loop_cond_out",
    )
    cond_out.type = ir.TensorType(ir.DataType.BOOL)
    _stamp_type_and_shape(cond_out, ())
    _ensure_value_metadata(body_ctx, cond_out)

    body_ctx.builder.outputs = call_params.body_outputs([cond_out, *loop_outputs])

    body_graph = body_ctx.builder.graph.clone(allow_outer_scope_values=True)
    body_graph.name = parent_ctx.fresh_name("fori_body")
    opset_version = getattr(parent_ctx.builder, "opset", 21)
    opset_imports = dict(body_graph.opset_imports)
    opset_imports.setdefault("", opset_version)
    body_graph.opset_imports.clear()
    body_graph.opset_imports.update(opset_imports)
    typed_graph: ir.Graph = body_graph
    return typed_graph, call_params


@register_native_primitive(
    jaxpr_primitive="lax.fori_loop",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.fori_loop.html",
    onnx=[
        {
            "component": "Loop",
            "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html",
        }
    ],
    since="0.5.1",
    context="primitives.lax",
    component="fori_loop",
    testcases=[
        {
            "testcase": "fori_loop_counter",
            "callable": lambda: jax.lax.fori_loop(0, 5, lambda i, v: v + 1, 0),
            "input_shapes": [],
            "expected_output_shapes": [()],
            "post_check_onnx_graph": EG(["Loop"], no_unused_inputs=True),
        },
        {
            "testcase": "fori_loop_zero",
            "callable": lambda: jax.lax.fori_loop(0, 0, lambda i, v: v + 1, 42),
            "input_shapes": [],
            "expected_output_shapes": [()],
            "post_check_onnx_graph": EG(["Loop"], no_unused_inputs=True),
        },
        {
            "testcase": "fori_loop_vector",
            "callable": lambda: jax.lax.fori_loop(
                0,
                3,
                lambda i, v: v.at[i].set(i),
                jnp.zeros((3,), dtype=jnp.int32),
            ),
            "input_shapes": [],
            "expected_output_shapes": [(3,)],
            "post_check_onnx_graph": EG(["Loop"], no_unused_inputs=True),
        },
        {
            "testcase": "fori_loop_example",
            "callable": construct_and_call(
                _fori_loop_example, dtype=with_requested_dtype()
            ),
            "input_shapes": [],
            "expected_output_shapes": [(1,)],
            "expected_output_dtypes": [with_requested_dtype()],
            "post_check_onnx_graph": EG(["Loop"], no_unused_inputs=True),
        },
        {
            "testcase": "fori_loop_test",
            "callable": lambda x: model_fn(x),
            "input_shapes": [(2,)],
            "input_dtypes": [jnp.float32],
            "expected_output_shapes": [(2,), ()],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(["Loop"], no_unused_inputs=True),
        },
        {
            "testcase": "fori_loop_test_f64",
            "callable": lambda x: model_fn(x),
            "input_shapes": [(2,)],
            "input_dtypes": [jnp.float64],
            "expected_output_shapes": [(2,), ()],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(["Loop"], no_unused_inputs=True),
        },
        {
            "testcase": "fori_loop_grad",
            "callable": _fori_loop_grad,
            "input_shapes": [(3,), (3,), (3,)],
            "expected_output_shapes": [(3,), (3,), (3,)],
            # Forward Loop stacks the carries; the reverse Loop back-propagates.
            "post_check_onnx_graph": EG(
                [("Loop", {"counts": {"Loop": 2}})], search_functions=True
            ),
        },
        {
            "testcase": "fori_loop_jvp",
            "callable": _fori_loop_jvp,
            "input_shapes": [(3,), (3,), (3,)],
            "expected_output_shapes": [(), ()],
            "post_check_onnx_graph": EG(
                [("Loop", {"counts": {"Loop": 1}})], search_functions=True
            ),
        },
        {
            "testcase": "fori_loop_nested_grad",
            "callable": _fori_loop_nested_grad,
            "input_shapes": [(3,), (3,)],
            "expected_output_shapes": [(3,), (3,)],
            "post_check_onnx_graph": EG(
                [("Loop", {"counts": {"Loop": 2}})], search_functions=True
            ),
        },
        {
            "testcase": "fori_loop_grad_int_operands",
            "callable": _fori_loop_grad_int_operands,
            "input_shapes": [(3,), (3,)],
            "expected_output_shapes": [(3,), (3,)],
            "post_check_onnx_graph": EG(
                [("Loop", {"counts": {"Loop": 2}})], search_functions=True
            ),
        },
        {
            "testcase": "fori_loop_jvp_int_operands",
            "callable": _fori_loop_jvp_int_operands,
            "input_shapes": [(3,), (3,)],
            "expected_output_shapes": [(), ()],
            "post_check_onnx_graph": EG(
                [("Loop", {"counts": {"Loop": 1}})], search_functions=True
            ),
        },
        {
            "testcase": "fori_loop_zero_trip_grad",
            "callable": lambda w, x: jax.grad(
                lambda w_in, x_in: jnp.sum(
                    jax.lax.fori_loop(0, 0, lambda i, c: c * w_in, x_in)
                ),
                argnums=(0, 1),
            )(w, x),
            "input_shapes": [(2,), (2,)],
            "expected_output_shapes": [(2,), (2,)],
        },
    ],
)
class ForiLoopPlugin(PrimitiveLeafPlugin):
    _PRIM: ClassVar[Primitive] = Primitive("lax.fori_loop")
    _PRIM.multiple_results = True
    _ORIG_FORI_LOOP: ClassVar[Any] = None

    @classmethod
    def binding_specs(cls) -> list[Any]:
        def _patch(orig: Any) -> Any:
            cls._ORIG_FORI_LOOP = orig

            def _wrapped(lower: Any, upper: Any, body_fun: Any, init_val: Any) -> Any:
                return cls._fori_loop_binding(lower, upper, body_fun, init_val)

            return _wrapped

        return [
            AssignSpec("jax.lax", "fori_loop_p", cls._PRIM, delete_if_missing=True),
            MonkeyPatchSpec("jax.lax", "fori_loop", _patch, delete_if_missing=False),
        ]

    @staticmethod
    def abstract_eval(
        *in_avals: Any, num_consts: int = 0, **__: Any
    ) -> tuple[Any, ...]:
        return tuple(in_avals[num_consts:])

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        params = getattr(eqn, "params", {})
        body_jaxpr = params.get("body_jaxpr")
        num_consts = int(params.get("num_consts", 0))
        trip_count = int(params.get("trip_count", 0))
        lower = int(params.get("lower", 0) or 0)
        if body_jaxpr is None:
            raise ValueError("fori_loop lowering requires 'body_jaxpr' parameter")
        if lower != 0 and trip_count < 0:
            raise ValueError("fori_loop trip_count must be non-negative")

        state_vals = [
            ctx.get_value_for_var(var, name_hint=ctx.fresh_name("fori_state"))
            for var in eqn.invars
        ]

        body_graph, call_params = _build_body_graph(
            ctx, body_jaxpr, state_vals, lower=lower, num_consts=num_consts
        )

        trip_val = ctx.builder.add_initializer_from_scalar(
            name=ctx.fresh_name("fori_trip_count"),
            value=np.asarray(trip_count, dtype=np.int64),
        )
        cond_val = ctx.builder.add_initializer_from_scalar(
            name=ctx.fresh_name("fori_cond_init"),
            value=np.asarray(True, dtype=np.bool_),
        )

        loop_inputs = call_params.loop_inputs([trip_val, cond_val, *state_vals])

        output_names = [ctx.fresh_name("fori_const_out") for _ in range(num_consts)]
        output_names.extend(ctx.fresh_name("fori_out") for _ in eqn.outvars)
        loop_outputs = builder_loop(
            ctx,
            *loop_inputs,
            body=body_graph,
            output_names=call_params.output_names(output_names),
        )

        if not isinstance(loop_outputs, tuple):
            loop_outputs = (loop_outputs,)
        loop_outputs = call_params.original_results(loop_outputs)

        for var, val in zip(eqn.outvars, loop_outputs[num_consts:]):
            aval = getattr(var, "aval", None)
            if aval is None:
                continue
            out_shape = tuple(getattr(aval, "shape", ()))
            out_dtype = numpy_dtype_to_ir(aval.dtype)
            val.type = ir.TensorType(out_dtype)
            _stamp_type_and_shape(val, out_shape)
            _ensure_value_metadata(ctx, val)
            ctx.bind_value_for_var(var, val)

    @classmethod
    def _fori_loop_binding(
        cls, lower: Any, upper: Any, body_fun: Any, init_val: Any
    ) -> Any:
        leaves, treedef = tree_util.tree_flatten(init_val)
        leaves = [
            _canon_int(leaf) if isinstance(leaf, (int, np.integer)) else leaf
            for leaf in leaves
        ]

        def body_flat(i: Any, *state_leaves: Any) -> list[Any]:
            state = tree_util.tree_unflatten(treedef, state_leaves)
            new_state = body_fun(i, state)
            new_leaves, new_def = tree_util.tree_flatten(new_state)
            if new_def != treedef:
                raise TypeError("fori_loop body must preserve state structure")
            return cast(list[Any], new_leaves)

        body_closed = jax.make_jaxpr(body_flat)(0, *leaves)
        body_jaxpr = body_closed.jaxpr
        body_consts = body_closed.consts
        # Closure values can be tracers. Make them primitive operands so JAX
        # tracks their producers and transforms them alongside normal inputs.
        body_jaxpr = body_jaxpr.replace(
            constvars=(),
            invars=[
                body_jaxpr.invars[0],
                *body_jaxpr.constvars,
                *body_jaxpr.invars[1:],
            ],
        )
        trip_count = int(np.asarray(upper).item()) - int(np.asarray(lower).item())
        if trip_count < 0:
            trip_count = 0

        flat_result = cls._PRIM.bind(
            *body_consts,
            *leaves,
            body_jaxpr=body_jaxpr,
            num_consts=len(body_consts),
            trip_count=trip_count,
            lower=int(lower),
        )
        return tree_util.tree_unflatten(treedef, flat_result)


def _fori_loop_as_scan(
    *args: Any, body_jaxpr: Jaxpr, num_consts: int, trip_count: int, lower: int
) -> list[Any]:
    """Run a ``lax.fori_loop`` primitive as a scan that carries the index.

    Used only for differentiation. JAX linearizes this scan (stacking each
    step's residuals) and transposes it into a reverse scan that applies the
    body's VJP one step at a time and accumulates closure cotangents in its
    carry. Both scans lower to ONNX Loop.
    """

    consts = tuple(args[:num_consts])
    body = jaxpr_as_fun(ClosedJaxpr(body_jaxpr, ()))
    index_dtype = np.dtype(body_jaxpr.invars[0].aval.dtype)

    def step(carry: tuple[Any, tuple[Any, ...]], _: Any) -> tuple[Any, None]:
        index, state = carry
        new_state = tuple(body(index, *consts, *state))
        return (index + np.asarray(1, dtype=index_dtype), new_state), None

    init = (np.asarray(lower, dtype=index_dtype), tuple(args[num_consts:]))
    (_, final_state), _ = jax.lax.scan(step, init, None, length=trip_count)
    return list(final_state)


def _is_inexact(value: Any) -> bool:
    return bool(jax.dtypes.issubdtype(jax.typeof(value).dtype, np.inexact))


def _fori_loop_jvp_rule(
    primals: Sequence[Any], tangents: Sequence[Any], **params: Any
) -> tuple[list[Any], list[Any]]:
    """Differentiate a ``lax.fori_loop`` primitive through its scan form.

    Only floating operands with a nonzero tangent are differentiated. Integer
    and boolean operands, such as masks, index arrays and counters, stay
    primal, and integer or boolean results get symbolic zero tangents. A
    materialized ``float0`` tangent would stage an equation that has no ONNX
    type.
    """

    active = [
        _is_inexact(primal) and not isinstance(tangent, ad.Zero)
        for primal, tangent in zip(primals, tangents)
    ]
    # The results are the loop state, so they share the state operands' dtypes.
    inexact_results = [
        _is_inexact(primal) for primal in primals[params["num_consts"] :]
    ]

    def run(*active_args: Any) -> tuple[list[Any], list[Any]]:
        active_iter = iter(active_args)
        args = [next(active_iter) if a else p for p, a in zip(primals, active)]
        results = _fori_loop_as_scan(*args, **params)
        differentiable = [r for r, f in zip(results, inexact_results) if f]
        others = [r for r, f in zip(results, inexact_results) if not f]
        return differentiable, others

    differentiable, result_tangents, others = jax.jvp(
        run,
        [p for p, a in zip(primals, active) if a],
        [t for t, a in zip(tangents, active) if a],
        has_aux=True,
    )
    differentiable_iter = iter(zip(differentiable, result_tangents))
    others_iter = iter(others)
    results: list[Any] = []
    out_tangents: list[Any] = []
    for is_inexact in inexact_results:
        if is_inexact:
            result, tangent = next(differentiable_iter)
        else:
            result = next(others_iter)
            tangent = ad.Zero(jax.typeof(result).to_tangent_aval())
        results.append(result)
        out_tangents.append(tangent)
    return results, out_tangents


# Forward and reverse mode both go through the scan form above, so no
# transpose rule is needed; a fori_loop that is not differentiated still
# lowers to its own fixed-trip Loop.
register_jvp_rule(ForiLoopPlugin._PRIM, _fori_loop_jvp_rule, register_transpose=False)
