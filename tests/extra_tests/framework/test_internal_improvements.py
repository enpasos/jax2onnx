# tests/extra_tests/framework/test_internal_improvements.py

from __future__ import annotations

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
from collections.abc import Callable
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir
import pytest

import jax2onnx
from jax2onnx.converter.conversion_api import to_onnx
from jax2onnx.converter.ir_context import IRContext
from jax2onnx.converter.optimizer_graph_utils import (
    _consumer_nodes,
    _node_in_sequence,
    _producer_node,
)
from jax2onnx.converter.output_binding import _value_is_graph_connected
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins.plugin_system import (
    _import_tree,
    apply_monkey_patches,
    import_all_plugins,
    onnx_function,
)
from jax2onnx._comparison import compare_outputs, model_inputs, session_inputs


class _DummyVar:
    def __init__(self, shape: tuple[int, ...], dtype: np.dtype) -> None:
        self.aval = SimpleNamespace(shape=shape, dtype=dtype)


def test_bfloat16_and_float16_ir_dtype_helpers() -> None:
    bf16_dtype = jnp.dtype("bfloat16")
    f16_dtype = np.dtype(np.float16)

    assert numpy_dtype_to_ir(bf16_dtype) == ir.DataType.BFLOAT16
    assert numpy_dtype_to_ir(f16_dtype) == ir.DataType.FLOAT16


def test_inputs_as_nchw_preserves_low_precision_dtypes() -> None:
    for dtype, expected_ir_dtype in (
        (np.float16, ir.DataType.FLOAT16),
        (jnp.bfloat16, ir.DataType.BFLOAT16),
    ):
        ir_model = to_onnx(
            fn=lambda x, _dtype=dtype: x + jnp.asarray(1, dtype=_dtype),
            inputs=[jax.ShapeDtypeStruct((1, 4, 4, 3), dtype)],
            input_params={},
            model_name="nchw_low_precision",
            opset=21,
            record_primitive_calls_file=None,
            inputs_as_nchw=[0],
            outputs_as_nchw=[0],
        )
        assert ir_model.graph.inputs[0].type is not None
        assert ir_model.graph.inputs[0].type.dtype == expected_ir_dtype
        assert ir_model.graph.outputs[0].type is not None
        assert ir_model.graph.outputs[0].type.dtype == expected_ir_dtype


@pytest.mark.parametrize(
    ("element_type", "expected"),
    [
        ("float", "float32"),
        ("double", "float64"),
        ("bfloat16", "bfloat16"),
        ("bf16", "bfloat16"),
        ("uint16", "uint16"),
        ("bool", "bool"),
    ],
)
def test_arguments_take_the_element_type_of_the_model_input(
    element_type: str, expected: str
) -> None:
    entry = SimpleNamespace(name="x", type=f"tensor({element_type})")
    inputs = session_inputs(SimpleNamespace(get_inputs=lambda: [entry]))
    converted = model_inputs(inputs, [np.asarray([0, 1])], {})["x"]
    assert converted.dtype.name == expected
    np.testing.assert_array_equal(converted, [0, 1])


def test_complex_arguments_become_pairs_of_real_numbers() -> None:
    values = np.asarray([1.0 + 2.0j, 3.0 - 4.0j], dtype=np.complex64)
    pairs = model_inputs({"x": jnp.dtype("bfloat16")}, [values], {})["x"]
    assert pairs.dtype.name == "bfloat16"
    np.testing.assert_array_equal(pairs, [[1, 2], [3, -4]])


def test_comparison_keeps_the_imaginary_part_of_complex_outputs() -> None:
    bfloat16 = jnp.dtype("bfloat16")
    expected = [np.asarray([1.0 + 2.0j], dtype=np.complex64)]
    pairs = {"y": np.asarray([[1.0, 2.0]], dtype=bfloat16)}
    assert compare_outputs(expected, pairs, rtol=1e-2, atol=1e-2).problem is None

    real = compare_outputs(
        expected, {"y": np.asarray([1.0], dtype=bfloat16)}, rtol=1e-2, atol=1e-2
    )
    assert real.problem is not None and "Output 0 (y) mismatch" in real.problem
    assert real.largest_error == 2.0


def test_graph_connectivity_and_optimizer_fast_paths() -> None:
    ctx = IRContext(opset=21)
    x = ctx.add_input_for_invar(_DummyVar((2,), np.dtype(np.float32)), 0)
    const_val = ctx.bind_const_for_var(
        object(), np.asarray([1.0, 2.0], dtype=np.float32)
    )
    out_val = ctx.builder.Add(x, const_val, _outputs=["add_out"])
    orphan = ir.Value(
        name="orphan",
        type=ir.TensorType(ir.DataType.FLOAT),
        shape=ir.Shape((2,)),
    )

    assert _value_is_graph_connected(ctx, x)
    assert _value_is_graph_connected(ctx, const_val)
    assert _value_is_graph_connected(ctx, out_val)
    assert not _value_is_graph_connected(ctx, orphan)

    # Review edge case #2: a graph output whose producer node was removed from the
    # graph must NOT be treated as connected even if value.graph is still set.
    ctx.builder.add_graph_output_value(out_val)
    add_node = out_val.producer()
    assert add_node is not None
    ctx.builder.graph.remove(add_node)
    assert not _value_is_graph_connected(ctx, out_val)

    # Re-add node for subsequent checks
    out_val2 = ctx.builder.Add(x, const_val, _outputs=["add_out2"])
    mid_val = ctx.builder.Neg(out_val2, _outputs=["neg_out"])
    end_val = ctx.builder.Relu(mid_val, _outputs=["relu_out"])

    # Review edge case #1: stale list snapshot after removing and inserting a middle
    # node at equal graph size must NOT falsely match the newly inserted node.
    stale_nodes = list(ctx.builder.nodes)
    neg_node = mid_val.producer()
    relu_node = end_val.producer()
    assert neg_node is not None and relu_node is not None
    ctx.builder.graph.remove(neg_node)
    replacement_node = ir.Node("", "Abs", inputs=[out_val2], num_outputs=1)
    ctx.builder.graph.insert_before(relu_node, replacement_node)
    assert len(stale_nodes) == len(ctx.builder.graph)
    assert stale_nodes[0] is ctx.builder.graph[0]
    assert stale_nodes[-1] is ctx.builder.graph[-1]
    assert _node_in_sequence(replacement_node, ctx.builder.graph)
    assert not _node_in_sequence(replacement_node, stale_nodes)
    assert _producer_node(stale_nodes, replacement_node.outputs[0]) is None
    assert (
        _producer_node(ctx.builder.graph, replacement_node.outputs[0])
        is replacement_node
    )

    consumers = _consumer_nodes(ctx.builder.graph, x)
    assert len(consumers) == 1 and consumers[0].op_type == "Add"


def test_to_onnx_restores_x64_when_user_fn_mutates_config() -> None:
    original_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", False)

        def mutating_fn(x: jax.Array) -> jax.Array:
            jax.config.update("jax_enable_x64", True)
            return x + 1.0

        jax2onnx.to_onnx(
            mutating_fn,
            [(2,)],
            return_mode="ir",
        )
        assert bool(jax.config.read("jax_enable_x64")) is False
    finally:
        jax.config.update("jax_enable_x64", original_x64)


def test_import_tree_retries_failed_module_in_second_pass(
    tmp_path: Path, monkeypatch: Any
) -> None:
    pkg_dir = tmp_path / "retry_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text(
        "READY = False\nATTEMPTS = 0\n", encoding="utf-8"
    )
    (pkg_dir / "a_consumer.py").write_text(
        "import retry_pkg\n"
        "retry_pkg.ATTEMPTS += 1\n"
        "if not retry_pkg.READY:\n"
        "    raise RuntimeError('z_provider not ready yet')\n"
        "LOADED = True\n",
        encoding="utf-8",
    )
    (pkg_dir / "z_provider.py").write_text(
        "import retry_pkg\nretry_pkg.READY = True\n", encoding="utf-8"
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        _import_tree(pkg_dir, "retry_pkg")
        assert sys.modules["retry_pkg"].ATTEMPTS == 2
        assert "retry_pkg.a_consumer" in sys.modules
        assert getattr(sys.modules["retry_pkg.a_consumer"], "LOADED", False) is True
    finally:
        for mod in list(sys.modules):
            if mod == "retry_pkg" or mod.startswith("retry_pkg."):
                sys.modules.pop(mod, None)


def test_plugin_discovery_imports_every_plugin_module() -> None:
    # Discovery only logs modules that fail to import, so a broken plugin would
    # otherwise drop its lowering and its generated tests without any failure.
    import_all_plugins()
    plugins_dir = Path(jax2onnx.plugins.__file__).parent
    missing: dict[str, str] = {}
    for path in sorted(plugins_dir.rglob("*.py")):
        if path.name in {"__init__.py", "plugin_system.py"}:
            continue
        rel = path.relative_to(plugins_dir).with_suffix("")
        modname = ".".join(("jax2onnx.plugins", *rel.parts))
        if modname in sys.modules:
            continue
        try:
            importlib.import_module(modname)
        except Exception as exc:
            missing[modname] = repr(exc)
        else:
            missing[modname] = "imported only when retried after discovery"
    assert not missing, missing


@pytest.mark.parametrize("transform", [lambda f: f, jax.vmap])
def test_calls_of_two_instances_stay_apart(transform: Callable[..., Any]) -> None:
    @onnx_function
    class TinyScaleBlock(nnx.Module):
        def __init__(self, factor: float, width: int):
            self.factor, self.width = factor, width

        def __call__(self, x):
            return x[: self.width] * self.factor

    block_a, block_b = TinyScaleBlock(2.0, 1), TinyScaleBlock(5.0, 3)
    sample = np.arange(12, dtype=np.float32).reshape(3, 4)
    expected_a, expected_b = block_a(sample), block_b(sample)
    if transform is jax.vmap:
        expected_a, expected_b = sample[:, :1] * 2.0, sample[:, :3] * 5.0

    with apply_monkey_patches():
        computed = transform(block_a)(sample), transform(block_b)(sample)
        shapes = jax.eval_shape(
            lambda x: (transform(block_a)(x), transform(block_b)(x)), sample
        )

    np.testing.assert_array_equal(computed[0], expected_a)
    np.testing.assert_array_equal(computed[1], expected_b)
    assert [value.shape for value in shapes] == [expected_a.shape, expected_b.shape]
