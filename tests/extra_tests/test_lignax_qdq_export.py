# tests/extra_tests/test_lignax_qdq_export.py

"""Export models quantized with lignax and compare ONNX Runtime with JAX."""

from __future__ import annotations

from collections import Counter
import dataclasses
from pathlib import Path
import subprocess
import sys
from typing import Any, Final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from jax2onnx import StateInput, onnx_function, to_onnx

ort: Any = pytest.importorskip("onnxruntime")
lignax: Any = pytest.importorskip("lignax")

from lignax import export_ops, formats, presets  # noqa: E402

_ORT_LEVEL: Final[Any] = ort.GraphOptimizationLevel
_W4_PER_CHANNEL: Final[Any] = lignax.QSpec(
    encoding=lignax.Encoding(
        format=formats.get("int4"),
        scales=(lignax.ScaleLevel(lignax.per_channel_linear()),),
    ),
    range=lignax.absmax,
)
# ONNX Runtime's UINT8 x INT8 kernels overflow on x86 CPUs without VNNI. This
# entry converts the INT8 kernels that are fixed in the file; it does nothing
# on other CPUs.
_EXACT_FIXED_KERNELS: Final[dict[str, str]] = {"session.x64quantprecision": "1"}


def _random(shape: tuple[int, ...], seed: int = 0) -> jax.Array:
    values = np.random.default_rng(seed).normal(size=shape)
    return jnp.asarray(values, jnp.float32)


def _activation(low: float, high: float) -> Any:
    return lignax.StaticQuantizer.from_range(
        jnp.float32(low), jnp.float32(high), presets.a8_static_per_tensor
    )


def _apply(params: dict[str, Any], x: jax.Array) -> jax.Array:
    """One dense layer; the kernel is stored as ``(out, in)``."""
    if "activation" in params:
        x = params["activation"](x)
    return x @ params["kernel"].dequantize().T


def _export(
    params: dict[str, Any],
    *,
    batch: tuple[str, ...] = ("B",),
    overridable: bool = False,
    **options: Any,
) -> onnx.ModelProto:
    codes = params["kernel"].values
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(
            jax.tree_util.Partial(_apply, params),
            inputs=[(*batch, codes.shape[1])],
            state=[StateInput(codes, name="kernel", overridable=overridable)],
            input_names=["x"],
            **options,
        )
    onnx.checker.check_model(model, full_check=True)
    return model


def _run(
    model: onnx.ModelProto,
    x: Any,
    level: Any = _ORT_LEVEL.ORT_DISABLE_ALL,
    optimized_path: Path | None = None,
    session_config: dict[str, str] = _EXACT_FIXED_KERNELS,
    **feeds: Any,
) -> np.ndarray:
    options = ort.SessionOptions()
    options.graph_optimization_level = level
    for key, value in session_config.items():
        options.add_session_config_entry(key, value)
    if optimized_path is not None:
        options.optimized_model_filepath = str(optimized_path)
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    result: np.ndarray = session.run(None, {"x": np.asarray(x), **feeds})[0]
    return result


def _halved(kernel: Any) -> Any:
    """Halve the INT8 codes of ``kernel``, which keeps them within 64.

    ONNX Runtime cannot convert a kernel that reaches its product as an input.
    Its kernels for x86 CPUs without VNNI overflow on larger codes only.
    """
    return dataclasses.replace(kernel, values=kernel.values // 2)


def _unsigned(kernel: Any) -> Any:
    """Store the INT8 codes of ``kernel`` as UINT8 with a zero point of 128."""
    encoding = dataclasses.replace(
        kernel.encoding,
        format=lignax.IntFormat(bits=8, signed=False, narrow=False),
        scales=(dataclasses.replace(kernel.encoding.scales[0], symmetric=False),),
    )
    return dataclasses.replace(
        kernel,
        values=(kernel.values.astype(jnp.int16) + 128).astype(jnp.uint8),
        zero_point=jnp.full(kernel.scale.shape, 128, jnp.uint8),
        encoding=encoding,
    )


def _op_counts(model: onnx.ModelProto) -> Counter[str]:
    return Counter(node.op_type for node in model.graph.node)


@pytest.mark.parametrize("opset", [13, 21, 23])
@pytest.mark.parametrize(
    ("batch", "kernel_op"),
    [(("B",), "QGemm"), (("B", "T"), "MatMulIntegerToFloat")],
    ids=["matrix", "sequence"],
)
def test_w8a8_matches_jax_and_fuses_into_an_integer_kernel(
    batch: tuple[str, ...], kernel_op: str, opset: int, tmp_path: Path
) -> None:
    params = {
        "kernel": lignax.quantize(_random((8, 16)), presets.w8_per_channel),
        "activation": _activation(-3.0, 3.0),
    }
    x = _random((*range(5, 5 + len(batch)), 16), seed=1)
    expected = _apply(params, x)

    model = _export(params, batch=batch, opset=opset)

    counts = _op_counts(model)
    assert (counts["QuantizeLinear"], counts["DequantizeLinear"]) == (1, 2)
    assert not counts.keys() & {"Div", "Round", "Clip", "Cast", "Mul"}
    np.testing.assert_allclose(_run(model, x), expected, rtol=1e-5, atol=1e-5)
    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, x, _ORT_LEVEL.ORT_ENABLE_ALL, optimized),
        expected,
        rtol=1e-5,
        atol=1e-5,
    )
    assert kernel_op in _op_counts(onnx.load(optimized))


@pytest.mark.parametrize("overridable", [False, True], ids=["fixed", "overridable"])
@pytest.mark.parametrize("opset", [20, 23])
@pytest.mark.parametrize("use_bias", [True, False])
@pytest.mark.parametrize(
    ("batch", "kernel_op"),
    [((), "QGemm"), ((5,), "QGemm"), ((2, 5), "MatMulIntegerToFloat")],
    ids=["vector", "matrix", "sequence"],
)
def test_equinox_linear_fuses_into_an_integer_kernel(
    batch: tuple[int, ...],
    kernel_op: str,
    use_bias: bool,
    opset: int,
    overridable: bool,
    tmp_path: Path,
) -> None:
    linear = eqx.nn.Linear(
        16, 8, use_bias=use_bias, dtype=jnp.float32, key=jax.random.key(0)
    )
    kernel = lignax.quantize(linear.weight, presets.w8_per_channel)
    if overridable:
        kernel = _halved(kernel)
    quantizer = _activation(-3.0, 3.0)

    def apply(kernel: Any, x: jax.Array) -> jax.Array:
        layer = eqx.tree_at(lambda m: m.weight, linear, kernel.dequantize())
        fn = lambda row: layer(quantizer(row))  # noqa: E731
        for _ in batch:
            fn = jax.vmap(fn)
        return fn(x)

    x = _random((*batch, 16), seed=1)
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(
            jax.tree_util.Partial(apply, kernel),
            [x],
            state=[StateInput(kernel.values, name="kernel", overridable=overridable)],
            input_names=["x"],
            opset=opset,
        )

    optimized = tmp_path / "optimized.onnx"
    feeds = {"kernel": np.asarray(kernel.values)} if overridable else {}
    np.testing.assert_allclose(
        _run(model, x, _ORT_LEVEL.ORT_ENABLE_ALL, optimized, **feeds),
        apply(kernel, x),
        rtol=1e-5,
        atol=1e-5,
    )
    assert kernel_op in _op_counts(onnx.load(optimized))


@pytest.mark.parametrize("use_bias", [True, False])
@pytest.mark.parametrize(
    ("batch", "kernel_op"),
    [((), "QGemm"), ((5,), "QGemm"), ((2, 5), "MatMulIntegerToFloat")],
    ids=["vector", "matrix", "sequence"],
)
def test_flax_linear_fuses_into_an_integer_kernel(
    batch: tuple[int, ...], kernel_op: str, use_bias: bool, tmp_path: Path
) -> None:
    nnx: Any = pytest.importorskip("flax.nnx")
    graphdef, state = nnx.split(nnx.Linear(16, 8, use_bias=use_bias, rngs=nnx.Rngs(0)))
    # Flax stores (in, out); the preset scales each row of an (out, in) kernel.
    kernel = lignax.quantize(state["kernel"][...].T, presets.w8_per_channel)
    quantizer = _activation(-3.0, 3.0)

    def apply(kernel: Any, x: jax.Array) -> jax.Array:
        layer = nnx.merge(graphdef, state)
        layer.kernel = nnx.Param(kernel.dequantize().T)
        return layer(quantizer(x))

    x = _random((*batch, 16), seed=1)
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(
            jax.tree_util.Partial(apply, kernel),
            [x],
            state=[StateInput(kernel.values, name="kernel", overridable=False)],
            input_names=["x"],
        )

    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, x, _ORT_LEVEL.ORT_ENABLE_ALL, optimized),
        apply(kernel, x),
        rtol=1e-5,
        atol=1e-5,
    )
    assert kernel_op in _op_counts(onnx.load(optimized))


def test_w4_kernel_is_stored_as_int4_and_matches_jax() -> None:
    params = {"kernel": lignax.quantize(_random((8, 16)), _W4_PER_CHANNEL)}
    x = _random((5, 16), seed=1)

    model = _export(params)

    (kernel,) = [item for item in model.graph.initializer if item.name == "kernel"]
    assert kernel.data_type == onnx.TensorProto.INT4
    assert tuple(kernel.dims) == (8, 16)
    assert [value.name for value in model.graph.input] == ["x"]
    # By default, ONNX Runtime also quantizes the activations of a 4-bit product.
    config = {"session.qdq_matmulnbits_accuracy_level": "0"}
    for level in (_ORT_LEVEL.ORT_DISABLE_ALL, _ORT_LEVEL.ORT_ENABLE_ALL):
        np.testing.assert_allclose(
            _run(model, x, level, session_config=config),
            _apply(params, x),
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.parametrize(
    ("frontend", "batch", "group"),
    [
        ("equinox", (5,), 128),
        ("equinox", (2, 5), 64),
        ("flax", (5,), None),
        ("dot", (5,), None),
    ],
)
@pytest.mark.parametrize("x64", [False, True])
def test_fixed_four_bit_kernel_reaches_the_product_in_input_output_order(
    frontend: str, batch: tuple[int, ...], group: int | None, x64: bool, tmp_path: Path
) -> None:
    config = {"session.qdq_matmulnbits_accuracy_level": "1"}
    with jax.enable_x64(x64):
        linear = eqx.nn.Linear(256, 32, dtype=jnp.float32, key=jax.random.key(42))
        spec = _W4_PER_CHANNEL
        if group is not None:
            level = lignax.ScaleLevel(lignax.Block(-1, group))
            spec = dataclasses.replace(
                spec, encoding=dataclasses.replace(spec.encoding, scales=(level,))
            )
        kernel = lignax.quantize(linear.weight, spec)
        if frontend == "flax":
            nnx: Any = pytest.importorskip("flax.nnx")
            graphdef, state = nnx.split(nnx.Linear(256, 32, rngs=nnx.Rngs(0)))

        def apply(kernel: Any, x: jax.Array) -> jax.Array:
            weight = kernel.dequantize()
            if frontend == "dot":
                return x @ weight.T
            if frontend == "flax":
                layer = nnx.merge(graphdef, state)
                layer.kernel = nnx.Param(weight.T)
                return layer(x)
            fn = eqx.tree_at(lambda m: m.weight, linear, weight)
            for _ in batch:
                fn = jax.vmap(fn)
            return fn(x)

        x = _random((*batch, 256), seed=1)
        expected = apply(kernel, x)
        with export_ops.lowering_context(mode="qdq"):
            model = to_onnx(
                jax.tree_util.Partial(apply, kernel),
                [("B", *x.shape[1:])],
                state=[
                    StateInput(
                        kernel.values,
                        "kernel",
                        overridable=False,
                        allow_layout_change=True,
                    )
                ],
                input_names=["x"],
                opset=21,
            )
    onnx.checker.check_model(model, full_check=True)
    (stored,) = [t for t in model.graph.initializer if t.name == "kernel"]
    assert tuple(stored.dims) == (256, 32)
    np.testing.assert_array_equal(
        onnx.numpy_helper.to_array(stored), np.asarray(kernel.values).T
    )
    (dq,) = [n for n in model.graph.node if n.op_type == "DequantizeLinear"]
    (product,) = [n for n in model.graph.node if n.op_type in {"Gemm", "MatMul"}]
    assert product.input[1] == dq.output[0]
    assert not any(a.name == "transB" and a.i for a in product.attribute)
    np.testing.assert_allclose(_run(model, x), expected, atol=1e-5, rtol=1e-5)
    optimized = tmp_path / "optimized.onnx"
    actual = _run(model, x, _ORT_LEVEL.ORT_ENABLE_ALL, optimized, config)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
    if tuple(map(int, ort.__version__.split(".")[:2])) >= (1, 28):
        assert _op_counts(onnx.load(optimized))["MatMulNBits"] == 1


def test_overridable_kernel_accepts_new_codes() -> None:
    params = {"kernel": lignax.quantize(_random((8, 16)), presets.w8_per_channel)}
    x = _random((5, 16), seed=1)

    model = _export(params, overridable=True)

    codes = np.asarray(params["kernel"].values)
    np.testing.assert_allclose(
        _run(model, x, kernel=-codes), -_apply(params, x), rtol=1e-5, atol=1e-5
    )


def test_activation_behind_a_layout_change_loads_in_a_default_session() -> None:
    quantizer = _activation(-2.0, 2.0)

    def apply(x: jax.Array) -> jax.Array:
        return quantizer(x).reshape(2, 3, 4).transpose(1, 0, 2)

    x = _random((6, 4))
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(apply, [x], input_names=["x"])

    # ONNX Runtime 1.27 to 1.32 rejects INT8 codes dequantized before the layout change.
    assert [node.op_type for node in model.graph.node][-2:] == [
        "QuantizeLinear",
        "DequantizeLinear",
    ]
    for level in (_ORT_LEVEL.ORT_DISABLE_ALL, _ORT_LEVEL.ORT_ENABLE_ALL):
        np.testing.assert_allclose(_run(model, x, level), apply(x))


def test_mapped_transposed_convolution_loads_in_a_default_session() -> None:
    quantizer = _activation(-3.0, 3.0)
    kernel = _random((3, 4, 2, 2), seed=1)

    def upsample(image: jax.Array) -> jax.Array:
        # Under vmap, the added axis becomes a broadcast_in_dim below the pair.
        return jax.lax.conv_transpose(
            quantizer(image)[None],
            kernel,
            (2, 2),
            "VALID",
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
        )[0]

    x = _random((2, 4, 5, 5))
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(jax.vmap(upsample), [x], input_names=["x"], opset=21)

    for level in (_ORT_LEVEL.ORT_DISABLE_ALL, _ORT_LEVEL.ORT_ENABLE_ALL):
        np.testing.assert_allclose(
            _run(model, x, level), jax.vmap(upsample)(x), rtol=1e-5, atol=1e-5
        )


def _attend(
    quantizers: dict[str, Any], query: jax.Array, key: jax.Array, value: jax.Array
) -> jax.Array:
    """Grouped attention: ``query`` is (heads, groups, tokens, dim)."""
    logits = jnp.einsum(
        "hgqd,hkd->hgqk", quantizers["query"](query), quantizers["key"](key)
    )
    weights = quantizers["weights"](jax.nn.softmax(logits, axis=-1))
    return jnp.einsum("hgqk,hkd->hgqd", weights, quantizers["value"](value))


@pytest.mark.parametrize("opset", [20, 21])
@pytest.mark.parametrize("batched", [False, True], ids=["einsum", "vmap"])
def test_attention_products_run_on_integer_kernels_in_a_default_session(
    batched: bool, opset: int, tmp_path: Path
) -> None:
    quantizers = {name: _activation(-3.0, 3.0) for name in ("query", "key", "value")}
    quantizers["weights"] = _activation(0.0, 1.0)
    attend = jax.tree_util.Partial(_attend, quantizers)
    fn = jax.vmap(attend) if batched else attend
    lead = (3,) if batched else ()
    operands = [
        _random((*lead, *shape), seed)
        for seed, shape in enumerate([(2, 3, 5, 8), (2, 7, 8), (2, 7, 8)])
    ]

    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(fn, operands, input_names=["x", "key", "value"], opset=opset)

    feeds = {"key": np.asarray(operands[1]), "value": np.asarray(operands[2])}
    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, operands[0], _ORT_LEVEL.ORT_ENABLE_ALL, optimized, **feeds),
        fn(*operands),
        rtol=1e-5,
        atol=1e-5,
    )
    counts = _op_counts(onnx.load(optimized))
    assert counts["MatMulIntegerToFloat"] == 2
    assert not counts.keys() & {"MatMul", "FusedMatMul", "Einsum"}


def test_mapped_product_with_a_shared_table_runs_on_an_integer_kernel(
    tmp_path: Path,
) -> None:
    quantize_query, quantize_table = _activation(-3.0, 3.0), _activation(-2.0, 2.0)
    table = _random((5, 2, 8), seed=1)

    def logits(queries: jax.Array) -> jax.Array:
        # Only the queries carry the mapped axis.
        return jax.vmap(
            lambda blocks: jnp.einsum(
                "hncd,phd->hncp", quantize_query(blocks), quantize_table(table)
            )
        )(queries)

    queries = _random((3, 2, 4, 6, 8))
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(logits, [("B", 2, 4, 6, 8)], input_names=["x"])

    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, queries, _ORT_LEVEL.ORT_ENABLE_ALL, optimized),
        logits(queries),
        rtol=1e-5,
        atol=1e-5,
    )
    counts = _op_counts(onnx.load(optimized))
    assert counts["MatMulIntegerToFloat"] == 1
    assert not counts.keys() & {"MatMul", "FusedMatMul", "Einsum", "Expand"}


def test_mapped_product_with_shared_queries_runs_on_an_integer_kernel(
    tmp_path: Path,
) -> None:
    quantize_query, quantize_key = _activation(-3.0, 3.0), _activation(-2.0, 2.0)
    shared = _random((2, 3, 8), seed=1)

    def scores(keys: jax.Array) -> jax.Array:
        # Only the keys carry the two mapped axes, and they are the right operand.
        return jax.vmap(
            jax.vmap(
                lambda rows: jnp.einsum(
                    "hqd,hkd->hqk", quantize_query(shared), quantize_key(rows)
                )
            )
        )(keys)

    keys = _random((3, 4, 2, 5, 8))
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(scores, [("B", 4, 2, 5, 8)], input_names=["x"])

    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, keys, _ORT_LEVEL.ORT_ENABLE_ALL, optimized),
        scores(keys),
        rtol=1e-5,
        atol=1e-5,
    )
    counts = _op_counts(onnx.load(optimized))
    assert counts["MatMulIntegerToFloat"] == 1
    assert not counts.keys() & {"MatMul", "FusedMatMul", "Einsum", "Expand"}


@pytest.mark.parametrize("quantized", ["before the loop", "in the body"])
def test_products_in_a_mapped_body_run_on_integer_kernels(
    quantized: str, tmp_path: Path
) -> None:
    quantizer = _activation(-3.0, 3.0)

    def scores(blocks: jax.Array, keys: jax.Array) -> jax.Array:
        if quantized == "before the loop":
            blocks, keys = quantizer(blocks), quantizer(keys)
            return jax.lax.map(
                lambda block: jnp.einsum("qd,kd->qk", block, keys), blocks
            )
        return jax.lax.map(
            lambda block: jnp.einsum("qd,kd->qk", quantizer(block), quantizer(keys)),
            blocks,
        )

    blocks, keys = _random((3, 5, 8)), _random((7, 8), seed=1)
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(scores, [blocks, keys], input_names=["x", "keys"])

    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(
            model, blocks, _ORT_LEVEL.ORT_ENABLE_ALL, optimized, keys=np.asarray(keys)
        ),
        scores(blocks, keys),
        rtol=1e-5,
        atol=1e-5,
    )
    (loop,) = [n for n in onnx.load(optimized).graph.node if n.op_type == "Loop"]
    (body,) = [a.g for a in loop.attribute if a.name == "body"]
    assert "MatMulIntegerToFloat" in {node.op_type for node in body.node}


def _tensor_shapes(graph: onnx.GraphProto) -> list[tuple[int, ...]]:
    """Shapes of the tensors stored in ``graph`` and in the graphs it holds."""
    shapes = [tuple(tensor.dims) for tensor in graph.initializer]
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.TENSOR:
                shapes.append(tuple(attribute.t.dims))
            elif attribute.type == onnx.AttributeProto.GRAPH:
                shapes.extend(_tensor_shapes(attribute.g))
    return shapes


@pytest.mark.parametrize("quantized", ["before the inner loop", "in its body"])
def test_products_of_a_loop_inside_a_mapped_body_run_on_integer_kernels(
    quantized: str, tmp_path: Path
) -> None:
    quantizer = _activation(-3.0, 3.0)
    projection = _random((8, 6), seed=2)

    def scores(items: jax.Array, keys: jax.Array) -> jax.Array:
        def per_item(blocks: jax.Array) -> jax.Array:
            # Either way a quantizer runs inside the body of the outer loop,
            # which receives its scale as a loop input.
            if quantized == "before the inner loop":
                blocks, shared = quantizer(blocks), quantizer(keys)
                return jax.lax.map(
                    lambda block: jnp.einsum("qd,kd->qk", block, shared) @ projection,
                    blocks,
                )
            return jax.lax.map(
                lambda block: (
                    jnp.einsum("qd,kd->qk", quantizer(block), quantizer(keys))
                    @ projection
                ),
                blocks,
            )

        return jax.lax.map(per_item, items)

    items, keys = _random((2, 3, 5, 7)), _random((8, 7), seed=1)
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(scores, [items, keys], input_names=["x", "keys"])
    onnx.checker.check_model(model, full_check=True)
    # Only scales and zero points become constants of a body: the inner loop
    # closes over the projection too, and that one is stored once.
    assert _tensor_shapes(model.graph).count(projection.shape) == 1

    optimized = tmp_path / "optimized.onnx"
    for level, path in (
        (_ORT_LEVEL.ORT_DISABLE_ALL, None),
        (_ORT_LEVEL.ORT_ENABLE_ALL, optimized),
    ):
        np.testing.assert_allclose(
            _run(model, items, level, path, keys=np.asarray(keys)),
            scores(items, keys),
            rtol=1e-5,
            atol=1e-5,
        )
    (outer,) = [n for n in onnx.load(optimized).graph.node if n.op_type == "Loop"]
    (outer_body,) = [a.g for a in outer.attribute if a.name == "body"]
    (inner,) = [n for n in outer_body.node if n.op_type == "Loop"]
    (inner_body,) = [a.g for a in inner.attribute if a.name == "body"]
    assert [node.op_type for node in inner_body.node].count("MatMulIntegerToFloat") == 1


def test_a_kernel_dequantized_in_a_mapped_body_runs_on_integers_there(
    tmp_path: Path,
) -> None:
    kernel = _halved(lignax.quantize(_random((8, 16)), presets.w8_per_channel))
    quantizer = _activation(-3.0, 3.0)

    def apply(kernel: Any, x: jax.Array) -> jax.Array:
        return jax.lax.map(lambda rows: quantizer(rows) @ kernel.dequantize().T, x)

    x = _random((3, 5, 16), seed=1)
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(
            jax.tree_util.Partial(apply, kernel),
            [x],
            state=[StateInput(kernel.values, name="kernel", overridable=False)],
            input_names=["x"],
        )

    onnx.checker.check_model(model, full_check=True)
    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, x, _ORT_LEVEL.ORT_ENABLE_ALL, optimized),
        apply(kernel, x),
        rtol=1e-5,
        atol=1e-5,
    )
    (fused,) = [n for n in onnx.load(optimized).graph.node if n.op_type == "Loop"]
    (body,) = [a.g for a in fused.attribute if a.name == "body"]
    assert "QGemm" in {node.op_type for node in body.node}


@pytest.mark.parametrize("use_bias", [True, False])
def test_a_kernel_dequantized_before_a_mapped_body_runs_on_integers_there(
    use_bias: bool, tmp_path: Path
) -> None:
    linear = eqx.nn.Linear(
        16, 8, use_bias=use_bias, dtype=jnp.float32, key=jax.random.key(0)
    )
    kernel = _halved(lignax.quantize(linear.weight, presets.w8_per_channel))
    quantizer = _activation(-3.0, 3.0)

    def apply(kernel: Any, x: jax.Array) -> jax.Array:
        # As for a model whose kernels are all dequantized before it runs.
        layer = eqx.tree_at(lambda m: m.weight, linear, kernel.dequantize())
        return jax.lax.map(jax.vmap(lambda row: layer(quantizer(row))), x)

    x = _random((3, 5, 16), seed=1)
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(
            jax.tree_util.Partial(apply, kernel),
            [x],
            state=[StateInput(kernel.values, name="kernel", overridable=False)],
            input_names=["x"],
        )

    (loop,) = [node for node in model.graph.node if node.op_type == "Loop"]
    assert "kernel" in loop.input
    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, x, _ORT_LEVEL.ORT_ENABLE_ALL, optimized),
        apply(kernel, x),
        rtol=1e-5,
        atol=1e-5,
    )
    (fused,) = [n for n in onnx.load(optimized).graph.node if n.op_type == "Loop"]
    (body,) = [a.g for a in fused.attribute if a.name == "body"]
    assert "QGemm" in {node.op_type for node in body.node}


@pytest.mark.parametrize("loop", ["map", "scan"])
@pytest.mark.parametrize("rows", [(), (5,)], ids=["vector", "matrix"])
def test_equinox_linear_with_a_dequantized_kernel_in_a_loop_body(
    loop: str, rows: tuple[int, ...]
) -> None:
    linear = eqx.nn.Linear(16, 8, dtype=jnp.float32, key=jax.random.key(0))
    kernel = lignax.quantize(linear.weight, presets.w8_per_channel)

    def apply(kernel: Any, x: jax.Array) -> jax.Array:
        # Weights only: the body's slice of x has no recorded shape.
        def layer(row: jax.Array) -> jax.Array:
            fn = eqx.tree_at(lambda m: m.weight, linear, kernel.dequantize())
            return jax.vmap(fn)(row) if rows else fn(row)

        if loop == "map":
            return jax.lax.map(layer, x)
        return jax.lax.scan(lambda c, row: (c, layer(row)), 0.0, x)[1]

    x = _random((3, *rows, 16), seed=1)
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(
            jax.tree_util.Partial(apply, kernel),
            [x],
            state=[StateInput(kernel.values, name="kernel", overridable=False)],
            input_names=["x"],
        )

    onnx.checker.check_model(model, full_check=True)
    for level in (_ORT_LEVEL.ORT_DISABLE_ALL, _ORT_LEVEL.ORT_ENABLE_ALL):
        np.testing.assert_allclose(
            _run(model, x, level), apply(kernel, x), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("layout", [False, True], ids=["fixed", "layout change"])
def test_four_bit_kernel_dequantized_in_a_mapped_body_loads(layout: bool) -> None:
    kernel = lignax.quantize(_random((8, 32)), _W4_PER_CHANNEL)

    def apply(kernel: Any, x: jax.Array) -> jax.Array:
        return jax.lax.map(lambda rows: rows @ kernel.dequantize().T, x)

    x = _random((3, 5, 32), seed=1)
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(
            jax.tree_util.Partial(apply, kernel),
            [x],
            state=[
                StateInput(
                    kernel.values,
                    name="kernel",
                    overridable=False,
                    allow_layout_change=layout,
                )
            ],
            input_names=["x"],
            opset=21,
        )

    onnx.checker.check_model(model, full_check=True)
    (stored,) = [t for t in model.graph.initializer if t.name == "kernel"]
    assert stored.data_type == onnx.TensorProto.INT4
    # ONNX Runtime has no Loop kernel for INT4 state; the loop carries bytes.
    config = {"session.qdq_matmulnbits_accuracy_level": "0"}
    for level in (_ORT_LEVEL.ORT_DISABLE_ALL, _ORT_LEVEL.ORT_ENABLE_ALL):
        np.testing.assert_allclose(
            _run(model, x, level, session_config=config),
            apply(kernel, x),
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.parametrize("features", [16, 8], ids=["square", "not square"])
@pytest.mark.parametrize("batch", [(4,), (2, 3)], ids=["matrix", "sequence"])
def test_flax_kernel_quantized_per_input_row_matches_jax_in_a_default_session(
    features: int, batch: tuple[int, ...]
) -> None:
    nnx: Any = pytest.importorskip("flax.nnx")
    graphdef, state = nnx.split(nnx.Linear(16, features, rngs=nnx.Rngs(0)))
    # Quantized as stored, (in, out): one scale per contracted row.
    kernel = lignax.quantize(state["kernel"][...], presets.w8_per_channel)
    quantizer = _activation(-3.0, 3.0)

    def apply(kernel: Any, x: jax.Array) -> jax.Array:
        layer = nnx.merge(graphdef, state)
        layer.kernel = nnx.Param(kernel.dequantize())
        return layer(quantizer(x))

    x = _random((*batch, 16), seed=1)
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(
            jax.tree_util.Partial(apply, kernel),
            [x],
            state=[StateInput(kernel.values, name="kernel", overridable=False)],
            input_names=["x"],
        )

    onnx.checker.check_model(model, full_check=True)
    # ONNX Runtime 1.32 fused such a kernel with per-column scales: wrong values
    # for a square kernel, a failure at run time for the others.
    for level in (_ORT_LEVEL.ORT_DISABLE_ALL, _ORT_LEVEL.ORT_ENABLE_ALL):
        np.testing.assert_allclose(
            _run(model, x, level), apply(kernel, x), rtol=1e-5, atol=1e-5
        )


def test_a_mapped_body_also_reads_the_dequantized_kernel_through_a_copy(
    tmp_path: Path,
) -> None:
    kernel = _halved(lignax.quantize(_random((8, 16)), presets.w8_per_channel))
    quantizer = _activation(-3.0, 3.0)

    def apply(kernel: Any, x: jax.Array) -> jax.Array:
        weight = kernel.dequantize()
        return jax.lax.map(
            lambda rows: quantizer(rows) @ weight.T + jnp.copy(weight)[0, :8], x
        )

    x = _random((3, 5, 16), seed=1)
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(
            jax.tree_util.Partial(apply, kernel),
            [x],
            state=[StateInput(kernel.values, name="kernel", overridable=False)],
            input_names=["x"],
        )

    onnx.checker.check_model(model, full_check=True)
    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, x, _ORT_LEVEL.ORT_ENABLE_ALL, optimized),
        apply(kernel, x),
        rtol=1e-5,
        atol=1e-5,
    )
    (fused,) = [n for n in onnx.load(optimized).graph.node if n.op_type == "Loop"]
    (body,) = [a.g for a in fused.attribute if a.name == "body"]
    assert "QGemm" in {node.op_type for node in body.node}


@pytest.mark.parametrize("position", ["fixed", "overridable", "loop body"])
def test_unsigned_kernel_codes_need_no_session_setting(
    position: str, tmp_path: Path
) -> None:
    signed = lignax.quantize(_random((8, 16)), presets.w8_per_channel)
    kernel = _unsigned(signed)
    quantizer = _activation(-3.0, 3.0)

    def apply(kernel: Any, x: jax.Array) -> jax.Array:
        weight = kernel.dequantize()
        product = lambda rows: quantizer(rows) @ weight.T  # noqa: E731
        return jax.lax.map(product, x) if position == "loop body" else product(x)

    x = _random((3, 5, 16) if position == "loop body" else (5, 16), seed=1)
    np.testing.assert_array_equal(apply(kernel, x), apply(signed, x))
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(
            jax.tree_util.Partial(apply, kernel),
            [x],
            state=[
                StateInput(
                    kernel.values, name="kernel", overridable=position == "overridable"
                )
            ],
            input_names=["x"],
        )

    onnx.checker.check_model(model, full_check=True)
    (codes,) = [item for item in model.graph.initializer if item.name == "kernel"]
    assert codes.data_type == onnx.TensorProto.UINT8
    optimized = tmp_path / "optimized.onnx"
    feeds = {"kernel": np.asarray(kernel.values)} if position == "overridable" else {}
    # UINT8 x UINT8 kernels are exact on every CPU.
    np.testing.assert_allclose(
        _run(model, x, _ORT_LEVEL.ORT_ENABLE_ALL, optimized, {}, **feeds),
        apply(kernel, x),
        rtol=1e-5,
        atol=1e-5,
    )
    graph = onnx.load(optimized).graph
    if position == "loop body":
        (loop,) = [node for node in graph.node if node.op_type == "Loop"]
        (graph,) = [a.g for a in loop.attribute if a.name == "body"]
    assert "QGemm" in {node.op_type for node in graph.node}


_FUNCTION_QUANTIZER: Final[Any] = _activation(-2.0, 2.0)


@onnx_function
def _quantize_in_function(x: jax.Array) -> jax.Array:
    return _FUNCTION_QUANTIZER(x)


def test_onnx_function_body_holds_its_own_constants() -> None:
    x = _random((6, 4))

    # A Function that is the whole graph would be inlined.
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(lambda x: -_quantize_in_function(x), [x], input_names=["x"])

    (function,) = model.functions
    assert {"QuantizeLinear", "DequantizeLinear", "Constant"} <= {
        node.op_type for node in function.node
    }
    np.testing.assert_allclose(_run(model, x), -_FUNCTION_QUANTIZER(x))


_FUNCTION_KERNEL: Final[jax.Array] = _random((4, 3, 3, 3), seed=2)


@onnx_function
def _quantized_convolution_tokens(x: jax.Array) -> jax.Array:
    y = jax.lax.conv_general_dilated(x, _FUNCTION_KERNEL, (1, 1), "SAME")
    return _FUNCTION_QUANTIZER(y.transpose(0, 2, 3, 1).reshape(x.shape[0], -1, 4))


def test_onnx_function_quantizes_a_convolution_before_its_layout_operators() -> None:
    x = _random((2, 3, 6, 6), seed=3)

    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(
            lambda x: -_quantized_convolution_tokens(x), [x], input_names=["x"]
        )

    # The scale and zero point of the Function are defined before their first use.
    onnx.checker.check_model(model, full_check=True)
    (function,) = model.functions
    op_types = [node.op_type for node in function.node]
    layout = op_types.index("Transpose")
    assert "QuantizeLinear" in op_types[op_types.index("Conv") : layout]
    for level in (_ORT_LEVEL.ORT_DISABLE_ALL, _ORT_LEVEL.ORT_ENABLE_ALL):
        np.testing.assert_allclose(
            _run(model, x, level),
            -_quantized_convolution_tokens(x),
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.parametrize("preset", ["mxfp4", "mxfp8"])
def test_microscaling_kernels_are_valid_onnx(preset: str) -> None:
    # ONNX Runtime has no kernels for these types; the checker runs in _export.
    params = {"kernel": lignax.quantize(_random((8, 64)), getattr(presets, preset))}

    model = _export(params, opset=24)

    (dequantize,) = [
        node for node in model.graph.node if node.op_type == "DequantizeLinear"
    ]
    attributes = {
        item.name: onnx.helper.get_attribute_value(item)
        for item in dequantize.attribute
    }
    assert attributes == {
        "axis": 1,
        "block_size": 32,
        "output_dtype": onnx.TensorProto.FLOAT,
    }
    with pytest.raises(NotImplementedError, match="requires opset 24"):
        _export(params, opset=23)


def test_exports_without_quantization_do_not_import_lignax() -> None:
    script = (
        "import sys, jax2onnx; jax2onnx.to_onnx(lambda x: -x, [(2,)]); "
        "assert 'lignax' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_rejects_a_narrowed_activation_range() -> None:
    def apply(x: jax.Array) -> jax.Array:
        return export_ops.quantize_dequantize_linear(
            x,
            jnp.float32(0.5),
            None,
            qmin=-127,
            qmax=127,
            code_dtype="int8",
            axis=None,
            block_size=None,
        )

    with (
        export_ops.lowering_context(mode="qdq"),
        pytest.raises(ValueError, match=r"full INT8 range \[-128, 127\]"),
    ):
        to_onnx(apply, [(4,)])
