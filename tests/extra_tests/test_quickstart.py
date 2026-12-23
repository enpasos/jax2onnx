# tests/extra_tests/test_quickstart.py

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import onnx
import pytest

from flax import nnx

import jax2onnx.quickstart

from jax2onnx import onnx_function
from jax2onnx.user_interface import allclose, allclose_onnxruntime_web, to_onnx


class _QuickstartMLP(nnx.Module):
    def __init__(self, din: int, dmid: int, dout: int, *, rngs: nnx.Rngs):
        self.linear1 = nnx.Linear(din, dmid, rngs=rngs)
        self.dropout = nnx.Dropout(rate=0.1, deterministic=True, rngs=rngs)
        self.bn = nnx.BatchNorm(dmid, use_running_average=True, rngs=rngs)
        self.linear2 = nnx.Linear(dmid, dout, rngs=rngs)

    def __call__(self, x):
        x = self.bn(self.linear1(x))
        x = self.dropout(x, deterministic=True)
        x = nnx.gelu(x)
        return self.linear2(x)


@onnx_function
class _MLPBlock(nnx.Module):
    def __init__(self, dim: int, *, rngs: nnx.Rngs):
        self.linear1 = nnx.Linear(dim, dim, rngs=rngs)
        self.linear2 = nnx.Linear(dim, dim, rngs=rngs)
        self.batchnorm = nnx.BatchNorm(dim, use_running_average=True, rngs=rngs)

    def __call__(self, x):
        return nnx.gelu(self.linear2(self.batchnorm(nnx.gelu(self.linear1(x)))))


class _QuickstartModel(nnx.Module):
    def __init__(self, dim: int, *, rngs: nnx.Rngs):
        self.block1 = _MLPBlock(dim, rngs=rngs)
        self.block2 = _MLPBlock(dim, rngs=rngs)

    def __call__(self, x):
        return self.block2(self.block1(x))


class TestQuickstart:
    def test_quickstart_execution_ir(self, tmp_path):
        nnx_rng = nnx.Rngs(0)
        model = _QuickstartMLP(din=30, dmid=20, dout=10, rngs=nnx_rng)
        onnx_model = to_onnx(
            model,
            [("B", 30)],
            model_name="quickstart_ir",
        )
        out_file = tmp_path / "my_callable.onnx"
        onnx.save_model(onnx_model, out_file)
        loaded = onnx.load(out_file)
        onnx.checker.check_model(loaded)
        graph = loaded.graph
        assert len(graph.input) == 1
        assert len(graph.output) == 1

    def test_quickstart_web_model_runs_in_onnxruntime_web_wasm(self, tmp_path):
        if shutil.which("node") is None:
            pytest.skip("Node.js is required for the web quickstart test")
        repo_root = Path(__file__).resolve().parents[2]
        if not (
            repo_root / "node_modules" / "onnxruntime-web" / "package.json"
        ).is_file():
            pytest.skip("Run `npm install` to enable onnxruntime-web tests")

        out_file = tmp_path / "web_mlp.onnx"
        sidecar = tmp_path / "web_mlp.onnx.data"
        model = jax2onnx.quickstart.build_quickstart_web_model()
        exported = jax2onnx.quickstart.export_quickstart_web_model(out_file)

        assert exported == out_file
        assert out_file.is_file()
        assert not sidecar.exists()

        loaded = onnx.load(out_file)
        onnx.checker.check_model(loaded)
        assert not any(init.external_data for init in loaded.graph.initializer)
        assert len(loaded.graph.input) == 1
        assert len(loaded.graph.output) == 1

        xs = [np.arange(16, dtype=np.float32).reshape(2, 8) / np.float32(8.0)]
        passed_jax, jax_msg = allclose(
            model,
            str(out_file),
            xs,
            rtol=1e-5,
            atol=1e-5,
        )
        assert passed_jax, jax_msg

        passed_web, web_msg = allclose_onnxruntime_web(
            str(out_file),
            xs,
            rtol=1e-5,
            atol=1e-5,
        )
        assert passed_web, web_msg

    def test_quickstart_docs_models_exist(self):
        # Generate artifacts if missing to avoid failures on fresh clones.
        jax2onnx.quickstart.main()

        docs_dir = Path(__file__).resolve().parents[2] / "onnx"
        for filename in (
            "my_callable.onnx",
            "web_mlp.onnx",
            "model_with_function.onnx",
        ):
            onnx_path = docs_dir / filename
            assert onnx_path.exists(), f"{onnx_path} is missing"
            loaded = onnx.load(onnx_path)
            onnx.checker.check_model(loaded)


class TestQuickstartFunctions:
    def test_quickstart_functions_execution_ir(self, tmp_path):
        nnx_rng = nnx.Rngs(0)
        model = _QuickstartModel(256, rngs=nnx_rng)
        onnx_model = to_onnx(
            model,
            [(100, 256)],
            model_name="quickstart_functions_ir",
        )
        out_file = tmp_path / "model_with_function.onnx"
        onnx.save_model(onnx_model, out_file)
        loaded = onnx.load(out_file)
        onnx.checker.check_model(loaded)
        op_types = {node.op_type for node in loaded.graph.node}
        for fn in getattr(loaded, "functions", []) or []:
            op_types.update(node.op_type for node in fn.node)
        assert "BatchNormalization" in op_types
        assert "Gemm" in op_types
