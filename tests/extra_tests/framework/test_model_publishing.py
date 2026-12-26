# tests/extra_tests/framework/test_model_publishing.py

"""The documentation links to the files that the tests write and the script publishes."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from scripts import generate_readme

_REPOSITORY = Path(__file__).resolve().parents[3]
_URL = "https://netron.app/?url=https://huggingface.co/enpasos/jax2onnx-models/resolve/main/"


def test_link_to_a_model_with_a_dot_in_its_name() -> None:
    key = ("examples.maxtext", "MaxText_llama3_1_8b")
    grouped = {key: [{"testcase": "maxtext_llama3.1-8b"}]}
    results = {(*key, "maxtext_llama3_1_8b"): "✅"}
    ((testcase,),) = generate_readme.merge_test_results(grouped, results).values()
    # The generated test writes onnx/examples/maxtext/maxtext_llama3_1-8b.onnx.
    file = "examples/maxtext/maxtext_llama3_1-8b.onnx"
    assert testcase["result"] == f"[`maxtext_llama3.1-8b`]({_URL}{file}) ✅"


@pytest.mark.skipif(shutil.which("bash") is None, reason="The script needs bash")
def test_incomplete_models_are_not_published(tmp_path: Path) -> None:
    checkout, published = tmp_path / "jax2onnx", tmp_path / "jax2onnx-models"
    for folder in ("scripts", "docs", "onnx/examples"):
        (checkout / folder).mkdir(parents=True)
    shutil.copy(_REPOSITORY / "scripts" / "sync_onnx_models.sh", checkout / "scripts")
    (checkout / "README.md").write_text(f"[one]({_URL}one.onnx)", encoding="utf-8")
    (checkout / "docs" / "examples.md").write_text(
        f"[two]({_URL}examples/two.onnx) ✅", encoding="utf-8"
    )
    (checkout / "onnx" / "one.onnx").touch()
    published.mkdir()
    (published / "one.onnx").touch()

    script = checkout / "scripts" / "sync_onnx_models.sh"
    run = subprocess.run(["bash", str(script)], capture_output=True, text=True)

    assert run.returncode == 1
    assert run.stderr.splitlines()[1:] == ["examples/two.onnx"]
    assert (published / "one.onnx").exists()
