# tests/extra_tests/test_vmap_consistency_guard.py

"""An exported ``jax.vmap`` is either refused or agrees with JAX.

Each plugin with its own primitive carries its own batching rule. A rule that
mistakes the mapped axis for an axis of the sample yields a model of the right
shape with wrong values, and the plugin's own testcases do not notice. This
guard wraps every primitive testcase in ``jax.vmap``. It maps the last axis of
each input and picks a batch size that already occurs in the sample, so that
swapped axes cannot hide behind differing sizes.
"""

from __future__ import annotations

import zlib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx
from tests.t_generator import (
    generate_test_params,
    input_specs_for_test_param,
    load_plugin_metadata,
)

# Testcases whose vmapped export loads or computes wrongly, with the defect.
# An entry whose testcase passes fails the run until the entry is removed.
KNOWN_DEFECTS: dict[str, str] = {
    "lax/cond/cond_nested_conditional": (
        "selects boolean branch results with Where, which ONNX Runtime lacks"
    ),
    "lax/cond/cond_with_scatter": (
        "a branch subgraph reads a value ahead of the node that produces it"
    ),
    "random/random_seed/random_seed_basic": (
        "joins the two key words with different ranks"
    ),
}

_UNFED_DTYPES = ("float16", "bfloat16")


def _metadata_cases() -> list[dict[str, Any]]:
    cases = []
    for metadata in load_plugin_metadata():
        if not str(metadata.get("context", "")).startswith("primitives."):
            continue
        variants = [
            tp
            for tp in generate_test_params(metadata)
            if not tp["_jax_x64_test_setting"]
        ]
        if not variants:
            continue
        # Prefer the static variant; the guard feeds concrete shapes anyway.
        tp = next(
            (v for v in variants if v["testcase"] == metadata["testcase"]),
            variants[0],
        )
        if (
            tp.get("input_params")
            or tp.get("inputs_as_nchw")
            or tp.get("outputs_as_nchw")
            or tp.get("skip_numeric_validation")
        ):
            continue
        if not (tp.get("input_shapes") or tp.get("input_values")):
            continue
        if _sample_inputs(tp) is None:
            continue
        cases.append(tp)
    return sorted(cases, key=_case_id)


def _case_id(tp: dict[str, Any]) -> str:
    return f"{tp['context'].removeprefix('primitives.')}/{tp['component']}/{tp['testcase']}"


def _sample_inputs(tp: dict[str, Any]) -> list[np.ndarray] | None:
    """One sample per input, or ``None`` if this guard cannot feed the testcase."""
    specs = input_specs_for_test_param(tp, tp["callable"])
    values = tp.get("input_values")
    rng = np.random.default_rng(zlib.crc32(_case_id(tp).encode()))
    sizes = {"B": 3}
    samples = []
    for index, spec in enumerate(specs):
        if not isinstance(spec, jax.ShapeDtypeStruct):
            return None
        dtype = np.dtype(spec.dtype)
        if dtype.kind == "c" or dtype.name in _UNFED_DTYPES:
            return None
        shape = tuple(
            (
                int(dim)
                if isinstance(dim, (int, np.integer))
                else sizes.setdefault(str(dim), 3 + len(sizes))
            )
            for dim in spec.shape
        )
        if values is not None:
            sample = np.asarray(values[index]).astype(dtype)
            if sample.shape != shape:
                return None
        else:
            sample = _random(rng, shape, dtype)
        samples.append(sample)
    return samples


def _random(rng: np.random.Generator, shape: tuple[int, ...], dtype: np.dtype) -> Any:
    if dtype.kind == "f":
        raw = rng.standard_normal(size=shape) * 0.25
    elif dtype.kind in "iu":
        raw = rng.integers(0, 5, size=shape)
    else:
        raw = rng.random(size=shape) > 0.5
    return np.asarray(raw).astype(dtype)


def _defect(source: Any, inputs: list[np.ndarray], opset: int) -> str | None:
    """Describe how the export of ``source`` disagrees with JAX, if it does."""
    try:
        expected = source(*[jnp.asarray(x) for x in inputs])
    except Exception:
        return None  # JAX does not evaluate this either; there is nothing to match
    expected = [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(expected)]
    try:
        model = to_onnx(
            source,
            [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in inputs],
            opset=opset,
        )
    except Exception:
        return None  # refused
    try:
        onnx.checker.check_model(model, full_check=True)
    except Exception as error:
        return f"invalid model: {_brief(error)}"
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    try:
        session = ort.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        names = [value.name for value in session.get_inputs()]
        if len(names) != len(inputs):
            return f"model takes {len(names)} inputs instead of {len(inputs)}"
        actual = session.run(None, dict(zip(names, inputs)))
    except Exception as error:
        return f"ONNX Runtime fails: {_brief(error)}"
    if len(actual) != len(expected):
        return f"{len(actual)} outputs instead of {len(expected)}"
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got.shape != want.shape:
            return f"output {index} has shape {got.shape} instead of {want.shape}"
        if want.dtype.kind in "fc" or got.dtype.kind in "fc":
            same = np.allclose(
                got.astype(np.float64),
                want.astype(np.float64),
                rtol=1e-3,
                atol=1e-4,
                equal_nan=True,
            )
        else:
            same = np.array_equal(got, want)
        if not same:
            return f"output {index} differs from JAX"
    return None


def _brief(error: BaseException) -> str:
    return " ".join(str(error).split())[:300]


_CASES = _metadata_cases()


def _params() -> list[Any]:
    params = []
    for tp in _CASES:
        case_id = _case_id(tp)
        reason = KNOWN_DEFECTS.get(case_id)
        marks = [pytest.mark.xfail(reason=reason, strict=True)] if reason else []
        params.append(pytest.param(tp, id=case_id, marks=marks))
    return params


def test_known_defects_name_existing_testcases() -> None:
    known = {_case_id(tp) for tp in _CASES}
    assert sorted(set(KNOWN_DEFECTS) - known) == []


@pytest.mark.parametrize("tp", _params())
def test_vmapped_export_is_refused_or_matches_jax(tp: dict[str, Any]) -> None:
    source = tp["callable"]
    if hasattr(source, "instantiate"):
        source = source.instantiate()
    opset = tp.get("opset_version", 23)

    with jax.enable_x64(False):
        samples = _sample_inputs(tp)
        assert samples is not None
        sizes = [size for sample in samples for size in sample.shape]
        batch = max(sorted(set(sizes)), key=sizes.count) if sizes else 3
        batch = batch if batch >= 2 else 3
        in_axes = tuple(sample.ndim for sample in samples)
        rng = np.random.default_rng(zlib.crc32(_case_id(tp).encode()) + 1)
        from_values = tp.get("input_values") is not None
        inputs = [
            np.stack(
                [sample]
                + [
                    sample if from_values else _random(rng, sample.shape, sample.dtype)
                    for _ in range(batch - 1)
                ],
                axis=-1,
            )
            for sample in samples
        ]

        def mapped(*xs: Any) -> Any:
            return jax.vmap(source, in_axes=in_axes)(*xs)

        defect = _defect(mapped, inputs, opset)
        if defect is None:
            return
        if _defect(source, samples, opset) is not None:
            pytest.skip("the unmapped testcase already disagrees on these inputs")
    pytest.fail(
        f"jax.vmap over the last axis (batch size {batch}, input shapes "
        f"{[x.shape for x in inputs]}): {defect}"
    )
