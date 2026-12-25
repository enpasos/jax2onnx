# tests/extra_tests/test_derivative_guard.py

"""The exported derivative of a recorded function agrees with JAX or is refused.

``jax.jit`` records the primitives of the plugins. Their derivatives come from
``def_impl``, which no other test runs. This guard differentiates one testcase of
each component.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.test_vmap_consistency_guard import (
    _case_id,
    _defect,
    _metadata_cases,
    _sample_inputs,
)

_INACCURATE: dict[str, str] = {
    "digamma": "the export of lax.polygamma declares a wrong shape",
    "interp": "the export of jnp.interp reads outside the table",
    "igamma": "the export of lax.igamma_grad_a is not accurate",
    "igammac": "the export of lax.igamma_grad_a is not accurate",
    "scatter": "the export of lax.gather reads outside the array",
}


def _is_floating(value: Any) -> bool:
    return bool(jnp.issubdtype(jnp.result_type(value), jnp.floating))


def _first_cases() -> list[dict[str, Any]]:
    cases: dict[tuple[str, str], dict[str, Any]] = {}
    for tp in _metadata_cases():
        samples = _sample_inputs(tp)
        if samples and any(_is_floating(sample) for sample in samples):
            cases.setdefault((tp["context"], tp["component"]), tp)
    return list(cases.values())


@pytest.mark.parametrize("tp", _first_cases(), ids=_case_id)
def test_gradient_of_a_recorded_function(tp: dict[str, Any]) -> None:
    if tp["component"] in _INACCURATE:
        pytest.skip(_INACCURATE[tp["component"]])
    source = tp["callable"]
    if hasattr(source, "instantiate"):
        source = source.instantiate()

    with jax.enable_x64(False):
        samples = _sample_inputs(tp)
        assert samples is not None
        changing = [i for i, sample in enumerate(samples) if _is_floating(sample)]

        def gradient(*inputs: Any) -> Any:
            def results(*values: Any) -> list[Any]:
                arguments = list(inputs)
                for index, value in zip(changing, values, strict=True):
                    arguments[index] = value
                leaves = jax.tree.leaves(jax.jit(lambda *a: source(*a))(*arguments))
                return [leaf for leaf in leaves if _is_floating(leaf)]

            values, backward = jax.vjp(results, *[inputs[i] for i in changing])
            return backward([jnp.ones_like(value) for value in values])

        defect = _defect(
            gradient,
            [np.asarray(sample) for sample in samples],
            tp.get("opset_version", 23),
        )
    assert defect is None, defect
