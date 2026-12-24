# jax2onnx/plugins/jax/lax/eig.py

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
    with_requested_dtype,
)


def _real_pair(
    a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """The eigenvalues of the real matrices ``[[a, b], [c, d]]``."""
    half = (a - d) / 2
    square = half * half + b * c
    root = jnp.sqrt(jnp.abs(square))
    far = half + jnp.where(half < 0, -root, root)
    near = b * c / jnp.where(far == 0, 1, far)
    is_real = square >= 0
    imaginary = jnp.where(is_real, 0, root)
    middle = d + half
    return (
        lax.complex(jnp.where(is_real, d + far, middle), imaginary),
        lax.complex(jnp.where(is_real, d - near, middle), -imaginary),
    )


def _complex_pair(
    a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """The eigenvalues of the complex matrices ``[[a, b], [c, d]]``."""
    half = (a - d) / 2
    root = jnp.sqrt(half * half + b * c)
    opposite = half.real * root.real + half.imag * root.imag < 0
    far = half + jnp.where(opposite, -root, root)
    near = b * c / jnp.where(far == 0, 1, far)
    return d + far, d - near


def _eigenvalues(matrix: jax.Array) -> jax.Array:
    """The eigenvalues of matrices with one or two rows, in the order of LAPACK.

    The eigenvalue that is closer to the last diagonal element comes last. In a
    complex pair, the one with the positive imaginary part comes first.
    """
    dtype = jnp.result_type(matrix, jnp.complex64)
    if matrix.shape[-1] == 1:
        return matrix[..., 0].astype(dtype)
    a, b = matrix[..., 0, 0], matrix[..., 0, 1]
    c, d = matrix[..., 1, 0], matrix[..., 1, 1]
    pair = _complex_pair if jnp.iscomplexobj(matrix) else _real_pair
    first, second = pair(a, b, c, d)
    # LAPACK swaps the rows and columns of a lower triangular matrix.
    swap = (b == 0) & (c != 0)
    return jnp.stack(
        [jnp.where(swap, second, first), jnp.where(swap, first, second)], axis=-1
    )


@register_native_primitive(
    jaxpr_primitive=jax.lax.linalg.eig_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.eig.html",
    onnx=[
        {
            "component": "Gather",
            "doc": "https://onnx.ai/onnx/operators/onnx__Gather.html",
        },
        {"component": "Sqrt", "doc": "https://onnx.ai/onnx/operators/onnx__Sqrt.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
        {
            "component": "Concat",
            "doc": "https://onnx.ai/onnx/operators/onnx__Concat.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="eig",
    testcases=[
        {
            "testcase": "eig_1x1_values_only",
            "callable": lambda x: jax.lax.linalg.eig(
                x,
                compute_left_eigenvectors=False,
                compute_right_eigenvectors=False,
            ),
            "input_values": [np.asarray([[2.5]], dtype=np.float32)],
            "expected_output_dtypes": [with_requested_dtype()],
            "post_check_onnx_graph": EG(["Gather", "Concat"], no_unused_inputs=True),
        },
        {
            "testcase": "eig_1x1_left_only",
            "callable": lambda x: jax.lax.linalg.eig(
                x,
                compute_left_eigenvectors=True,
                compute_right_eigenvectors=False,
            ),
            "input_values": [np.asarray([[-1.25]], dtype=np.float32)],
            "expected_output_dtypes": [with_requested_dtype(), with_requested_dtype()],
            "post_check_onnx_graph": EG(["Gather", "Concat"], no_unused_inputs=True),
        },
        {
            "testcase": "eig_1x1_right_only",
            "callable": lambda x: jax.lax.linalg.eig(
                x,
                compute_left_eigenvectors=False,
                compute_right_eigenvectors=True,
            ),
            "input_values": [np.asarray([[0.75]], dtype=np.float32)],
            "expected_output_dtypes": [with_requested_dtype(), with_requested_dtype()],
            "post_check_onnx_graph": EG(["Gather", "Concat"], no_unused_inputs=True),
        },
        {
            "testcase": "eig_1x1_full",
            "callable": lambda x: jax.lax.linalg.eig(
                x,
                compute_left_eigenvectors=True,
                compute_right_eigenvectors=True,
            ),
            "input_values": [np.asarray([[3.0]], dtype=np.float32)],
            "expected_output_dtypes": [
                with_requested_dtype(),
                with_requested_dtype(),
                with_requested_dtype(),
            ],
            "post_check_onnx_graph": EG(["Gather", "Concat"], no_unused_inputs=True),
        },
        {
            "testcase": "eig_2x2_values_only_real",
            "callable": lambda x: jax.lax.linalg.eig(
                x,
                compute_left_eigenvectors=False,
                compute_right_eigenvectors=False,
            ),
            "input_values": [
                np.asarray(
                    [
                        [3.0, 1.0],
                        [0.0, 2.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "expected_output_dtypes": [with_requested_dtype()],
            "post_check_onnx_graph": EG(
                ["Sqrt", "Sign", "Concat"], no_unused_inputs=True
            ),
        },
        {
            "testcase": "eig_2x2_values_only_complex128",
            "callable": lambda x: jax.lax.linalg.eig(
                x,
                compute_left_eigenvectors=False,
                compute_right_eigenvectors=False,
            ),
            "input_values": [
                np.asarray(
                    [
                        [2.0 + 3.0j, 1.0 - 1.0j],
                        [0.0 + 0.0j, 2.0 + 3.0j],
                    ],
                    dtype=np.complex128,
                )
            ],
            "expected_output_dtypes": [np.float64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["Sqrt", "Sign", "Concat"], no_unused_inputs=True
            ),
        },
    ],
)
class EigPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.eig`` for matrices with one or two rows."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        size = eqn.invars[0].aval.shape[-1]
        vectors = len(eqn.outvars) - 1
        if size not in (1, 2) or (size == 2 and vectors):
            raise NotImplementedError(
                "jax2onnx exports the eigenvalues of general matrices with up to two "
                "rows, and no eigenvectors. For symmetric matrices of any size, use "
                "jnp.linalg.eigh or jnp.linalg.eigvalsh."
            )

        def results(matrix: jax.Array) -> list[jax.Array]:
            values = _eigenvalues(matrix)
            ones = jnp.ones(matrix.shape, values.dtype)
            return [values, *([ones] * vectors)]

        lower_decomposition(ctx, eqn, results)
