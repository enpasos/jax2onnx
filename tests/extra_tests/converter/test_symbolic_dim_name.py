# tests/extra_tests/converter/test_symbolic_dim_name.py

import jax.numpy as jnp
from jax2onnx.user_interface import to_onnx


def test_symbolic_batch_dim_is_preserved_ir():
    model = to_onnx(
        fn=lambda x: jnp.squeeze(x, axis=(-1, -3)),
        inputs=[(1, "B", 1)],
        model_name="symbolic_dim_test_ir",
    )
    input_tensor = model.graph.input[0]
    dim_param = input_tensor.type.tensor_type.shape.dim[1].dim_param
    assert dim_param == "B"


def test_a_calculated_size_has_its_formula_as_name():
    model = to_onnx(
        lambda x: (jnp.reshape(x, (x.shape[0], -1, 3)), jnp.ravel(x[0]), x[:, ::2]),
        [("B", "H", "W", 3)],
    )
    names = [
        [size.dim_param or size.dim_value for size in output.type.tensor_type.shape.dim]
        for output in model.graph.output
    ]
    assert names == [
        ["B", "H*W", 3],
        ["3*H*W"],
        ["B", "floordiv(H + 1, 2)", "W", 3],
    ]
