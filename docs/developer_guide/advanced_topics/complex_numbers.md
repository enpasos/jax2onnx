# Complex Numbers

Most ONNX operators do not accept complex numbers. jax2onnx therefore stores a
complex array of shape `(...)` as a real array of shape `(..., 2)`. On the last
axis, index 0 is the real part and index 1 the imaginary part. The ONNX operator
`DFT` uses the same form.

| JAX dtype | dtype of the two parts |
| --- | --- |
| `complex64` | `float32` |
| `complex128` | `float64` |

[Known Limitations](../../user_guide/known_limitations.md#complex-numbers) lists
operations without support for complex arrays. This page shows how to add one.

## Two ways to support an operation

- **With JAX functions.** `plugins/jax/lax/_complex_forms.py` contains formulas that
  compute with the real and the imaginary part. The converter traces such a formula
  instead of the operation. Prefer this way, because it needs no ONNX nodes.
- **In the plugin**, if the operation needs certain ONNX operators, as in the
  following example.

For an operation of JAX with neither of them, the export raises `NotImplementedError`.

## Example

This function computes the square of a complex array:
(*a* + *b*i)² = (*a*² − *b*²) + (*ab* + *ab*)i.

```python
import onnx_ir as ir

from jax2onnx.plugins._complex_utils import (
    ensure_packed_real_pair,
    pack_real_imag_pair,
    split_packed_real_imag,
)


def lower_complex_square(ctx, z):
    pairs, dtype = ensure_packed_real_pair(ctx, z, name_hint="square_in")
    a, b = split_packed_real_imag(ctx, pairs, dtype, prefix="square")

    def add_node(op_type, left, right):
        output = ir.val(ctx.fresh_name("square"), dtype=dtype, shape=a.shape)
        return ctx.builder.op(op_type, [left, right], output=output)

    ab = add_node("Mul", a, b)
    real = add_node("Sub", add_node("Mul", a, a), add_node("Mul", b, b))
    imag = add_node("Add", ab, ab)
    return pack_real_imag_pair(ctx, real, imag, dtype, name_hint="square_out")
```

## Rules

- **Ask JAX whether an array is complex:**
  `np.issubdtype(var.aval.dtype, np.complexfloating)`. The ONNX value cannot tell,
  because a real array can also have a last axis of size 2.
- **Convert real operands with `pack_known_real`.** For the same reason,
  `ensure_packed_real_pair` would mistake a real array of shape `(..., 2)` for a
  complex one.
- **Consider the additional axis.** An `axis` parameter refers to the axes in JAX.
  Convert a negative axis with the number of dimensions in JAX. Otherwise, -1 is
  the axis of the real and imaginary parts.
- **Raise `NotImplementedError`** if a plugin with a primitive of its own, such as
  `jax.numpy.stack`, does not support complex arrays. The converter does not check
  these primitives.

## Helper functions

All functions are in `plugins/_complex_utils.py`:

| Function | Result |
| --- | --- |
| `ensure_packed_real_pair(ctx, value, name_hint=...)` | The array in the form `(..., 2)`, and the dtype of its parts |
| `pack_known_real(ctx, value, dtype, name_hint=...)` | A real array in the form `(..., 2)`, with imaginary part 0 |
| `split_packed_real_imag(ctx, value, dtype, prefix=...)` | Real part and imaginary part as separate arrays |
| `pack_real_imag_pair(ctx, real, imag, dtype, name_hint=...)` | The reverse of the previous function |
| `conjugate_packed_tensor(ctx, value, dtype, prefix=...)` | The complex conjugate |
| `resolve_common_real_dtype(left, right)` | Common dtype of the parts of two arrays |
| `cast_real_tensor(ctx, value, dtype, name_hint=...)` | The array with another dtype of its parts |
| `pack_for_transpose(ctx, value, source_dtype, perm, name_hint=...)` | Array and permutation with the additional axis |

Good examples are `lax/mul.py`, `lax/conj.py` and `lax/transpose.py` in
`plugins/jax/`.
