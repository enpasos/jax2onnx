# Numerical Accuracy

JAX and ONNX Runtime evaluate the same formulas, but they add numbers in a
different order and approximate functions such as `exp` differently. Small
differences between their results are therefore normal. This page shows how the
export keeps them small and where larger ones are known.

The tests behind this page run ONNX Runtime on the CPU. Check your own model on
the runtime and hardware you deploy to, as described in
[Validation](validation.md).

## Exported formulas

A formula can be correct and still lose digits in floating-point arithmetic. For
a very small `x`, for example, `1 + x` rounds to 1, and `log(1 + x)` returns 0
instead of about `x`. For such functions, the export uses an equivalent formula
that keeps the digits:

| Function | Problem of the direct formula | Exported formula |
| --- | --- | --- |
| `log1p(x)` | `log(1 + x)` loses a small `x` | `x * log(u) / (u - 1)` with `u = 1 + x`, or `x` if `u` rounds to 1 |
| `expm1(x)` | `exp(x) - 1` loses digits near 0 | `x * (u - 1) / log(u)` with `u = exp(x)`, or `x` if `u` rounds to 1 |
| `jnp.sinh(x)` | `(exp(x) - exp(-x)) / 2` loses digits near 0 | `sign(x) * (t + t / (t + 1)) / 2` with `t = expm1(abs(x))` |
| `jax.nn.log_sigmoid(x)` | `log(sigmoid(x))` becomes `-inf` if `sigmoid(x)` rounds to 0 | `min(x, 0) - log1p(exp(-abs(x)))` |
| `lax.cumlogsumexp(x)` | `exp(x)` overflows for a large `x` | `m + log(sum(exp(x - m)))` with the largest value `m` so far |
| `cos(x)` in `float64` | ONNX Runtime 1.24.1 has no `Cos` for `float64` | `1 - 2 * sin(x / 2)**2` |
| `atan2(y, x)` in `float64` | ONNX Runtime has no `Atan` for `float64` | Half-angle formulas and a polynomial |

The formula for `log1p` works because the rounding error of `u` occurs in both
`log(u)` and `u - 1` and nearly cancels in their quotient. The factor `x` keeps
all its digits.

Tests limit the error of these functions:

| Function | Dtype | Largest allowed error |
| --- | --- | --- |
| `log1p`, `expm1`, `sinh`, `log_sigmoid`, `jax.nn.log1mexp` | `float16`, `float32`, `float64` | 8 ulp |
| The same functions | `bfloat16` | 1 ulp |
| `cos` | `float64` | 2e-15 absolute |
| `atan2` | `float64` | 4e-15 absolute |

One ulp is the distance between two neighboring floating-point numbers.

## float16 and bfloat16

- **`float16` addition, subtraction and multiplication** are computed in
  `float32` and then rounded to `float16`. This gives the correctly rounded
  `float16` result. Without the explicit rounding, ONNX Runtime can keep
  `float32` precision between two operations, which JAX does not.
- **`lax.rsqrt` in `float16`** computes `1 / sqrt(x)` in `float32` and rounds
  once.
- **`bfloat16` operators that the target opset does not allow** are computed in
  `float32` and rounded once; see the
  [table of operators](../about/dependencies.md#bfloat16-and-the-onnx-operator-schemas).

## Normalization

LayerNorm and GroupNorm compute

```text
y = scale * (x - mean) / sqrt(var + epsilon) + bias
```

The variance `var` has two formulas:

```text
two-pass:  mean((x - mean)**2)
fast:      max(mean(x**2) - mean**2, 0)
```

Both are mathematically equal. The fast formula subtracts two almost equal
numbers if the mean is large compared with the spread. With a mean of 1000, both
numbers are about 1,000,000, where neighboring `float32` numbers are 0.0625
apart. A variance of 1 then has hardly more than one correct digit.

The export uses the formula of the layer: the fast one for Flax by default, the
two-pass one for Equinox and for Flax with `use_fast_variance=False`.

RMSNorm has no such subtraction: `y = scale * x / sqrt(mean(x**2) + epsilon)`.

### Choose the exported form

[`normalization_mode`](api.md#normalization-representation) decides between
basic operators and the ONNX operators for normalization:

| Layer | Operator with `"prefer_native"` | From opset |
| --- | --- | ---: |
| LayerNorm | `LayerNormalization` | 17 |
| GroupNorm | `GroupNormalization` | 21 |
| RMSNorm | `RMSNormalization` | 23 |

Basic operators remain in use for lower opsets, for GroupNorm with two-pass
variance, for the GroupNorm of Equinox, for Flax Linen LayerNorm with
`use_fast_variance=False`, and for layers with masks or distributed axes.

`"auto"` and `"force_decomposed"` export the same graph today. `"auto"` may use
an ONNX operator in a later version, if it is as accurate. Choose
`"force_decomposed"` if

- a dimension of a GroupNorm input can be 0 at run time, or
- TensorRT runs a GroupNorm with one group. Up to at least version 10.16.1, it
  normalizes each channel separately
  ([TensorRT #4756](https://github.com/NVIDIA/TensorRT/issues/4756)).

### Accuracy of LayerNorm

A [test](https://github.com/enpasos/jax2onnx/blob/main/tests/extra_tests/test_layer_norm_precision.py)
limits the largest absolute error of an output. Its `float32` input has 257 rows
with 384 features, three of them with large outliers:

| Exported form | Variance | Compared with a `float64` calculation | Compared with JAX |
| --- | --- | ---: | ---: |
| Basic operators | Two-pass | 4.1e-6 | 3.9e-6 |
| Basic operators | Fast | 4.1e-6 | 5.8e-6 |
| `LayerNormalization` | Two-pass | 1.2e-5 | 1.2e-5 |
| `LayerNormalization` | Fast | 1.2e-5 | 1.4e-5 |

This is why `"auto"` selects the basic operators. The limits hold for this test,
with and without graph optimizations. They are no guarantee for other inputs.
GroupNorm and RMSNorm are only compared with JAX, not with a more exact
calculation.

Use varied inputs to check a model with normalization layers. If all values of a
group are equal, the variance is 0, and the layer amplifies rounding errors.

## Known differences

| Case | JAX | Exported model |
| --- | --- | --- |
| NaN in `max`, `min`, `argmax`, `argmin` and max pooling | NaN, or its position | Can ignore a NaN that is not the first number |
| Conversion of NaN or of a number outside the range to an integer dtype other than `int8` and `uint8` | 0 for NaN, otherwise the nearest integer of the range | Another integer, which depends on the CPU |
| `jnp.sum` and `jnp.mean` of more than about 100,000 `float32` numbers | Relative error near 1e-7, because JAX adds the numbers in groups | Up to 1e-4 for 100,000 numbers and 1 % for ten million. Sum over one axis after the other to keep it small. |
| `jax.nn.sigmoid(x)` in `float32` below about -10 | Correct to 7 digits | Absolute error near 1e-7, and 0 below about -18. The logarithm is then `-inf`. Use `jax.nn.log_sigmoid(x)` instead. |
| Inputs and results that are closer to 0 than about 1.2e-38 in `float32` or 2.2e-308 in `float64` | Count as 0 on the CPU | Keep their value |
| The sign of a zero in `max`, `min`, `where`, `sign`, `relu`, `cumsum`, `expm1` and similar functions. It matters for `1 / x` and `jnp.arctan2`. | As in IEEE 754 | Can be the other sign |
| `lax.top_k` of `0.0` and `-0.0` | `0.0` is larger | Both are equal |
| `atan2` of subnormal `float64` numbers, which are smaller than about 2.2e-308 | Wrong in some cases, because JAX rounds such numbers to 0 on the CPU | Correct in the checked cases |
| `lax.bitcast_convert_type` from an integer that encodes NaN, below opset 26 | NaN with the same bits | NaN, possibly with other bits |
| `lax.rsqrt(65504)` in `float16` | JAX 0.8.1 rounds to the neighboring number | Same as JAX 0.10.2 |
| `jnp.arange` with an integer dtype and a fractional start or step | JAX 0.8.1 returns `0, 1, 2, …` for `jnp.arange(0.5, 4, 0.5, dtype=jnp.int32)` | Zeros, as in JAX 0.8.2 and newer |

An integer `jnp.arange` with a NaN bound, or with a float bound of 2**63 or more,
can also differ.

JAX 0.10.2 cannot compile some `float16` attention layers for the CPU, and no
checked version can compile some products with the algorithm `F64_F64_F64`. These
models export, but there is no compiled JAX result to compare them with.
