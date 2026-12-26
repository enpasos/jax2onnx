# Normalization Accuracy

This page is for maintainers who change how normalization layers are exported.
[Numerical Accuracy](../../user_guide/numerical_accuracy.md#normalization)
explains the formulas and lists the current limits.

## Rules for `normalization_mode="auto"`

1. Choose the form with the smallest reproducible error, and fix its error
   limits in a test.
2. Replace it by a native ONNX operator only if that operator stays within the
   same limits.

The limits are fixed for LayerNorm only, in
[test_layer_norm_precision.py](https://github.com/enpasos/jax2onnx/blob/main/tests/extra_tests/test_layer_norm_precision.py).
GroupNorm and RMSNorm still need a comparison with a `float64` calculation;
[test_group_norm_stability.py](https://github.com/enpasos/jax2onnx/blob/main/tests/extra_tests/test_group_norm_stability.py)
and
[test_normalization_export_policy.py](https://github.com/enpasos/jax2onnx/blob/main/tests/extra_tests/test_normalization_export_policy.py)
compare them with JAX.

- The CPU accuracy jobs in CI decide. GPU measurements are supplementary.
- A change of the limits, the inputs, the reference or the test conditions needs
  a reason and measurements before and after.
- A test never derives its limits from the current run.

The current limits come from measurements with ONNX Runtime 1.29 on an AMD
Ryzen 9 9950X3D with JAX 0.10.2 and 0.11.1, rounded up to two digits. Each CI job
writes its versions and CPU to the job summary.

## Details of the exported LayerNorm

- For `float32` with two-pass variance, the squares are added in `float64`. The
  result then depends less on the order of the additions in a runtime.
- With two-pass variance, a row of equal finite values is centered to exact
  zeros.
- `float16` and `bfloat16` inputs are normalized in `float32`.
- Squares use `Mul` instead of `Pow`. Otherwise, ONNX Runtime would recognize the
  pattern and replace it with its own `LayerNormalization`.

## Native GroupNorm

- The export adds or merges spatial axes, so that `GroupNormalization` always
  gets a rank-4 input. The
  [importer of TensorRT 10.9](https://github.com/onnx/onnx-tensorrt/blob/d5dce67db7c2e64b07e055571f5ec06f7f254de2/onnxOpImporters.cpp#L2260-L2330)
  requires this.
- Inputs with a known dimension of 0 keep the basic operators, because the
  checked runtimes cannot run the native operator on them.

## Benchmark

`scripts/benchmark_decoder_normalization.py` compares the speed of
`"auto"` and `"prefer_native"` on a small decoder. Run it on an idle machine:

```bash
JAX_PLATFORMS=cpu poetry run python scripts/benchmark_decoder_normalization.py \
  --warmup 100 --iterations 5000 --repeats 7 \
  --output /tmp/decoder-normalization.json
```

It reports the median time of an inference after the warm-up, the time to create
the session, and the first run. The JSON report also contains the versions, the
CPU, the errors against JAX and the operators of the optimized graph.

| Option | Use |
| --- | --- |
| `--dtype float16` | Measure the `float16` kernels |
| `--workload rmsnorm` | Measure a single RMSNorm |
| `--embed-dim`, `--num-heads`, `--ff-dim` | Set the model size |
| `--intra-op-threads 0` | Use the default number of threads |

Example result on an AMD Ryzen 9 7950X3D with ONNX Runtime 1.30.0 and the default
model size:

| Batch and sequence size | `"auto"` | `"prefer_native"` | Difference |
| --- | ---: | ---: | ---: |
| Fixed | 0.0443 ms | 0.0343 ms | -22.6% |
| Variable | 0.0514 ms | 0.0410 ms | -20.2% |

Both forms differed from JAX by at most 7.2e-7. The speed of another model
depends on its size and on the CPU. For x86 CPUs, ONNX Runtime 1.30 added faster
`float32` kernels for the native LayerNorm and RMSNorm operators, and version
1.31 [faster `float16` kernels](https://github.com/microsoft/onnxruntime/pull/32715).
