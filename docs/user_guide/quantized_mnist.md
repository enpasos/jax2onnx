# Quantized MNIST

This example trains a small classifier, quantizes it with
[Qwix](https://github.com/google/qwix), and exports both versions with
`to_onnx`. A separate script then evaluates the ONNX files without JAX.

## Results

| | `float32` | 8-bit weights and activations |
| --- | ---: | ---: |
| Correct predictions for 10,000 test images | 9,796 | 9,793 |
| File size in bytes | 407,044 | 106,082 |
| Median time per image | 0.0066 ms | 0.0526 ms |
| Peak memory of the process | 72.6 MiB | 72.3 MiB |

- The quantized file is 74% smaller and makes three more errors.
- Its outputs equal those of JAX exactly for all test images. For `float32`, they
  differ by at most 1.9e-5.
- This small model runs about eight times slower when quantized. A smaller file
  does not mean a faster model.

Measured with ONNX Runtime 1.31.1 on an AMD Ryzen 9 7950X3D under Linux (WSL2),
with one thread, one image per call, and 1,000 calls after 100 warm-up calls.

## Model and quantization

- **Model:** `784 → Dense(128) → ReLU → Dense(10)` without biases. The pixels are
  divided by 255.
- **Training:** 20 epochs on 55,000 images with Adam, learning rate 0.001, batch
  size 128 and seed 0. The other 5,000 training images serve to choose the scale
  of the activations.
- **Weights:** `int8`, scaled by their largest absolute value.
- **Activations:** `int8` with fixed scales, 1/64 for the input and 1/8 for the
  hidden layer. These are the smallest powers of two that cover the largest value.
- **Products:** summed in `int32`, then scaled to `float32`.

The scales are powers of two because a division by them is exact. JAX and ONNX
Runtime then round to the same integers. With another scale, the last digit of a
division can differ, and a value close to a half can be rounded up in one program
and down in the other.

The export needs no special options:

```python
model = to_onnx(prepared_model, [("B", 784)])
```

The scripts use a fixed batch size of 1 instead of `"B"`.

## Run the example

Use Python 3.12 and the root of a
[repository checkout](../about/contributing.md). The files are written to `/tmp`,
outside the repository.

### 1. Prepare an environment

The variables make Poetry install into the new environment and leave your usual
one unchanged:

```bash
python3.12 -m venv /tmp/mnist-prepare
export VIRTUAL_ENV=/tmp/mnist-prepare
export POETRY_CACHE_DIR=/tmp/mnist-poetry-cache
poetry env info --path   # must print /tmp/mnist-prepare
poetry install --no-interaction
/tmp/mnist-prepare/bin/python -m pip install --no-deps \
  -r scripts/requirements-quantized-mnist.txt
/tmp/mnist-prepare/bin/python -m pip check
```

### 2. Download the data

```bash
/tmp/mnist-prepare/bin/python - <<'PY'
import hashlib
from pathlib import Path
import urllib.request

path = Path("/tmp/mnist.npz")
url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
urllib.request.urlretrieve(url, path)
expected = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
    raise SystemExit("MNIST checksum mismatch")
PY
```

The data set is MNIST by Yann LeCun and Corinna Cortes, derived from NIST data,
under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The archive
comes from
[Keras](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py).

### 3. Train, export and validate

```bash
for step in train export validate; do
  /tmp/mnist-prepare/bin/python scripts/quantized_mnist.py $step \
    --data /tmp/mnist.npz --workdir /tmp/mnist-run || break
done
```

`validate` stores the outputs of JAX for all test images. The scripts read the
test images only after the weights, the scales and the ONNX files are fixed.

### 4. Evaluate without JAX

The second environment contains only NumPy, ONNX Runtime and their dependencies:

```bash
python3.12 -m venv /tmp/mnist-runtime
/tmp/mnist-runtime/bin/python -m pip install \
  -r scripts/requirements-quantized-mnist-runtime.txt
mkdir -p /tmp/mnist-deploy
cp scripts/run_quantized_mnist.py /tmp/mnist-deploy/

run=/tmp/mnist-run
evaluate() {
  env -u PYTHONPATH /tmp/mnist-runtime/bin/python -I \
    /tmp/mnist-deploy/run_quantized_mnist.py "$@"
}
for variant in fp32 w8a8; do
  for optimization in off on; do
    evaluate --model "$run/$variant.onnx" --variant $variant \
      --data /tmp/mnist.npz --native-outputs "$run/native_outputs.npz" \
      --optimization $optimization \
      --output "$run/$variant-$optimization.json" \
      --logits "$run/$variant-$optimization.npz"
  done
done
evaluate --compare-results "$run" --output "$run/runtime-summary.json"
```

`off` and `on` stand for ONNX Runtime without and with graph optimizations. The
commands check these conditions:

- The `float32` model reaches at least 97% accuracy in JAX and in ONNX Runtime.
- The quantized model makes at most 50 more errors.
- Its outputs match JAX for all test images with `rtol=atol=1e-6`.
- Its file has at most 40% of the size of the `float32` file.
