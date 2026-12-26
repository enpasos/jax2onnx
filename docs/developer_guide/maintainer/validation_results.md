# Validation Results of a Release

The CI job `installed package` builds the wheel, installs it without development
dependencies and runs `python -m jax2onnx.validation` outside of the checkout, on the CPU
and in Node.js, Chromium, Firefox and WebKit. The job fails if a result differs from JAX.
It also runs the examples of the documentation and checks their types.

To update [the page with the results](../../about/validation_results.md) in the pull
request of a release:

1. Set the new version in `pyproject.toml` and push it.
2. Download the artifact `validation-python-3.13` of the CI run.
3. Copy the report into the page:

   ```bash
   poetry run python scripts/update_validation_results.py validation.md
   ```

The script does not accept a report with failures or a report about a checkout.

The nightly workflow repeats the comparison with the newest versions that `pip install`
selects. It also exports the examples in the docstrings of JAX and compares the results.
If it fails, a new version of a dependency needs attention.

## Examples in the docstrings of JAX

These examples show how much of JAX is supported, and they were not written for this
project:

```bash
poetry run python scripts/check_jax_examples.py --only jax.numpy.linalg
```

Without `--only`, the script checks about 1,600 examples in 8 minutes. With `--part 0/3`,
it checks every third function, so that several processes can share the work. If an
example cannot be exported, add its function and the reason to `KNOWN` in the script.
