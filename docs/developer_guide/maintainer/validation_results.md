# Validation Results of a Release

The CI job `installed package` builds the wheel, installs it without development
dependencies and runs `python -m jax2onnx.validation` outside of the checkout. It
covers the CPU, Node.js, Chromium, Firefox and WebKit. The job fails if a result
differs from JAX. It also runs the examples of the documentation with the installed
package and checks their types.

To update the [results page](../../about/validation_results.md) in a release pull
request:

1. Set the new version in `pyproject.toml` and push it.
2. Download the artifact `validation-python-3.13` of the CI run.
3. Copy the report into the page:

   ```bash
   poetry run python scripts/update_validation_results.py validation.md
   ```

The script refuses reports with failures and reports about a source tree.

The nightly workflow repeats the validation with the newest versions that
`pip install` selects. It also exports the examples in the docstrings of JAX and
compares the results. A failure there means that a new release of a dependency
needs attention.

## Examples in the docstrings of JAX

The docstrings are a measure of coverage that does not come from this project:

```bash
poetry run python scripts/check_jax_examples.py --only jax.numpy.linalg
```

Without `--only`, the script checks about 1,600 examples in 8 minutes. `--part 0/3`
checks every third function, so that several processes can share the work. If an
example cannot work, add its function to `KNOWN` in the script with the reason.
