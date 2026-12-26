# Contributing

Bug reports, plugins, examples and corrections of the documentation are welcome.

- **Report a problem:** [Open an issue](https://github.com/enpasos/jax2onnx/issues)
  with a short program that reproduces it, and with the versions of jax2onnx, JAX
  and ONNX Runtime.
- **Add support for a function:**
  [Write a plugin](../developer_guide/plugin_system.md). This is usually a single
  Python file.
- **Add an example:** See [Examples](../developer_guide/plugin_system.md#examples).

[Architecture](../developer_guide/architecture.md) gives an overview of the code.

## Set up a checkout

You need Python 3.11 or newer and [Poetry](https://python-poetry.org/) 2.3 or
newer. Older versions of Poetry can install other versions of the dependencies
than the tested ones.

```bash
git clone https://github.com/enpasos/jax2onnx.git
cd jax2onnx
poetry install
```

To send a pull request, fork the repository on GitHub, clone your fork instead,
and install the hooks that check every commit:

```bash
poetry run pre-commit install
```

Checks in Node.js or a browser also need the JavaScript packages. Install them
with `npm ci`.

## Check a change

Run the tests for your change first. The tests in `tests/primitives` and
`tests/examples` are generated from the metadata of the plugins:

```bash
poetry run python scripts/generate_tests.py
poetry run pytest -q tests/primitives/test_lax.py::Test_neg
```

Run everything before you open a pull request:

```bash
./scripts/run_all_checks.sh
```

This command runs the hooks, generates the tests, and runs all tests. The hooks
can change files, for example their format. In this case the command stops. Review
the changes and start it again.

You can also run a single check:

| Check | Command |
| --- | --- |
| Format of a file | `poetry run pre-commit run black --files path/to/file.py` |
| All hooks | `poetry run pre-commit run --all-files` |
| Types | `./scripts/check_typing.sh` |
| All tests | `poetry run pytest -q` |
| Preview of the documentation | `poetry run mkdocs serve` |
| Links in the documentation | `poetry run mkdocs build --strict --site-dir "$(mktemp -d)"` |

Format with the hook and not with `poetry run black`, because the installed
version of Black can differ from the version that the project uses.

The checks with [browsers](../user_guide/browser_wasm.md#checks-for-contributors)
and with
[MaxText and MaxDiffusion](../developer_guide/maintainer/sota_example_maintenance.md)
need additional software. They are not part of a normal run.

## Pull requests

- Add a test that fails without your change. For a plugin, this is a
  [test case](../developer_guide/plugin_system.md#test-cases) in its metadata.
- Do not commit ONNX models or generated tests.
- If users notice the change, describe it in the [Roadmap](roadmap.md), in the
  section for the upcoming version.
