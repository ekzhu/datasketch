# Contributing to datasketch

For a bug, include a small input that reproduces it and what you expected.
For a new API or a breaking change, open an issue first so we can discuss
the approach. See [project priorities](https://github.com/ekzhu/datasketch/discussions/252).

## Run the tests

Fork the repository, clone your fork and create a branch. From the repository
root, use Python 3.11+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).
The first command runs one test file. The second runs the local suite.

```sh
uv run --locked --extra test python -m pytest test/test_weighted_minhash.py
uv run --locked --extra test --extra aio python -m pytest
```

Add `--extra bloom` before `python` to include Bloom filter tests.
Redis, MongoDB and Cassandra tests run in separate CI jobs. Use disposable
databases if you run them locally. The tests can delete data.

## Optional pre-commit hooks

Run `uvx pre-commit install` once per clone to check staged files with Ruff,
validate YAML and TOML, and catch leftover merge markers. The hooks leave
your files unchanged.

Run `uvx pre-commit run --all-files` to check the whole repository, or
`uvx pre-commit uninstall` to remove the hook.

## Before opening a pull request

- Keep the change focused. For a bug fix, add a test that fails on the old code.
- For performance changes, compare the same inputs and seed on both versions.
  Include input sizes, package versions, timings and how you checked the results.
- Update the docs for public API changes. If existing sketches or indexes
  need rebuilding, explain how to migrate and prefix the title with `[BREAKING]`.
- Link the issue and say which tests you ran. Review any generated code yourself.

```sh
uvx ruff check .
uvx pyright
```

To preview the [documentation](https://ekzhu.github.io/datasketch/), run
`uv run --locked --with sphinx --with sphinx-rtd-theme python -m sphinx -b html docs docs/_build/html`
and open `docs/_build/html/index.html`.

To preview it with the version selector, which builds two releases as well, fetch the
tags and run
`uv run --locked --extra bloom --with sphinx --with sphinx-rtd-theme python docs/build_versions.py`
and open `docs/_build/versions/index.html`.
