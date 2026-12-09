# Contributing

## Tests on a CPU

```bash
uv sync --inexact            # Python 3.12 by default (.python-version); dev tools included
uv run pytest                # unit tests with fake embeddings; no network, no GPU
uv run ruff format --check src tests && uv run ruff check src tests
uv run mypy
```

`--inexact` keeps a GPU torch build that you installed yourself (plain `uv sync` removes it).

emeans-core comes from PyPI. To work on both at once, install a checkout of it over the locked
version and run without syncing, which would put the PyPI one back:

```bash
uv pip install -e ../emeans-core
uv run --no-sync pytest
```

CI runs the CPU suite on Python 3.11 and 3.14, each with the oldest supported (`0.14.0`) and the
latest `llama-index-core`. Tests that need a GPU are marked `gpu` and skip themselves when torch sees
none.

## Changes

Small commits with clear messages; update `CHANGELOG.md` under *Unreleased*.
