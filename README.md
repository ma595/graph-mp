# graph-mp

## Installation

Requirements: [uv](https://docs.astral.sh/uv/) and Python 3.13 or later. uv installs a suitable
Python itself if none is found.

```sh
git clone https://github.com/ma595/graph-mp.git
cd graph-mp
uv sync
```

`uv sync` creates `.venv` with the exact versions in `uv.lock`, including the development tools
(pytest), and installs the `mppde` package from `src/` in editable mode, so changes to the source
take effect without reinstalling. Run it again after pulling changes to `pyproject.toml` or
`uv.lock`.

## Running

Run these from the repository root.

| Task | Command |
|---|---|
| Tests | `uv run pytest` |
| A script, e.g. `main.py` | `uv run python main.py` |
