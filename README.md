# empkins-io

Load and convert EmpkinS sensor data.

## Development

Requires Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/empkins/empkins-io.git
cd empkins-io
uv sync --locked --all-extras
uv run poe ci_check
uv run poe test
uv build --no-sources
```

`uv run poe lint` checks fatal errors across the legacy codebase. `lint_strict` runs the
full existing rule set; remaining legacy findings are not suppressed in configuration.
`uv run poe format` formats source and tests. CI runs the fatal check and formatter check.

Notebook tools are separate: `uv sync --group notebooks`, followed by
`uv run poe register_ipykernel`. Runtime installations do not request BioPsyKit's Jupyter extra.

To add a dependency, use `uv add <package>`; after metadata changes run `uv lock`.

## Local development against sibling repositories

`pyproject.toml` and `uv.lock` only contain remote sources (PyPI / git). To develop against local checkouts of
sibling repositories (e.g. BioPsyKit), overlay them as editable installs, configured from outside the repo:

1. Install [direnv](https://direnv.net) and copy `.envrc.example` to `.envrc` (git-ignored). Adapt the paths in
   `UV_LOCAL_EDITABLES` (separated by `:`), then run `direnv allow`. `UV_NO_SYNC=1` keeps `uv run` from resetting the
   overlay.
2. `uv run poe deps_local` syncs the lock and installs every listed checkout that is already a dependency of this
   repo as editable (`--no-deps`; foreign packages are never installed).
3. `uv run poe deps_status` shows version, source (local editable / git / PyPI), branch and dirty state of the
   relevant packages. `uv run poe deps_remote` restores the locked remote versions.

A plain `uv sync` (without `UV_NO_SYNC`) also restores the remote versions. The sync arguments can be changed with
`UV_DEPS_SYNC_ARGS`.

## Optional backends

Install `empkins-io[opencv]` for video checks and `empkins-io[psg]` for EDF/PSG loading.
