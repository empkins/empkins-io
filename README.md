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
The supported BioPsyKit 0.13 series retains the legacy processor/validation APIs used here;
a later BioPsyKit version requires a separate compatibility check.

## Optional backends

Install `empkins-io[opencv]` for video checks and `empkins-io[psg]` for EDF/PSG loading.
