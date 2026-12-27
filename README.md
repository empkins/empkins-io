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

`pyproject.toml` and `uv.lock` only reference remote sources (PyPI / git). To work against local checkouts of sibling
repositories (for example BioPsyKit), overlay them as editable installs, configured through environment variables
(for example with [direnv](https://direnv.net)):

```bash
cp .envrc.example .envrc   # adapt UV_LOCAL_EDITABLES, then: direnv allow
```

- `UV_NO_SYNC=1` keeps `uv run` from resetting the environment to the lock.
- `UV_LOCAL_EDITABLES` lists checkout paths (separated by `:`; relative paths are relative to the project root). Only
  packages that are already installed are replaced.
- `deps_local` and `deps_remote` refuse to run in a git worktree (`uv sync` could modify the main checkout's
  environment) unless `UV_DEPS_ALLOW_WORKTREE=1` is set.

Tasks (run with `uv run poe <task>`):

- `deps_local`: sync to the lock, then install the checkouts from `UV_LOCAL_EDITABLES` as editables, and show the status.
- `deps_remote`: sync to the lock with all extras and show the status (back to PyPI / git versions).
- `deps_status`: show version, source, git branch/dirty state and requirement check of the relevant packages.

A plain `uv sync` also restores the remote versions but drops the extras of this project (`opencv`, `psg`, `hdf`); use
`poe deps_remote` instead (or `uv sync --locked --all-extras --group dev`). The sync arguments can be overridden with
`UV_DEPS_SYNC_ARGS`, which must still include the group that provides poe and `packaging` (e.g. `--group dev`).

## Migration: `cut_body_video()` removed

`MacroBaseDataset.cut_body_video` (macro_ap03) was removed; empkins-io no longer contains any openvida code. Use the
new property `body_video_cut_times` (the unchanged start/end strings from the body timelog) together with openvida in
your analysis code:

```python
from openvida.data import VideoData
from openvida.media import VideoClipCutter

t_start, t_end = dataset.body_video_cut_times
video = VideoData.from_file_path(dataset.body_video_path)
clip = VideoClipCutter(start_time=t_start, end_time=t_end).transform(video).output_
```

## Optional backends

Install `empkins-io[opencv]` for video checks, `empkins-io[psg]` for EDF/PSG loading, and
`empkins-io[hdf]` for reading and writing pandas HDF5 files (`EmpaticaRecording.save_recording`, RadarCardia datasets).
