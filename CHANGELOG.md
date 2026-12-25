# Changelog

All notable changes to `empkins-io` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

> Entries reference open pull requests; an entry applies once its PR is merged.

### Changed results

⚠️ These entries change numerical results. Recompute affected outputs.

- **Calc quaternions:** `CalcProcessor.filter_rotation_drift` used the Euler sequence `xyz` instead of `yxz` and wrote scrambled quaternion components, even without a filter. The column order of `rot_drift_data` is unchanged (scipy `x,y,z,w`), only the labels change (before: `w,x,y,z`), so label-based access to `"w"` returns a different component. Only the `quat` channels of processed/filtered Calc data change; pos/vel/acc/ang_vel and the BVH pipeline are unchanged. Recompute downstream analyses that use filtered Calc quaternions. Example (synthetic random walk, 600 frames): rotation error vs. input without filter median 156.6° / max 180° before, 0° / 0° after. ([#25](https://github.com/empkins/empkins-io/pull/25))
- **M-sequence synchronization:** `SyncedDataset.align_and_cut_m_sequence` now cuts each recording by `max(lags) - lag` samples. Negative lags were silently ignored before. Example (synthetic data, lag -500): first true sample of primary/secondary after the cut was 0/0 before, 0/500 after; with three streams (lags -300, +400) 400/400/0 before, 400/700/0 after. Aligned outputs also differ in sync channel, padding and length (see *Changed*). Cached RadarCardia synchronization outputs (`biopac/processed/biopac_data_{pid}.h5`, `emrad/processed/emrad_data_{pid}.h5`, `data_per_location/{loc}/{biopac,emrad}_data_{pid}.h5`) must be recomputed with `trigger_extraction=True`; otherwise the old files stay in use. D03 micro_prestudy is not affected (it uses `signal_alignment`). ([#20](https://github.com/empkins/empkins-io/pull/20))
- **emRad multi-measurement databases:** the converter used to write only the last measurement to `<stem>.h5`; all measurements are now kept (see *Changed*). Recompute conversions of databases with more than one measurement; because existing outputs now raise `FileExistsError`, pass `overwrite=True` when converting into a directory that already contains old outputs. A stale `<stem>.h5` from the old converter is not removed and may remain next to the new files. ([#22](https://github.com/empkins/empkins-io/pull/22))
- **`phase_align`:** returned wrong offsets for positive lags (e.g. signal delayed by 3 samples, `upsample_rate=10`: 12 instead of -3); the sign convention is unchanged. It now raises `ValueError` for constant or NaN signals (before: silently `0.0`), so pipelines such as D03 micro_prestudy `preprocess_hr_data` with NaN gaps may be affected. Sub-sample accuracy: about 0.1 samples of bias for short, stationary periodic windows; integer lags and the sign are not affected. ([#24](https://github.com/empkins/empkins-io/pull/24))
- **`cut_data_to_overlap` default:** `cut_data_to_overlap` now compares absolute timestamps by default (before: time of day only); recordings on different days or across midnight give different overlaps. Pass `ignore_date=True` for the old behavior (see *Changed*). ([#24](https://github.com/empkins/empkins-io/pull/24))
- **`cut_data_to_overlap(ignore_date=True)`:** the old path converted indices to Europe/Berlin first, giving empty or wrong results for other timezones (e.g. UTC/UTC: 0 rows before, correct overlap now) and raising on DST transitions for naive indices. Results for Europe/Berlin/CET data are unchanged. ([#24](https://github.com/empkins/empkins-io/pull/24))
- **`upsample`:** the output grid and length change (e.g. 5 samples at 1 Hz, rate 10: 31 samples from 1.0 before, 41 samples from 0.0 now); `upsample_rate` is now per sample (see *Changed*). ([#24](https://github.com/empkins/empkins-io/pull/24))

### Fixed

- Runtime errors in sensor/IO code: `eo_mbs` loads npz files from the full path (not the current working directory) inside a context manager; `CalcData` export uses the pandas-2 `lineterminator` argument; PSG folder loading builds paths with `Path` and PSG `load_data` accepts `str` paths; openpose raises `ValueError` if no pose detections are found; Calc/CenterOfMass processors accept `filter_params=None`. ([#19](https://github.com/empkins/empkins-io/pull/19))
- `SyncedDataset.align_and_cut_m_sequence` raises `ValueError` for constant or non-finite sync signals; `add_dataset` rejects NaN, infinite and boolean sampling rates. ([#20](https://github.com/empkins/empkins-io/pull/20))
- emRad converter: SQLite is opened read-only; `EmradDataset.from_hd5_file` closes the file. ([#22](https://github.com/empkins/empkins-io/pull/22))
- VRSR cached ECG data is returned as a copy, so callers can no longer corrupt the cache; `np.float` and `DataFrame.append` usages removed. ([#23](https://github.com/empkins/empkins-io/pull/23))
- `micro_gapvii._load_timelog_video` raises `NotImplementedError` instead of causing an `ImportError`. ([#23](https://github.com/empkins/empkins-io/pull/23))
- `signal_align` shifts DataFrames along the time axis only and returns a Series for Series input. ([#24](https://github.com/empkins/empkins-io/pull/24))
- `rotate_quat_hierarchical` returns correctly labeled data in the input column layout and works with `columns=None`. ([#25](https://github.com/empkins/empkins-io/pull/25))

### Changed

- `MISProcessor.correct_outlier(outlier_correction=None)` now means "no methods" (the `R_Peak_Outlier` column and interpolation are kept) and no longer mutates the caller's list. ([#19](https://github.com/empkins/empkins-io/pull/19))
- `align_and_cut_m_sequence` keeps the sync channel raw (before: binarized), no longer pads the end of shorter recordings or truncates secondary recordings to the primary length, and works on copies; it drops stale `*_aligned_` results and exposes `lags_samples_`. ([#20](https://github.com/empkins/empkins-io/pull/20))
- emRad converter returns a tuple of `Path`s (before: `None`): `<stem>_measurement_<id>.h5` per measurement if there is more than one, else `<stem>.h5` (empty tuple plus a warning for a database without measurements). Existing outputs raise `FileExistsError` unless `overwrite=True` (before: silently overwritten). Also raises `ValueError` on corrupt packets, duplicate sequence IDs or measurements without packets. Files are published atomically (hardlink, with an `O_EXCL`/`os.replace` fallback); on failure already published files are rolled back unless `overwrite=True`. Outputs get mode `0666 & ~umask`. ([#22](https://github.com/empkins/empkins-io/pull/22))
- `data_to_exclude` is a read-only property in the macro_ap01, macro_ap03, D07 pilot and D07 main study datasets, so exclusions follow `set_params`/`clone`. **Migration:** after changing e.g. `exclude_missing`, use `set_params(subset_index=None)` or a new instance to rebuild the cached index. ([#23](https://github.com/empkins/empkins-io/pull/23))
- `extract_opendbm_data` gains `overwrite: bool = False`: it raises `FileExistsError` instead of deleting an existing extraction. It requires exactly one top-level archive entry equal to the target directory name, rejects links (fallback path) and path traversal, raising `tarfile.TarError`, and restores the previous extraction on failure. ([#23](https://github.com/empkins/empkins-io/pull/23))
- `cut_data_to_overlap` has a new parameter `ignore_date=True`, which compares only the time of day in the timezone of `reference` (`target` is converted if both are tz-aware). Raises `ValueError` if only one index is timezone-aware. **Migration:** callers that relied on the time-of-day comparison must pass `ignore_date=True` (see *Changed results*). ([#24](https://github.com/empkins/empkins-io/pull/24))
- `upsample` accepts jittered timestamps (only finiteness and strict monotonicity are checked). The grid starts at the first index value, the factor applies per input interval (`(n-1)*rate+1` samples), no extrapolation. `upsample_rate` is now per sample, not per index unit, and accepts integral reals (`100.0`, `np.int64`) but rejects `bool` and non-integral values. **Migration:** divide any per-index-unit rate by the sample spacing. ([#24](https://github.com/empkins/empkins-io/pull/24))
- `phase_align` now uses `np.interp` and scipy `correlate`/`correlation_lags`; the offset is in samples. Float `roi` is still accepted. ([#24](https://github.com/empkins/empkins-io/pull/24))
- `euler_to_quat` labels its columns `x,y,z,w` (scipy order; before: `w,x,y,z`). `quat_to_euler`/`rotate_quat` sort inputs by axis label; quaternions without `x,y,z,w` labels (e.g. MVNX `q0..q3`) raise `ValueError`. ([#25](https://github.com/empkins/empkins-io/pull/25))
- `quat_to_euler` keeps the order of `seq` for its output columns instead of sorting them alphabetically (positional access to the output columns changes). ([#25](https://github.com/empkins/empkins-io/pull/25))
- `rotate_quat` returns a `DataFrame` in the column layout of its input (before: `ndarray` in scipy `x,y,z,w` order). **Migration:** use `.to_numpy()` and select columns by label. ([#25](https://github.com/empkins/empkins-io/pull/25))
- `CalcProcessor.filter_rotation_drift`: the quaternion columns of `rot_drift_data` are labeled `x,y,z,w` (see *Changed results*). **Migration:** access `rot_drift_data` columns by their new labels; code that used `"w"` for the first column must be updated. ([#25](https://github.com/empkins/empkins-io/pull/25))
- `euler_to_quat` and `euler_to_quat_hierarchical` validate the Euler column labels against `seq` and raise `ValueError` on a different order or non-x/y/z labels (before: used by position). Sequences with a repeated axis (e.g. `"zxz"`) are still used by position; columns are never reordered. Whether the BVH sequence is intrinsic or extrinsic is still open ([#21](https://github.com/empkins/empkins-io/issues/21)), so this may change again. **Migration:** callers passing BVH `y,x,z` columns with the default `seq="xyz"` must pass `seq="yxz"` and drop any positional renaming of the result. ([#25](https://github.com/empkins/empkins-io/pull/25))

### Removed

- `construct` dependency (its star import shadowed `pathlib.Path`). **Migration:** run a normal environment sync after updating. ([#22](https://github.com/empkins/empkins-io/pull/22))

[Unreleased]: https://github.com/empkins/empkins-io/compare/v0.1.1...HEAD
