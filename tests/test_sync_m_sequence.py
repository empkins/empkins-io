"""Contract tests for the signed-lag handling of ``SyncedDataset.align_and_cut_m_sequence``.

Sign convention (``scipy.signal.correlation_lags``): lag > 0 means the primary recording runs *behind* the secondary
one (the sync pattern appears later in the primary), so the start of the primary is cut. lag < 0 means the secondary
has to be cut at its start.
"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from empkins_io.sync import SyncedDataset
from empkins_io.utils.exceptions import ValidationError

FS = 10


def _m_sequence(n_bits: int = 8, seed: int = 0) -> np.ndarray:
    taps = {7: (7, 6), 8: (8, 6, 5, 4), 9: (9, 5)}[n_bits]
    rng = np.random.default_rng(seed)
    reg = [int(v) for v in rng.integers(0, 2, n_bits)]
    reg[0] = 1
    out = []
    for _ in range(2**n_bits - 1):
        out.append(reg[-1])
        feedback = 0
        for tap in taps:
            feedback ^= reg[tap - 1]
        reg = [feedback, *reg[:-1]]
    return np.asarray(out, dtype=float)


def _recording(offset: int, length: int, pattern: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Build a recording whose sync pattern starts at sample ``offset``; ``value`` holds the true sample number."""
    sync = np.zeros(length)
    sync[offset : offset + len(pattern)] = pattern
    sync = 5.0 * sync + 0.05 * rng.standard_normal(length)  # raw analog sync channel, not binary
    index = pd.Index(np.arange(length) / FS, name="t")
    return pd.DataFrame({"sync": sync, "value": np.arange(length, dtype=float)}, index=index)


def _dataset(offsets: dict[str, int], lengths: dict[str, int]) -> tuple[SyncedDataset, dict[str, pd.DataFrame]]:
    pattern = _m_sequence()
    rng = np.random.default_rng(1)
    obj = SyncedDataset("m-sequence")
    frames = {}
    for name, offset in offsets.items():
        frames[name] = _recording(offset, lengths[name], pattern, rng)
        obj.add_dataset(name, frames[name], "sync", FS)
    return obj, frames


# the sync pattern starts at `offset` samples in each recording; lag(secondary) = offset(primary) - offset(secondary)
@pytest.mark.parametrize(
    ("primary_offset", "secondary_offset", "expected_lag"),
    [(60, 40, 20), (40, 60, -20)],
)
def test_two_streams_known_lag(primary_offset, secondary_offset, expected_lag):
    obj, frames = _dataset(
        {"primary": primary_offset, "secondary": secondary_offset}, {"primary": 600, "secondary": 700}
    )
    obj.align_and_cut_m_sequence("primary")

    assert obj.lags_samples_ == {"primary": 0, "secondary": expected_lag}
    # after alignment the first sync pattern sample sits at the same position in both streams
    start_primary = max(expected_lag, 0)
    start_secondary = max(-expected_lag, 0)
    assert obj.primary_aligned_["value"].iloc[0] == start_primary
    assert obj.secondary_aligned_["value"].iloc[0] == start_secondary
    # no padding, secondary is not cut to the primary length
    assert len(obj.primary_aligned_) == 600 - start_primary
    assert len(obj.secondary_aligned_) == 700 - start_secondary
    # the aligned sync patterns coincide
    pattern_start = min(primary_offset, secondary_offset)
    p = obj.primary_aligned_["sync"].to_numpy()[pattern_start : pattern_start + 255]
    s = obj.secondary_aligned_["sync"].to_numpy()[pattern_start : pattern_start + 255]
    np.testing.assert_allclose(p, s, atol=0.5)
    # inputs are untouched
    pd.testing.assert_frame_equal(obj.primary, frames["primary"])
    pd.testing.assert_frame_equal(obj.secondary, frames["secondary"])


def test_three_streams_share_one_origin():
    # lags relative to primary "a": b = 70 - 40 = +30 (primary behind), c = 70 - 100 = -30
    obj, _ = _dataset({"a": 70, "b": 40, "c": 100}, {"a": 500, "b": 520, "c": 560})
    obj.align_and_cut_m_sequence("a")

    assert obj.lags_samples_ == {"a": 0, "b": 30, "c": -30}
    # origin = max(lags) = 30 -> cut by origin - lag
    assert obj.a_aligned_["value"].iloc[0] == 30
    assert obj.b_aligned_["value"].iloc[0] == 0
    assert obj.c_aligned_["value"].iloc[0] == 60
    assert [len(obj.a_aligned_), len(obj.b_aligned_), len(obj.c_aligned_)] == [470, 520, 500]

    obj.align_and_cut_m_sequence("a", cut_to_shortest=True)
    assert {len(frame) for frame in obj.datasets_aligned.values()} == {470}


def test_sync_channel_stays_raw():
    obj, frames = _dataset({"primary": 60, "secondary": 40}, {"primary": 600, "secondary": 600})
    obj.align_and_cut_m_sequence("primary")
    for name, aligned in (("primary", obj.primary_aligned_), ("secondary", obj.secondary_aligned_)):
        raw = frames[name]["sync"].loc[aligned.index]  # same index values (no reset_time_axis)
        np.testing.assert_array_equal(aligned["sync"].to_numpy(), raw.to_numpy())
        assert len(np.unique(aligned["sync"])) > 2  # not binarized


def test_reset_time_axis_starts_at_primary_origin():
    # lag = +20 -> origin 20: primary is cut by 20 samples, secondary by 0
    obj, frames = _dataset({"primary": 60, "secondary": 40}, {"primary": 600, "secondary": 600})
    obj.align_and_cut_m_sequence("primary", reset_time_axis=True)
    origin = max(obj.lags_samples_.values())
    assert origin == 20
    assert obj.primary_aligned_.index[0] == obj.secondary_aligned_.index[0] == frames["primary"].index[origin]


def test_reset_time_axis_three_streams_with_negative_lag():
    # lags: b = +30, c = -30 -> origin 30; the primary is cut by 30 samples
    obj, frames = _dataset({"a": 70, "b": 40, "c": 100}, {"a": 500, "b": 520, "c": 560})
    obj.align_and_cut_m_sequence("a", reset_time_axis=True)
    origin = max(obj.lags_samples_.values())
    assert origin == 30
    expected = frames["a"].index[origin]
    for aligned in obj.datasets_aligned.values():
        assert aligned.index[0] == expected


def test_old_aligned_results_are_removed_on_failure():
    obj, _ = _dataset({"primary": 60, "secondary": 40}, {"primary": 600, "secondary": 600})
    obj.align_and_cut_m_sequence("primary")
    assert hasattr(obj, "primary_aligned_")
    assert hasattr(obj, "lags_samples_")
    obj.datasets["secondary"]["data"] = obj.datasets["secondary"]["data"].assign(sync=1.0)
    with pytest.raises(ValueError, match="constant"):
        obj.align_and_cut_m_sequence("primary")
    assert not hasattr(obj, "primary_aligned_")
    assert not hasattr(obj, "secondary_aligned_")
    assert not hasattr(obj, "lags_samples_")


def test_unknown_primary_raises():
    obj, _ = _dataset({"primary": 60, "secondary": 40}, {"primary": 600, "secondary": 600})
    with pytest.raises(ValueError, match="Unknown primary"):
        obj.align_and_cut_m_sequence("nope")


def test_no_overlap_raises():
    obj, _ = _dataset({"a": 5, "b": 5}, {"a": 300, "b": 300})
    with (
        patch.object(obj, "_find_sync_cross_correlation", return_value=400),
        pytest.raises(ValueError, match="overlap"),
    ):
        obj.align_and_cut_m_sequence("a")


def test_different_sampling_rates_raise():
    obj = SyncedDataset("m-sequence")
    frame = pd.DataFrame({"sync": np.arange(5.0)}, index=pd.Index(np.arange(5.0), name="t"))
    obj.add_dataset("a", frame, "sync", 10)
    obj.add_dataset("b", frame, "sync", 20)
    with pytest.raises(ValueError, match="sampling rate"):
        obj.align_and_cut_m_sequence("a")


@pytest.mark.parametrize("lag", [-17, -1, 0, 1, 17])
def test_cross_correlation_known_signed_lag(lag):
    """Positive lag: the pattern appears later in primary than in secondary."""
    pattern = _m_sequence(7)
    n = len(pattern) + 100
    secondary = np.zeros(n)
    secondary[50 : 50 + len(pattern)] = pattern
    primary = np.zeros(n)
    primary[50 + lag : 50 + lag + len(pattern)] = pattern
    assert SyncedDataset("m-sequence")._find_sync_cross_correlation(primary, secondary, FS) == lag


@pytest.mark.parametrize("true_lag", [-17, -3, 3, 17])
@pytest.mark.parametrize("samples_per_chip", [1, 4])
def test_cross_correlation_excerpts_of_periodic_stream_with_unequal_lengths(true_lag, samples_per_chip):
    """Excerpts of a periodic m-sequence stream (no zero padding, DC offset) with unequal lengths.

    Mean removal keeps the correlation maximum at the true lag. Without it, the unbalanced 0/1 signal biases the
    maximum towards larger overlaps (22 of 720 cases in a broader sweep failed without, 10 with mean removal).
    """
    base = np.repeat(_m_sequence(8), samples_per_chip)
    stream = np.tile(base, 3)
    start = len(base) // 2
    # the primary excerpt starts `true_lag` samples later in the stream -> pattern appears earlier -> lag = -true_lag
    primary = stream[start + true_lag : start + true_lag + len(base)]
    secondary = stream[start : start + len(base) - 80]
    assert SyncedDataset("m-sequence")._find_sync_cross_correlation(primary, secondary, FS) == -true_lag


def test_datetime_index_is_preserved():
    pattern = _m_sequence()
    rng = np.random.default_rng(3)
    obj = SyncedDataset("m-sequence")
    frames = {}
    for name, offset in (("primary", 60), ("secondary", 40)):
        frame = _recording(offset, 600, pattern, rng)
        frame.index = pd.date_range("2026-01-01 12:00", periods=600, freq="100ms", tz="UTC", name="date")
        frames[name] = frame
        obj.add_dataset(name, frame, "sync", FS)
    obj.align_and_cut_m_sequence("primary")
    assert obj.lags_samples_["secondary"] == 20
    assert isinstance(obj.primary_aligned_.index, pd.DatetimeIndex)
    assert obj.primary_aligned_.index[0] == frames["primary"].index[20]
    assert obj.secondary_aligned_.index[0] == frames["secondary"].index[0]
    obj.align_and_cut_m_sequence("primary", reset_time_axis=True)
    assert obj.secondary_aligned_.index[0] == obj.primary_aligned_.index[0] == frames["primary"].index[20]


def test_resampled_data_is_used_when_all_datasets_are_resampled():
    pattern = _m_sequence()
    rng = np.random.default_rng(4)
    obj = SyncedDataset("m-sequence")
    for name, offset in (("primary", 60), ("secondary", 40)):
        frame = _recording(offset, 600, pattern, rng)
        frame.index = pd.date_range("2026-01-01 12:00", periods=600, freq="100ms", tz="UTC", name="date")
        obj.add_dataset(name, frame, "sync", FS)
    obj.resample_datasets(fs_out=FS, method="static")
    # make the raw and the resampled recordings distinguishable: only the resampled ones carry the pattern
    for item in obj.datasets.values():
        item["data"] = item["data"].assign(sync=np.arange(len(item["data"])) % 2.0)
    obj.align_and_cut_m_sequence("primary")
    assert obj.lags_samples_ == {"primary": 0, "secondary": 20}


@pytest.mark.parametrize(
    ("primary", "secondary", "message"),
    [
        (np.ones(10), np.arange(10.0), "constant"),
        (np.arange(10.0), np.zeros(10), "constant"),
        (np.array([0.0, np.nan, 1.0]), np.arange(3.0), "finite"),
        (np.arange(3.0), np.array([0.0, np.inf, 1.0]), "finite"),
        (np.array([]), np.arange(3.0), "nonempty"),
    ],
)
def test_cross_correlation_invalid_signals(primary, secondary, message):
    with pytest.raises(ValueError, match=message):
        SyncedDataset("m-sequence")._find_sync_cross_correlation(primary, secondary, FS)


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf"), True, "10", None])
def test_add_dataset_rejects_invalid_sampling_rate(rate):
    frame = pd.DataFrame({"sync": np.arange(5.0)}, index=pd.Index(np.arange(5.0), name="t"))
    with pytest.raises(ValidationError, match="sampling rate"):
        SyncedDataset("m-sequence").add_dataset("a", frame, "sync", rate)
