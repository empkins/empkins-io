import numpy as np
import pandas as pd
import pytest

from empkins_io.sensors.utils import cut_data_to_overlap
from empkins_io.signal_alignment import phase_align, signal_align, upsample


def test_overlap_respects_dates_and_midnight():
    first = pd.DataFrame({"x": [1, 2, 3]}, index=pd.date_range("2026-01-01 23:59:59", periods=3, freq="s", tz="UTC"))
    second = pd.DataFrame({"x": [4, 5]}, index=pd.date_range("2026-01-02", periods=2, freq="s", tz="UTC"))
    a, b = cut_data_to_overlap(first, second)
    assert len(a) == len(b) == 2
    assert a.index[0] == b.index[0] == pd.Timestamp("2026-01-02", tz="UTC")


def test_overlap_different_days_is_empty_by_default():
    first = pd.DataFrame({"x": [1, 2, 3]}, index=pd.date_range("2026-01-01 10:00", periods=3, freq="s", tz="UTC"))
    second = first.set_axis(first.index + pd.Timedelta(days=1))
    a, b = cut_data_to_overlap(first, second)
    assert a.empty and b.empty
    assert list(a.columns) == ["x"]


def test_overlap_ignore_date_compares_time_of_day_only():
    first = pd.DataFrame({"x": [1, 2, 3, 4]}, index=pd.date_range("2026-01-01 10:00:00", periods=4, freq="s"))
    second = pd.DataFrame({"y": [1, 2, 3, 4]}, index=pd.date_range("2030-05-05 10:00:02", periods=4, freq="s"))
    a, b = cut_data_to_overlap(first, second, ignore_date=True)
    assert list(a.index.time.astype(str)) == ["10:00:02", "10:00:03"]
    assert list(b.index.time.astype(str)) == ["10:00:02", "10:00:03"]
    a, b = cut_data_to_overlap(first, second)
    assert a.empty and b.empty


def test_overlap_ignore_date_no_time_overlap_is_empty():
    first = pd.DataFrame({"x": [1, 2]}, index=pd.date_range("2026-01-01 10:00", periods=2, freq="s"))
    second = pd.DataFrame({"x": [1, 2]}, index=pd.date_range("2026-01-02 11:00", periods=2, freq="s"))
    a, b = cut_data_to_overlap(first, second, ignore_date=True)
    assert a.empty and b.empty


@pytest.mark.parametrize("ignore_date", [False, True])
def test_overlap_mixed_timezone_awareness_raises(ignore_date):
    first = pd.DataFrame({"x": [1, 2]}, index=pd.date_range("2026-01-01", periods=2, freq="s", tz="UTC"))
    second = pd.DataFrame({"x": [1, 2]}, index=pd.date_range("2026-01-01", periods=2, freq="s"))
    with pytest.raises(ValueError, match="timezone"):
        cut_data_to_overlap(first, second, ignore_date=ignore_date)


@pytest.mark.parametrize("datetime", [False, True])
def test_upsampling_retains_time_origin_and_support(datetime):
    index = (
        pd.date_range("2026-01-01", periods=4, freq="100ms", tz="UTC")
        if datetime
        else pd.Index([5.0, 5.1, 5.2, 5.3], name="t")
    )
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [0.0, 2.0, 4.0, 6.0]}, index=index)
    out = upsample(data, 10, "linear")
    assert len(out) == 31
    assert out.index[0] == data.index[0] and out.index[-1] == data.index[-1]
    np.testing.assert_allclose(out.iloc[::10], data)
    # no extrapolation: values stay within the range of the input
    assert out["x"].min() >= 0.0 and out["x"].max() <= 3.0


def test_upsampling_factor_is_per_input_interval():
    data = pd.Series([0.0, 1.0, 2.0], index=pd.Index([0.0, 0.5, 1.0]), name="s")
    out = upsample(data, 4, "linear")
    assert len(out) == 9
    np.testing.assert_allclose(out.index, np.linspace(0, 1, 9))
    np.testing.assert_allclose(out["s"], np.linspace(0, 2, 9))


@pytest.mark.parametrize("delay", [-3, 3])
def test_phase_alignment_returns_sample_offsets(delay):
    reference = np.zeros(64)
    reference[[15, 22, 37]] = [1.0, 3.0, 2.0]
    target = np.roll(reference, delay)
    assert phase_align(reference, target, upsample_rate=1) == -delay
    assert phase_align(reference, target, upsample_rate=10) == -delay
    _, aligned, offset = signal_align(reference, pd.Series(target, name="signal"), upsample_rate=1)
    assert offset == -delay
    assert isinstance(aligned, pd.Series)
    assert aligned.name == "signal"
    np.testing.assert_allclose(aligned, reference, atol=1e-12)


def test_signal_align_dataframe_shifts_only_along_time():
    reference = np.zeros(64)
    reference[[15, 22, 37]] = [1.0, 3.0, 2.0]
    target = pd.DataFrame({"a": np.roll(reference, 3), "b": np.roll(reference, 3) * 2})
    _, aligned, offset = signal_align(reference, target["a"].to_frame(), upsample_rate=1)
    assert offset == -3
    np.testing.assert_allclose(aligned["a"], reference, atol=1e-12)
    # columns must not be shifted into each other
    shifted = signal_align(reference, target, align_func=lambda r, t, **kw: -3)[1]
    np.testing.assert_allclose(shifted["b"], reference * 2, atol=1e-12)
    np.testing.assert_allclose(shifted["a"], reference, atol=1e-12)


def test_phase_align_accepts_float_roi():
    reference = np.zeros(64)
    reference[[15, 22, 37]] = [1.0, 3.0, 2.0]
    target = np.roll(reference, 3)
    assert phase_align(reference, target, roi=(0.0, 64.0), upsample_rate=1) == -3
