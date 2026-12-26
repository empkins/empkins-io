"""Regression tests for runtime errors in sensor loaders and processors (synthetic data only)."""

import datetime
import io
import json

import numpy as np
import pandas as pd
import pytest
from biopsykit.signals.ecg import EcgProcessor

from empkins_io.processing.mis import MISProcessor
from empkins_io.processing.motion_capture.bvh import BvhProcessor
from empkins_io.processing.motion_capture.calc import CalcProcessor
from empkins_io.processing.motion_capture.center_mass import CenterOfMassProcessor
from empkins_io.sensors.eo_mbs import load_data
from empkins_io.sensors.motion_capture.motion_capture_formats.bvh import BvhData
from empkins_io.sensors.motion_capture.motion_capture_formats.calc import CalcData
from empkins_io.sensors.motion_capture.motion_capture_formats.center_mass import CenterOfMassData
from empkins_io.sensors.motion_capture.openpose.openpose import get_df_from_json_dir
from empkins_io.sensors.psg import psg


def test_npz_loaded_from_full_path_not_cwd(tmp_path, monkeypatch):
    sensor_dir = tmp_path / "data"
    sensor_dir.mkdir()
    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    values = np.arange(12.0).reshape(2, 3, 2)
    np.savez(sensor_dir / "sensor.npz", data=values)
    monkeypatch.chdir(other_dir)

    result = load_data(sensor_dir / "sensor.npz")

    np.testing.assert_array_equal(result.ch_a, values[:, 1, :].ravel())
    np.testing.assert_array_equal(result.ch_b, values[:, 2, :].ravel())
    np.testing.assert_array_equal(result.index, values[:, 0, :].ravel())


def test_npz_file_handle_is_closed(tmp_path, monkeypatch):
    path = tmp_path / "sensor.npz"
    np.savez(path, data=np.zeros((1, 3, 2)))
    opened = []
    real_load = np.load

    def spy(*args, **kwargs):
        obj = real_load(*args, **kwargs)
        opened.append(obj)
        return obj

    monkeypatch.setattr(np, "load", spy)
    load_data(path)
    assert opened
    assert opened[0].fid is None  # NpzFile.close() releases the file handle


def test_calc_export_accepts_current_pandas():
    obj = CalcData.__new__(CalcData)
    obj.data = pd.DataFrame({"x": [1.0]})
    obj._header_str = "header\n"

    text = io.StringIO()
    obj._write_calc_fp(text)
    assert text.getvalue() == "header\n1.0000 \n"

    binary = io.BytesIO()
    obj._write_calc_fp(binary, encode=True)
    assert binary.getvalue() == b"header\n1.0000 \n"


def test_psg_load_data_folder_uses_path(tmp_path, monkeypatch):
    (tmp_path / "rec.edf").touch()
    calls = []

    def fake_load_data(path, datastreams, timezone):
        calls.append(path)
        return {}, 1.0

    monkeypatch.setattr(psg, "load_data", fake_load_data)
    # str input must work too
    result, fs = psg.load_data_folder(str(tmp_path))

    assert (result, fs) == ({}, 1.0)
    assert calls == [tmp_path / "rec.edf"]


class _FakeRaw:
    ch_names = ("ch1",)
    times = np.arange(4, dtype=float)
    info = {"meas_date": datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc)}

    def copy(self):
        return self

    def pick_channels(self, names):
        return self

    def get_data(self):
        return np.arange(4, dtype=float)[None, :]


def test_psg_load_data_accepts_str_path(tmp_path, monkeypatch):
    path = tmp_path / "rec" / "edf" / "rec.edf"
    seen = []

    def fake_raw(p, timezone=None):
        seen.append(p)
        return _FakeRaw(), 1.0

    monkeypatch.setattr(psg, "load_data_raw", fake_raw)
    with pytest.warns(UserWarning, match="No ground truth"):
        result, fs = psg.load_data(str(path))

    assert fs == 1.0
    assert seen == [path]
    assert result["ch1"]["signal"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert result["sleep_phases"].empty


def _write_openpose_json(path, frame):
    keypoints = [float(frame), 2.0, 0.9] * 25
    path.write_text(json.dumps({"people": [{"pose_keypoints_2d": keypoints}]}))


def test_openpose_empty_dir_raises_value_error(tmp_path):
    with pytest.raises(ValueError, match="No pose detections found"):
        get_df_from_json_dir(tmp_path)


def test_openpose_reads_synthetic_frames(tmp_path):
    for frame in range(2):
        _write_openpose_json(tmp_path / f"clip_{frame:012d}_keypoints.json", frame)
    df = get_df_from_json_dir(tmp_path)
    assert len(df) == 2


def _position_df(columns, n=200):
    t = np.arange(n, dtype=float)
    cols = pd.MultiIndex.from_product(columns, names=["body_part", "channel", "axis"][: len(columns)])
    return pd.DataFrame(np.random.default_rng(0).normal(size=(n, len(cols))).cumsum(axis=0) + t[:, None], columns=cols)


@pytest.mark.parametrize(
    ("data_cls", "processor_cls", "columns"),
    [
        (CalcData, CalcProcessor, [["pelvis"], ["pos"], list("xyz")]),
        (BvhData, BvhProcessor, [["Hips"], ["pos"], list("xyz")]),
    ],
)
def test_filter_position_drift_without_params(data_cls, processor_cls, columns):
    data = data_cls.__new__(data_cls)
    data.data = _position_df(columns)
    data.sampling_rate_hz = 60.0
    processor = processor_cls(data)

    default = processor.filter_position_drift("raw", {})
    result = processor.filter_position_drift("raw", None)

    pd.testing.assert_frame_equal(result.data, default.data)
    assert processor.data_dict["raw"].data.equals(data.data)  # input not modified


def test_center_mass_filter_position_drift_without_params():
    data = CenterOfMassData.__new__(CenterOfMassData)
    data.data = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)).cumsum(axis=0), columns=list("xyz"))
    data.sampling_rate_hz = 60.0
    processor = CenterOfMassProcessor(data)

    pd.testing.assert_frame_equal(
        processor.filter_position_drift("raw", None).data, processor.filter_position_drift("raw", {}).data
    )


def _rpeaks():
    rng = np.random.default_rng(1)
    rr = rng.normal(800, 20, size=60)
    rr[30] = 2500  # clearly physiologically implausible
    peaks = np.cumsum(rr) / 1000.0 * 2000  # samples at 2000 Hz
    return pd.DataFrame(
        {
            "R_Peak_Quality": 1.0,
            "R_Peak_Idx": peaks.astype(int),
            "RR_Interval": np.r_[np.nan, np.diff(peaks) / 2000.0],
            "R_Peak_Outlier": 0.0,
        },
        index=pd.RangeIndex(len(peaks), name="r_peak_id"),
    )


def test_mis_outlier_correction_none_behaves_like_empty_list():
    rpeaks = _rpeaks()
    original = rpeaks.copy()

    result_none = MISProcessor.correct_outlier(rpeaks=rpeaks, outlier_correction=None, sampling_rate=2000)
    result_empty = MISProcessor.correct_outlier(rpeaks=rpeaks, outlier_correction=[], sampling_rate=2000)

    pd.testing.assert_frame_equal(result_none, result_empty)
    pd.testing.assert_frame_equal(rpeaks, original)  # input untouched by MIS
    assert result_none is not rpeaks
    assert result_none["R_Peak_Outlier"].eq(0).all()
    assert result_none["RR_Interval"].notna().all()
    with pytest.warns(FutureWarning):
        _, expected = EcgProcessor.correct_outlier(rpeaks=rpeaks.copy(), outlier_correction=None, sampling_rate=2000)
    pd.testing.assert_frame_equal(result_none, expected)


def test_mis_outlier_correction_does_not_modify_caller_list():
    methods = ["physiological", "correlation", "quality"]
    MISProcessor.correct_outlier(rpeaks=_rpeaks(), outlier_correction=methods, sampling_rate=2000)
    assert methods == ["physiological", "correlation", "quality"]
