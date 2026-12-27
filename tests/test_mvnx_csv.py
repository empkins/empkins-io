"""Csv export and import of ``MvnxData`` with a synthetic MVNX file."""

import pandas as pd
import pytest

from empkins_io.sensors.motion_capture.motion_capture_formats.mvnx import MvnxData

from ._mvnx import write_mvnx


@pytest.fixture
def mvnx_data(tmp_path):
    path = tmp_path / "recording.mvnx"
    write_mvnx(path, pd.Timestamp("2022-01-01 10:00:00", tz="Europe/Berlin"))
    # building the sensor data currently emits a FutureWarning from pandas
    with pytest.warns(FutureWarning, match="pd.concat"):
        return MvnxData(path, load_sensor_data=True, verbose=False)


@pytest.mark.parametrize("name", ["data", "sensor_data"])
def test_csv_roundtrip(mvnx_data, tmp_path, name):
    expected = getattr(mvnx_data, name).copy()
    path = tmp_path / "export.csv.gz"
    getattr(mvnx_data, f"{name}_to_gzip_csv")(path)
    setattr(mvnx_data, name, None)

    getattr(mvnx_data, f"load_{name}")(path)

    assert getattr(mvnx_data, name).columns.names == ["data_format", "body_part", "channel", "axis"]
    pd.testing.assert_frame_equal(getattr(mvnx_data, name), expected)


def test_load_segment_data_is_removed():
    assert not hasattr(MvnxData, "load_segment_data")
