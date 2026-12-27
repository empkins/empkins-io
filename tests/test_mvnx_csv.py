"""Sensor data and csv export/import of ``MvnxData`` with a synthetic MVNX file."""

import pandas as pd
import pytest

from empkins_io.sensors.motion_capture.motion_capture_formats.mvnx import MvnxData

from ._mvnx import write_mvnx


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")


@pytest.fixture
def mvnx_data(tmp_path):
    path = tmp_path / "recording.mvnx"
    write_mvnx(path, pd.Timestamp("2022-01-01 10:00:00", tz="Europe/Berlin"))
    return MvnxData(path, load_sensor_data=True, verbose=False)


def test_sensor_data_contains_all_channels(mvnx_data):
    first_sample = mvnx_data.sensor_data["mvnx_sensor"]["Pelvis"].iloc[0]
    # position of the channels in the file: free acceleration 7, magnetic field 8, orientation 9
    assert first_sample.to_dict() == {
        **{("acc", axis): 700 + i for i, axis in enumerate("xyz")},
        **{("mag", axis): 800 + i for i, axis in enumerate("xyz")},
        **{("ori", axis): 900 + i for i, axis in enumerate(("q0", "q1", "q2", "q3"))},
    }
    assert len(mvnx_data.sensor_data) == len(mvnx_data.data)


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
