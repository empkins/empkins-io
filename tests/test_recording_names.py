"""Tests for the deprecated ``*Dataset`` names of the ``*Recording`` classes."""

import importlib
import pickle
import warnings

import pandas as pd
import pytest

_MOCAP = "empkins_io.sensors.motion_capture"
# public package and defining module of each class
RENAMED = [
    ("empkins_io.sensors.empatica", "empkins_io.sensors.empatica.empatica", "Empatica"),
    ("empkins_io.sensors.emrad", "empkins_io.sensors.emrad.emrad", "Emrad"),
    ("empkins_io.sensors.mis", "empkins_io.sensors.mis.mis", "Mis"),
    (f"{_MOCAP}.perception_neuron", f"{_MOCAP}.perception_neuron._perception_neuron", "PerceptionNeuron"),
    (f"{_MOCAP}.xsens", f"{_MOCAP}.xsens._xsens", "XSens"),
    ("empkins_io.sensors.zebris", "empkins_io.sensors.zebris._zebris", "Zebris"),
]
CASES = [(module, f"{sensor}Dataset", f"{sensor}Recording") for *modules, sensor in RENAMED for module in modules]


@pytest.mark.parametrize(("module_name", "old_name", "new_name"), CASES)
class TestRenamedRecordings:
    def test_old_name_is_deprecated_alias(self, module_name, old_name, new_name):
        module = importlib.import_module(module_name)
        with pytest.warns(
            FutureWarning, match=f"`{old_name}` was renamed to `{new_name}`.*removed in version 1.0"
        ) as record:
            old_class = getattr(module, old_name)
        assert old_class is getattr(module, new_name)
        assert old_class.__name__ == new_name
        # the warning points to the calling code
        assert [warning.filename for warning in record] == [__file__]

    def test_from_import(self, module_name, old_name, new_name):
        namespace = {}
        with pytest.warns(FutureWarning, match=new_name):
            exec(f"from {module_name} import {old_name}", namespace)
        assert namespace[old_name] is getattr(importlib.import_module(module_name), new_name)

    def test_new_name_does_not_warn(self, module_name, old_name, new_name):
        namespace = {}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            exec(f"from {module_name} import {new_name}\nfrom {module_name} import *", namespace)
        assert new_name in namespace
        assert old_name not in namespace

    def test_unknown_attribute(self, module_name, old_name, new_name):
        module = importlib.import_module(module_name)
        with pytest.raises(AttributeError, match="has no attribute 'DoesNotExist'"):
            _ = module.DoesNotExist


def test_unpickle_object_saved_with_old_name():
    from empkins_io.sensors.zebris import ZebrisRecording

    # protocol 0 stores the class reference as plain text
    pickled = pickle.dumps(ZebrisRecording({"force": pd.DataFrame({"values": [1.0]})}), protocol=0)
    assert b"ZebrisRecording" in pickled
    with pytest.warns(FutureWarning, match="ZebrisRecording"):
        recording = pickle.loads(pickled.replace(b"ZebrisRecording", b"ZebrisDataset"))
    assert type(recording) is ZebrisRecording


@pytest.mark.parametrize(("method", "deprecated"), [("save_recording", False), ("save_dataset", True)])
def test_empatica_save_recording(monkeypatch, method, deprecated):
    from empkins_io.sensors.empatica import EmpaticaRecording

    stored = {}

    class _Store:
        """Replacement for ``pandas.HDFStore``, which needs the optional package ``tables``."""

        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def put(self, key, value):
            stored[self.path, key] = value

    data = pd.DataFrame({"eda": [0.1, 0.2]})
    monkeypatch.setattr(pd, "HDFStore", _Store)
    monkeypatch.setattr(EmpaticaRecording, "eda", data)
    # skip the constructor, which reads avro files
    recording = object.__new__(EmpaticaRecording)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        getattr(recording, method)("recording.h5", sensors=["eda"])

    assert list(stored) == [("recording.h5", "eda")]
    pd.testing.assert_frame_equal(stored["recording.h5", "eda"], data)
    assert [(w.category, w.filename) for w in record] == ([(FutureWarning, __file__)] if deprecated else [])


def test_empatica_save_recording_writes_hdf5(monkeypatch, tmp_path):
    pytest.importorskip("tables", reason="requires the optional extra `hdf`")
    from empkins_io.sensors.empatica import EmpaticaRecording

    index = pd.date_range("2024-01-01 12:00", periods=3, freq="250ms", tz="Europe/Berlin", name="time")
    data = {
        "eda": pd.DataFrame({"eda": [0.1, 0.2, 0.3]}, index=index),
        "temperature": pd.DataFrame({"temperature": [30.0, 30.5, 31.0]}, index=index),
        "bvp": pd.DataFrame(),
    }
    for sensor, df in data.items():
        monkeypatch.setattr(EmpaticaRecording, sensor, df)
    # skip the constructor, which reads avro files
    recording = object.__new__(EmpaticaRecording)

    path = tmp_path / "recording.h5"
    with pytest.warns(UserWarning, match="There is no bvp data"):
        recording.save_recording(path, sensors=list(data))

    with pd.HDFStore(path, mode="r") as store:
        assert sorted(store.keys()) == ["/eda", "/temperature"]
    for sensor in ("eda", "temperature"):
        pd.testing.assert_frame_equal(pd.read_hdf(path, key=sensor), data[sensor], check_freq=False)
