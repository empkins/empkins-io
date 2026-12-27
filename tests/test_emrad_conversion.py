import os
import sqlite3
import stat
import struct
from pathlib import Path

import h5py
import numpy as np
import pytest

from empkins_io.sensors.emrad import EmradRecording, EmradFileConverter


def database(path, measurements=1, corrupt=False):
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE measurements (id INTEGER, comment TEXT, sensor_id INTEGER, start INTEGER, stop INTEGER)"
        )
        connection.execute(
            "CREATE TABLE packets (sensor_id INTEGER, timestamp INTEGER, sequence_id INTEGER, data BLOB)"
        )
        for sensor in range(1, measurements + 1):
            connection.execute("INSERT INTO measurements VALUES (?, 'test', ?, 0, 10)", (sensor, sensor))
            for seq in (0, 2):
                packet = b"bad" if corrupt else struct.pack("<320i", *([sensor] * 320))
                connection.execute("INSERT INTO packets VALUES (?, 5, ?, ?)", (sensor, seq, packet))


@pytest.mark.parametrize("count", [1, 2])
def test_all_measurements_survive_and_reader_accepts_files(tmp_path, count):
    path = tmp_path / "sensor.db"
    database(path, count)
    outputs = EmradFileConverter(str(path)).convert_db_to_h5()
    assert len(outputs) == count
    for sensor, output in enumerate(outputs, 1):
        with h5py.File(output) as hf:
            assert hf["Radar"].attrs["measurement_id"] == sensor
            np.testing.assert_array_equal(hf["Radar/rad1"][:32], sensor)
            assert np.isnan(hf["Radar/rad1"][32:64]).all()
        assert len(EmradRecording.from_hd5_file(output).radar_data["rad1"]) == 96
    with pytest.raises(FileExistsError):
        EmradFileConverter(str(path)).convert_db_to_h5()


def test_corrupt_packets_leave_no_outputs(tmp_path):
    path = tmp_path / "sensor.db"
    database(path, corrupt=True)
    with pytest.raises(ValueError, match="packet"):
        EmradFileConverter(str(path)).convert_db_to_h5()
    assert not list(tmp_path.glob("*.h5"))
    assert not list(tmp_path.glob(".emrad-*"))


def test_overwrite_replaces_existing_output(tmp_path):
    path = tmp_path / "sensor.db"
    database(path)
    (output,) = EmradFileConverter(str(path)).convert_db_to_h5()
    output.write_bytes(b"stale")
    with pytest.raises(FileExistsError):
        EmradFileConverter(str(path)).convert_db_to_h5()
    assert output.read_bytes() == b"stale"
    assert EmradFileConverter(str(path)).convert_db_to_h5(overwrite=True) == (output,)
    assert len(EmradRecording.from_hd5_file(output).radar_data["rad1"]) == 96


def test_single_measurement_keeps_historical_name_and_multi_uses_ids(tmp_path):
    single, multi = tmp_path / "a.db", tmp_path / "b.db"
    database(single, 1)
    database(multi, 2)
    assert EmradFileConverter(single).convert_db_to_h5() == (tmp_path / "a.h5",)
    assert EmradFileConverter(multi).convert_db_to_h5() == (
        tmp_path / "b_measurement_1.h5",
        tmp_path / "b_measurement_2.h5",
    )


def test_duplicate_sequence_ids_raise(tmp_path):
    path = tmp_path / "sensor.db"
    database(path)
    with sqlite3.connect(path) as connection:
        connection.execute("INSERT INTO packets VALUES (1, 5, 0, ?)", (struct.pack("<320i", *([1] * 320)),))
    with pytest.raises(ValueError, match="Duplicate"):
        EmradFileConverter(str(path)).convert_db_to_h5()
    assert not list(tmp_path.glob("*.h5"))


def test_missing_input_does_not_create_database(tmp_path):
    with pytest.raises(FileNotFoundError):
        EmradFileConverter(str(tmp_path / "nope.db")).convert_db_to_h5()
    assert not list(tmp_path.iterdir())


@pytest.fixture
def no_hardlinks(monkeypatch):
    def link(*args, **kwargs):
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", link)


@pytest.mark.usefixtures("no_hardlinks")
def test_fallback_without_hardlinks(tmp_path):
    path = tmp_path / "sensor.db"
    database(path, 2)
    outputs = EmradFileConverter(str(path)).convert_db_to_h5()
    assert len(outputs) == 2
    for output in outputs:
        assert len(EmradRecording.from_hd5_file(output).radar_data["rad1"]) == 96
    assert not list(tmp_path.glob(".emrad-*"))
    # overwrite=False stays no-clobber with the fallback
    before = outputs[0].read_bytes()
    with pytest.raises(FileExistsError):
        EmradFileConverter(str(path)).convert_db_to_h5()
    assert outputs[0].read_bytes() == before


@pytest.mark.usefixtures("no_hardlinks")
def test_fallback_is_race_free(tmp_path, monkeypatch):
    """A file appearing between the pre-check and publication must not be clobbered."""
    path = tmp_path / "sensor.db"
    database(path)
    target = tmp_path / "sensor.h5"
    real_open = os.open

    def racing_open(file, flags, *args, **kwargs):
        if Path(file) == target:
            target.write_bytes(b"other writer")
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", racing_open)
    with pytest.raises(FileExistsError):
        EmradFileConverter(str(path)).convert_db_to_h5()
    assert target.read_bytes() == b"other writer"
    assert not list(tmp_path.glob(".emrad-*"))


@pytest.mark.parametrize("gap", [False, True])
def test_single_measurement_matches_legacy_output(tmp_path, gap):
    """Datasets must equal what the old converter produced (int without gaps, float with NaN gaps)."""
    path = tmp_path / "sensor.db"
    rng = np.random.default_rng(0)
    seqs = (0, 1, 3) if gap else (0, 1, 2)
    payloads = {s: rng.integers(-1000, 1000, 320).astype("<i4") for s in seqs}
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE measurements (id INTEGER, comment TEXT, sensor_id INTEGER, start INTEGER, stop INTEGER)"
        )
        connection.execute(
            "CREATE TABLE packets (sensor_id INTEGER, timestamp INTEGER, sequence_id INTEGER, data BLOB)"
        )
        connection.execute("INSERT INTO measurements VALUES (7, 'c', 3, 0, 10)")
        for s, values in payloads.items():
            connection.execute("INSERT INTO packets VALUES (3, 5, ?, ?)", (s, values.tobytes()))

    # legacy algorithm (pre-change implementation)
    legacy = []
    for i in range(min(seqs), max(seqs) + 1):
        legacy.append(np.reshape(payloads[i], (32, 10)) if i in payloads else np.full((32, 10), np.nan))
    legacy = np.concatenate(legacy)

    (output,) = EmradFileConverter(str(path)).convert_db_to_h5()
    with h5py.File(output) as hf:
        for name, cols in zip(
            ("rad1", "rad2", "rad3", "rad4"), ([0, 1, 8, 9], [2, 3, 8, 9], [4, 5, 8, 9], [6, 7, 8, 9])
        ):
            np.testing.assert_array_equal(hf["Radar"][name][:], legacy[:, cols])
            assert hf["Radar"][name].dtype == (np.float64 if gap else np.int64)
        assert hf["Radar"].attrs["measurement_id"] == 7
        assert hf["Radar"].attrs["sensor_id"] == 3


def test_output_permissions_follow_umask(tmp_path):
    path = tmp_path / "sensor.db"
    database(path)
    old = os.umask(0o022)
    try:
        (output,) = EmradFileConverter(path).convert_db_to_h5()
    finally:
        os.umask(old)
    assert stat.S_IMODE(output.stat().st_mode) == 0o666 & ~0o022


def test_wrong_extension_raises_file_extension_error(tmp_path):
    from biopsykit.utils.exceptions import FileExtensionError

    with pytest.raises(FileExtensionError):
        EmradFileConverter(tmp_path / "sensor.txt").convert_db_to_h5()


def test_database_without_measurements_warns_and_returns_empty(tmp_path):
    path = tmp_path / "sensor.db"
    database(path, 0)
    with pytest.warns(UserWarning, match="no measurements"):
        assert EmradFileConverter(path).convert_db_to_h5() == ()
    assert not list(tmp_path.glob("*.h5"))


def test_measurement_without_packets_raises(tmp_path):
    path = tmp_path / "sensor.db"
    database(path)
    with sqlite3.connect(path) as connection:
        connection.execute("DELETE FROM packets")
    with pytest.raises(ValueError, match="no packets"):
        EmradFileConverter(path).convert_db_to_h5()


def test_extra_measurement_columns_are_tolerated(tmp_path):
    path = tmp_path / "sensor.db"
    database(path)
    with sqlite3.connect(path) as connection:
        connection.execute("ALTER TABLE measurements ADD COLUMN extra TEXT")
    (output,) = EmradFileConverter(path).convert_db_to_h5()
    assert output.exists()


def _race_on_second_output(monkeypatch, tmp_path, *, hardlinks):
    """Make a foreign ``_2.h5`` appear exactly when the second output is published."""
    foreign = tmp_path / "sensor_measurement_2.h5"
    real_link, real_open = os.link, os.open

    def create_foreign():
        foreign.write_bytes(b"foreign")

    def link(src, dst, *args, **kwargs):
        if Path(dst) == foreign:
            create_foreign()
        if not hardlinks:
            raise OSError(1, "Operation not permitted")
        return real_link(src, dst, *args, **kwargs)

    def open_(file, flags, *args, **kwargs):
        if Path(file) == foreign and not foreign.exists():
            create_foreign()
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(os, "open", open_)
    return foreign


@pytest.mark.parametrize("hardlinks", [True, False])
def test_failed_publish_rolls_back_earlier_outputs(tmp_path, monkeypatch, hardlinks):
    path = tmp_path / "sensor.db"
    database(path, 2)
    foreign = _race_on_second_output(monkeypatch, tmp_path, hardlinks=hardlinks)
    with pytest.raises(FileExistsError):
        EmradFileConverter(path).convert_db_to_h5()
    assert not (tmp_path / "sensor_measurement_1.h5").exists()
    assert foreign.read_bytes() == b"foreign"
    assert not list(tmp_path.glob(".emrad-*"))


def test_rollback_keeps_files_replaced_by_someone_else(tmp_path, monkeypatch):
    path = tmp_path / "sensor.db"
    database(path, 2)
    first = tmp_path / "sensor_measurement_1.h5"
    foreign = tmp_path / "sensor_measurement_2.h5"
    real_link = os.link

    def link(src, dst, *args, **kwargs):
        if Path(dst) == foreign:
            # Both inodes must exist at the same time, otherwise the file system may reuse the freed inode.
            (tmp_path / "other").write_bytes(b"someone else")
            os.replace(tmp_path / "other", first)
            foreign.write_bytes(b"foreign")
        return real_link(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "link", link)
    with pytest.raises(FileExistsError):
        EmradFileConverter(path).convert_db_to_h5()
    assert first.read_bytes() == b"someone else"
    assert not list(tmp_path.glob(".emrad-*"))


def test_overwrite_has_no_rollback(tmp_path, monkeypatch):
    path = tmp_path / "sensor.db"
    database(path, 2)
    first = tmp_path / "sensor_measurement_1.h5"
    second = tmp_path / "sensor_measurement_2.h5"
    first.write_bytes(b"old1")
    second.write_bytes(b"old2")
    real_replace = os.replace

    def replace(src, dst, *args, **kwargs):
        if Path(dst) == second:
            raise OSError("disk full")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError, match="disk full"):
        EmradFileConverter(path).convert_db_to_h5(overwrite=True)
    assert first.read_bytes() != b"old1"  # already replaced, stays replaced
    assert second.read_bytes() == b"old2"
    assert not list(tmp_path.glob(".emrad-*"))
