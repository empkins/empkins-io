"""Lossless conversion of emRad SQLite recordings to reader-compatible HDF5 files."""

import os
import sqlite3
from pathlib import Path
from struct import error as StructError, unpack
from tempfile import NamedTemporaryFile

import h5py
import numpy as np


def _publish(pending: Path, output: Path, *, overwrite: bool) -> None:
    """Move ``pending`` to ``output``; without ``overwrite`` never replace an existing file.

    No-clobber publication uses a hard link, which is atomic. On file systems without hard links (e.g. exFAT/FAT,
    some SMB shares) the destination is instead reserved with ``O_CREAT | O_EXCL`` and then replaced via
    ``os.replace``. Concurrent writers still cannot clobber each other, but a reader may briefly see the empty
    reserved file.
    """
    if overwrite:
        os.replace(pending, output)
        return
    try:
        os.link(pending, output)
    except FileExistsError:
        raise
    except OSError:
        fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # raises FileExistsError if it exists
        os.close(fd)
        try:
            os.replace(pending, output)
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    else:
        pending.unlink()


class EmradParser:
    """Decode a packet containing 32 samples of ten signed little-endian channels."""

    def parse(self, data):
        try:
            return np.asarray(unpack("<320i", data)).reshape(32, 10)
        except (StructError, TypeError) as exc:
            raise ValueError("Invalid emRad packet: expected 1280 bytes") from exc


class EmradFileConverter:
    """Convert each measurement to its own atomic, reader-compatible file.

    A database with one measurement keeps the historical ``<stem>.h5`` name.
    Multiple measurements produce ``<stem>_measurement_<id>.h5`` files. Existing
    outputs are preserved unless ``overwrite=True`` is explicitly supplied.
    Missing sequence IDs become NaN samples; malformed packets fail conversion.
    """

    def __init__(self, file_path: str):
        self.file_path = file_path

    def convert_db_to_h5(self, *, overwrite: bool = False) -> tuple[Path, ...]:
        path = Path(self.file_path)
        if path.suffix.lower() != ".db":
            raise ValueError("Input must be a .db file")
        if not path.is_file():
            raise FileNotFoundError(path)
        temporary = []
        try:
            # Read-only access cannot accidentally create an empty database.
            with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
                rows = connection.execute("SELECT rowid, * FROM measurements").fetchall()
                if not rows:
                    raise ValueError("Database contains no measurements")
                outputs = tuple(
                    path.with_suffix(".h5")
                    if len(rows) == 1
                    else path.with_name(f"{path.stem}_measurement_{int(row[1])}.h5")
                    for row in rows
                )
                if len(set(outputs)) != len(outputs):
                    raise ValueError("Measurement IDs must be unique")
                for output in outputs:
                    if output.exists() and not overwrite:
                        raise FileExistsError(output)
                for row, output in zip(rows, outputs, strict=True):
                    _, measurement_id, comment, sensor_id, start, stop = row
                    packets = connection.execute(
                        "SELECT sequence_id, data FROM packets WHERE sensor_id = ? AND timestamp BETWEEN ? AND ?",
                        (int(sensor_id), start, stop),
                    ).fetchall()
                    if not packets:
                        raise ValueError(f"Measurement {measurement_id} contains no packets")
                    by_id = dict(packets)
                    if len(by_id) != len(packets):
                        raise ValueError(f"Duplicate packet sequence IDs in measurement {measurement_id}")
                    parser = EmradParser()
                    series = np.concatenate(
                        [
                            parser.parse(by_id[i]) if i in by_id else np.full((32, 10), np.nan)
                            for i in range(min(by_id), max(by_id) + 1)
                        ]
                    )
                    with NamedTemporaryFile(dir=output.parent, prefix=".emrad-", suffix=".h5", delete=False) as handle:
                        pending = Path(handle.name)
                    temporary.append(pending)
                    with h5py.File(pending, "w") as hf:
                        group = hf.create_group("Radar")
                        for key, value in {
                            "measurement_id": measurement_id,
                            "comment": comment or "",
                            "sensor_id": int(sensor_id),
                            "start": start,
                            "stop": stop,
                        }.items():
                            group.attrs[key] = value
                        for node, indices in enumerate(([0, 1, 8, 9], [2, 3, 8, 9], [4, 5, 8, 9], [6, 7, 8, 9]), 1):
                            group.create_dataset(f"rad{node}", data=series[:, indices])
            # All measurements have been parsed before any output is published.
            published = []
            try:
                for pending, output in zip(temporary, outputs, strict=True):
                    _publish(pending, output, overwrite=overwrite)
                    published.append(output)
            except BaseException:
                if not overwrite:
                    for output in published:
                        output.unlink(missing_ok=True)
                raise
            return outputs
        finally:
            for pending in temporary:
                pending.unlink(missing_ok=True)
