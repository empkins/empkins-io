"""Lossless conversion of emRad SQLite recordings to reader-compatible HDF5 files."""

import contextlib
import os
import sqlite3
import warnings
from pathlib import Path
from struct import error as StructError
from struct import unpack
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from biopsykit.utils._datatype_validation_helper import _assert_file_extension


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


def _remove_if_same(output: Path, stat: os.stat_result) -> None:
    """Delete ``output`` only if it is still the file identified by ``stat``."""
    try:
        if os.path.samestat(stat, os.stat(output)):
            output.unlink()
    except FileNotFoundError:
        pass


def _current_umask() -> int:
    """Return the process umask.

    The umask can only be read by setting it, so it is briefly set to 0 process-wide. This is not thread-safe:
    files created by other threads in that moment get unrestricted permissions.
    """
    mask = os.umask(0)
    os.umask(mask)
    return mask


class EmradParser:
    """Decode a packet containing 32 samples of ten signed little-endian channels."""

    def parse(self, data: bytes) -> np.ndarray:
        """Decode one packet.

        Parameters
        ----------
        data : bytes
            Raw packet of 1280 bytes (320 little-endian signed 32-bit integers).

        Returns
        -------
        :class:`numpy.ndarray`
            Array of shape (32, 10).

        Raises
        ------
        ValueError
            If the packet does not have the expected size or type.

        """
        try:
            return np.asarray(unpack("<320i", data)).reshape(32, 10)
        except (StructError, TypeError) as exc:
            raise ValueError("Invalid emRad packet: expected 1280 bytes") from exc


class EmradFileConverter:
    """Convert each measurement of an emRad ``.db`` file to its own reader-compatible HDF5 file.

    A database with exactly one measurement keeps the historical name ``<stem>.h5``. Databases with several
    measurements produce one ``<stem>_measurement_<id>.h5`` per measurement. Missing sequence IDs become NaN
    samples; malformed packets fail the conversion. Existing outputs are preserved unless ``overwrite=True``.

    Parameters
    ----------
    file_path : str or :class:`pathlib.Path`
        Path to the ``.db`` file, including the file extension.

    Notes
    -----
    Outputs are written to temporary ``.emrad-*.h5`` files next to the destination and published only after all
    measurements were converted successfully.

    """

    def __init__(self, file_path: str | Path):
        self.file_path = file_path

    def convert_db_to_h5(self, *, overwrite: bool = False) -> tuple[Path, ...]:
        """Convert all measurements of the database to HDF5 files.

        Parameters
        ----------
        overwrite : bool, optional
            If ``True``, existing output files are replaced. Default: ``False``.

        Returns
        -------
        tuple of :class:`pathlib.Path`
            Paths of the written files, one per measurement in database order. Empty if the database contains no
            measurements (a warning is emitted in that case).

        Raises
        ------
        FileNotFoundError
            If the input file does not exist.
        FileExistsError
            If an output file exists and ``overwrite`` is ``False``, also if it appears while publishing.
        ValueError
            If a packet is malformed, sequence IDs of a measurement are duplicated, a measurement contains no
            packets, or measurement IDs are not unique.
        biopsykit.utils.exceptions.FileExtensionError
            If the input file does not have the extension ``.db``.

        Notes
        -----
        - Without ``overwrite``, files are published atomically via a hard link. On file systems without hard links
          (exFAT/FAT, some SMB shares) the destination is reserved with ``O_CREAT | O_EXCL`` and then replaced; a
          reader may briefly see an empty (0-byte) file there, and after a hard abort (e.g. power loss) an empty
          file can remain.
        - If publishing fails halfway without ``overwrite``, outputs already published by this call are removed
          again (only if they are still the files this call created).
        - With ``overwrite=True`` there is no rollback: an error in the middle of publishing leaves a partially
          replaced set of files.
        - After ``SIGKILL`` or a crash, temporary ``.emrad-*.h5`` files can be left in the output directory.
        - Output files get the permissions ``0o666`` modified by the current umask.

        """
        path = Path(self.file_path)
        _assert_file_extension(path, ".db")
        if not path.is_file():
            raise FileNotFoundError(path)
        temporary: list[Path] = []
        try:
            # Read-only access cannot accidentally create an empty database.
            with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
                rows = connection.execute("SELECT rowid, * FROM measurements").fetchall()
                if not rows:
                    warnings.warn(f"Database {path} contains no measurements; nothing converted.", stacklevel=2)
                    return ()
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
                mode = 0o666 & ~_current_umask()
                for row, output in zip(rows, outputs, strict=True):
                    measurement_id, comment, sensor_id, start, stop = row[1:6]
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
                    # NamedTemporaryFile creates 0600 files; match what a plain open() would produce.
                    os.chmod(pending, mode)
            # All measurements have been parsed before any output is published.
            published: list[tuple[Path, os.stat_result]] = []
            try:
                for pending, output in zip(temporary, outputs, strict=True):
                    identity = os.stat(pending)
                    _publish(pending, output, overwrite=overwrite)
                    published.append((output, identity))
            except BaseException:
                if not overwrite:
                    for output, identity in published:
                        _remove_if_same(output, identity)
                raise
            return outputs
        finally:
            for pending in temporary:
                pending.unlink(missing_ok=True)
