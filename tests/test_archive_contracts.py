import io
import tarfile
from unittest.mock import patch

import pandas as pd
import pytest

from empkins_io.datasets.d03.macro_prestudy.helper import extract_opendbm_data


def test_archive_cannot_write_outside_destination(tmp_path):
    archive = tmp_path / "input.tar.gz"
    target = tmp_path / "destination" / "OpenDBM"
    with tarfile.open(archive, "w:gz") as handle:
        info = tarfile.TarInfo("../escaped.txt")
        info.size = 4
        handle.addfile(info, io.BytesIO(b"data"))
    with (
        patch("empkins_io.datasets.d03.macro_prestudy.helper.build_opendbm_tarfile_path", return_value=archive),
        patch("empkins_io.datasets.d03.macro_prestudy.helper.build_opendbm_extracted_tar_path", return_value=target),
    ):
        with pytest.raises(tarfile.TarError):
            extract_opendbm_data(tmp_path, "001", "condition")
    assert not (tmp_path / "escaped.txt").exists()


def test_existing_extraction_is_not_deleted(tmp_path):
    target = tmp_path / "OpenDBM"
    target.mkdir()
    marker = target / "keep.txt"
    marker.write_text("original")
    with (
        patch(
            "empkins_io.datasets.d03.macro_prestudy.helper.build_opendbm_tarfile_path",
            return_value=tmp_path / "missing.tar",
        ),
        patch("empkins_io.datasets.d03.macro_prestudy.helper.build_opendbm_extracted_tar_path", return_value=target),
    ):
        with pytest.raises(FileExistsError):
            extract_opendbm_data(tmp_path, "001", "condition")
    assert marker.read_text() == "original"


def _write_archive(archive, members):
    with tarfile.open(archive, "w:gz") as handle:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            handle.addfile(info, io.BytesIO(content))


@pytest.fixture
def archive_paths(tmp_path):
    archive = tmp_path / "input.tar.gz"
    target = tmp_path / "destination" / "OpenDBM"
    with (
        patch("empkins_io.datasets.d03.macro_prestudy.helper.build_opendbm_tarfile_path", return_value=archive),
        patch("empkins_io.datasets.d03.macro_prestudy.helper.build_opendbm_extracted_tar_path", return_value=target),
    ):
        yield archive, target


def test_extraction_without_data_filter_blocks_path_traversal(tmp_path, archive_paths, monkeypatch):
    # Simulate Python versions without tarfile extraction filters (< 3.10.12 / 3.11.4).
    monkeypatch.delattr(tarfile, "data_filter", raising=False)
    archive, _ = archive_paths
    _write_archive(archive, {"../escaped.txt": b"data"})
    with pytest.raises(tarfile.TarError, match="outside"):
        extract_opendbm_data(tmp_path, "001", "condition")
    assert not (tmp_path / "escaped.txt").exists()


def test_extraction_without_data_filter_blocks_symlink_chain(tmp_path, archive_paths, monkeypatch):
    monkeypatch.delattr(tarfile, "data_filter", raising=False)
    archive, target = archive_paths
    with tarfile.open(archive, "w:gz") as handle:
        link = tarfile.TarInfo("s")
        link.type = tarfile.SYMTYPE
        link.linkname = "."
        handle.addfile(link)
        link = tarfile.TarInfo("s/l")
        link.type = tarfile.SYMTYPE
        link.linkname = ".."
        handle.addfile(link)
        info = tarfile.TarInfo("s/l/escaped.txt")
        info.size = 4
        handle.addfile(info, io.BytesIO(b"data"))
    with pytest.raises(tarfile.TarError):
        extract_opendbm_data(tmp_path, "001", "condition")
    assert not list(tmp_path.rglob("escaped.txt"))
    assert not (target / "s").exists()


@pytest.mark.parametrize("link_type", [tarfile.SYMTYPE, tarfile.LNKTYPE])
def test_extraction_without_data_filter_rejects_links(tmp_path, archive_paths, monkeypatch, link_type):
    monkeypatch.delattr(tarfile, "data_filter", raising=False)
    archive, _ = archive_paths
    with tarfile.open(archive, "w:gz") as handle:
        info = tarfile.TarInfo("link")
        info.type = link_type
        info.linkname = "inside.txt"
        handle.addfile(info)
    with pytest.raises(tarfile.TarError, match="regular file"):
        extract_opendbm_data(tmp_path, "001", "condition")


def test_extraction_without_data_filter_extracts_regular_members(tmp_path, archive_paths, monkeypatch):
    monkeypatch.delattr(tarfile, "data_filter", raising=False)
    archive, target = archive_paths
    _write_archive(archive, {"OpenDBM/a.txt": b"a"})
    extract_opendbm_data(tmp_path, "001", "condition")
    assert (target / "a.txt").read_bytes() == b"a"


def test_extraction_with_data_filter_extracts_regular_members(tmp_path, archive_paths):
    archive, target = archive_paths
    _write_archive(archive, {"OpenDBM/a.txt": b"a"})
    extract_opendbm_data(tmp_path, "001", "condition")
    assert (target / "a.txt").read_bytes() == b"a"


def test_existing_extraction_error_mentions_overwrite(tmp_path, archive_paths):
    archive, target = archive_paths
    _write_archive(archive, {"OpenDBM/new.txt": b"new"})
    target.mkdir(parents=True)
    (target / "old.txt").write_text("old")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        extract_opendbm_data(tmp_path, "001", "condition")
    assert (target / "old.txt").exists()


def test_overwrite_replaces_existing_extraction(tmp_path, archive_paths):
    archive, target = archive_paths
    _write_archive(archive, {"OpenDBM/new.txt": b"new"})
    target.mkdir(parents=True)
    (target / "old.txt").write_text("old")
    extract_opendbm_data(tmp_path, "001", "condition", overwrite=True)
    assert not (target / "old.txt").exists()
    assert (target / "new.txt").read_bytes() == b"new"


def test_accepts_str_base_path(tmp_path, archive_paths):
    archive, target = archive_paths
    _write_archive(archive, {"OpenDBM/a.txt": b"a"})
    extract_opendbm_data(str(tmp_path), "001", "condition")
    assert (target / "a.txt").exists()


def test_failed_overwrite_keeps_existing_extraction(tmp_path, archive_paths):
    archive, target = archive_paths
    _write_archive(archive, {"../escaped.txt": b"data"})
    target.mkdir(parents=True)
    (target / "old.txt").write_text("old")
    with pytest.raises(tarfile.TarError):
        extract_opendbm_data(tmp_path, "001", "condition", overwrite=True)
    assert (target / "old.txt").read_text() == "old"
    assert [p.name for p in target.parent.iterdir()] == ["OpenDBM"]  # no temporary folder left behind


def test_dataset_method_passes_overwrite_through(tmp_path):
    from empkins_io.datasets.d03.macro_prestudy import MacroPreStudyDataset

    dataset = MacroPreStudyDataset.__new__(MacroPreStudyDataset)
    dataset.base_path = tmp_path
    index = pd.DataFrame({"subject": ["001"], "condition": ["cond"]})
    with (
        patch.object(MacroPreStudyDataset, "index", new=index),
        patch("empkins_io.datasets.d03.macro_prestudy.dataset.extract_opendbm_data") as mocked,
    ):
        dataset.extract_opendbm_data("sfx", overwrite=True)
        mocked.assert_called_once_with(tmp_path, "001", "cond", "sfx", overwrite=True)
        mocked.reset_mock()
        dataset.extract_opendbm_data()
        mocked.assert_called_once_with(tmp_path, "001", "cond", None, overwrite=False)
