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
        link = tarfile.TarInfo("OpenDBM/s")
        link.type = tarfile.SYMTYPE
        link.linkname = "."
        handle.addfile(link)
        link = tarfile.TarInfo("OpenDBM/s/l")
        link.type = tarfile.SYMTYPE
        link.linkname = ".."
        handle.addfile(link)
        info = tarfile.TarInfo("OpenDBM/s/l/escaped.txt")
        info.size = 4
        handle.addfile(info, io.BytesIO(b"data"))
    with pytest.raises(tarfile.TarError, match="regular file"):
        extract_opendbm_data(tmp_path, "001", "condition")
    assert not list(tmp_path.rglob("escaped.txt"))
    assert not (target / "s").exists()


@pytest.mark.parametrize("link_type", [tarfile.SYMTYPE, tarfile.LNKTYPE])
def test_extraction_without_data_filter_rejects_links(tmp_path, archive_paths, monkeypatch, link_type):
    monkeypatch.delattr(tarfile, "data_filter", raising=False)
    archive, _ = archive_paths
    with tarfile.open(archive, "w:gz") as handle:
        info = tarfile.TarInfo("OpenDBM/link")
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


def test_sibling_directories_are_never_touched(tmp_path, archive_paths):
    archive, target = archive_paths
    sibling = target.parent / "sibling"
    sibling.mkdir(parents=True)
    (sibling / "keep.txt").write_text("keep")
    _write_archive(archive, {"OpenDBM/a.txt": b"a", "sibling/x.txt": b"x"})
    for overwrite in (False, True):
        with pytest.raises(tarfile.TarError, match="top-level"):
            extract_opendbm_data(tmp_path, "001", "condition", overwrite=overwrite)
        assert (sibling / "keep.txt").read_text() == "keep"
        assert not (sibling / "x.txt").exists()
        assert not target.exists()
        assert [p.name for p in target.parent.iterdir()] == ["sibling"]


def test_archive_without_expected_top_level_entry_is_rejected(tmp_path, archive_paths):
    archive, target = archive_paths
    _write_archive(archive, {"other/a.txt": b"a"})
    target.mkdir(parents=True)
    (target / "old.txt").write_text("old")
    with pytest.raises(tarfile.TarError, match="OpenDBM"):
        extract_opendbm_data(tmp_path, "001", "condition", overwrite=True)
    assert (target / "old.txt").read_text() == "old"
    assert [p.name for p in target.parent.iterdir()] == ["OpenDBM"]


def test_missing_archive_leaves_no_directories_behind(tmp_path, archive_paths):
    archive, target = archive_paths
    assert not archive.exists()
    with pytest.raises(FileNotFoundError, match="input.tar.gz"):
        extract_opendbm_data(tmp_path, "001", "condition")
    assert not target.parent.exists()


def test_overwrite_restores_previous_extraction_if_swap_fails(tmp_path, archive_paths, monkeypatch):
    import os

    archive, target = archive_paths
    _write_archive(archive, {"OpenDBM/new.txt": b"new"})
    target.mkdir(parents=True)
    (target / "old.txt").write_text("old")

    real_replace = os.replace

    def failing_replace(src, dst):
        if str(src).endswith("OpenDBM") and ".opendbm_extract_" in str(src):
            raise OSError("boom")
        return real_replace(src, dst)

    monkeypatch.setattr("empkins_io.datasets.d03.macro_prestudy.helper.os.replace", failing_replace)
    with pytest.raises(OSError, match="boom"):
        extract_opendbm_data(tmp_path, "001", "condition", overwrite=True)
    assert (target / "old.txt").read_text() == "old"
    assert [p.name for p in target.parent.iterdir()] == ["OpenDBM"]


def test_overwrite_leaves_no_backup_behind(tmp_path, archive_paths):
    archive, target = archive_paths
    _write_archive(archive, {"OpenDBM/new.txt": b"new"})
    target.mkdir(parents=True)
    (target / "old.txt").write_text("old")
    extract_opendbm_data(tmp_path, "001", "condition", overwrite=True)
    assert [p.name for p in target.parent.iterdir()] == ["OpenDBM"]


@pytest.mark.parametrize("with_data_filter", [True, False])
def test_traversal_below_expected_top_level_entry_is_blocked(tmp_path, archive_paths, monkeypatch, with_data_filter):
    # passes the layout check (top-level entry is OpenDBM), so the extraction itself has to stop it
    if with_data_filter:
        if not hasattr(tarfile, "data_filter"):
            pytest.skip("tarfile extraction filters not available")
    else:
        monkeypatch.delattr(tarfile, "data_filter", raising=False)
    archive, target = archive_paths
    _write_archive(archive, {"OpenDBM/../../escaped.txt": b"data"})
    with pytest.raises(tarfile.TarError):
        extract_opendbm_data(tmp_path, "001", "condition")
    assert not list(tmp_path.rglob("escaped.txt"))
    assert not target.exists()


def test_backup_cleanup_failure_only_warns(tmp_path, archive_paths, monkeypatch):
    archive, target = archive_paths
    _write_archive(archive, {"OpenDBM/new.txt": b"new"})
    target.mkdir(parents=True)
    (target / "old.txt").write_text("old")
    monkeypatch.setattr("empkins_io.datasets.d03.macro_prestudy.helper.shutil.rmtree", lambda *a, **k: None)
    with pytest.warns(UserWarning, match="backup"):
        extract_opendbm_data(tmp_path, "001", "condition", overwrite=True)
    assert (target / "new.txt").read_bytes() == b"new"
    assert not (target / "old.txt").exists()
