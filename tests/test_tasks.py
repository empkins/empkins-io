import os
from pathlib import Path

import _tasks
import pytest


def _make_project(path: Path, name: str) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.joinpath("pyproject.toml").write_text(f'[project]\nname = "{name}"\nversion = "0.1"\n')
    return path


def test_parse_local_editables(monkeypatch):
    monkeypatch.setenv("SOME_ROOT", "/opt/x")
    value = os.pathsep.join(["~/a", "$SOME_ROOT/b", "", "  "])
    assert _tasks.parse_local_editables(value) == [Path("~/a").expanduser(), Path("/opt/x/b")]
    assert _tasks.parse_local_editables(None) == []
    assert _tasks.parse_local_editables("") == []


def test_sync_args(monkeypatch):
    monkeypatch.delenv("UV_DEPS_SYNC_ARGS", raising=False)
    assert _tasks.get_sync_args() == ["--all-extras", "--group", "dev"]
    assert _tasks.get_sync_args({"UV_DEPS_SYNC_ARGS": "--extra 'a b'"}) == ["--extra", "a b"]


def test_read_project_name(tmp_path):
    assert _tasks.read_project_name(_make_project(tmp_path / "p", "my-pkg")) == "my-pkg"
    assert _tasks.read_project_name(tmp_path / "missing") is None


def test_select_editables(tmp_path):
    own = _make_project(tmp_path / "own", "Empkins_IO")
    dep = _make_project(tmp_path / "dep", "BioPsyKit")
    foreign = _make_project(tmp_path / "foreign", "something-else")
    nameless = tmp_path / "nameless"
    nameless.mkdir()
    result = _tasks.select_editables([own, dep, foreign, nameless], "empkins-io", ["biopsykit", "numpy"])
    assert [(r[1], r[2]) for r in result] == [
        ("Empkins_IO", "skip"),
        ("BioPsyKit", "install"),
        ("something-else", "skip"),
        (None, "skip"),
    ]


@pytest.mark.parametrize(
    ("direct_url", "expected"),
    [
        (None, "PyPI"),
        ({"url": "file:///x/y", "dir_info": {"editable": True}}, "local editable /x/y"),
        (
            {"url": "https://h/r.git", "vcs_info": {"vcs": "git", "commit_id": "0123456789abcdef"}},
            "git https://h/r.git@0123456789ab",
        ),
        ({"url": "file:///x/pkg.whl", "archive_info": {}}, "url file:///x/pkg.whl"),
    ],
)
def test_classify_source(direct_url, expected):
    assert _tasks.classify_source(direct_url) == expected
