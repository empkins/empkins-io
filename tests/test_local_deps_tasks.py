"""Tests for the local-dependency poe tasks in ``_tasks.py`` (no real uv calls).

Generic: this file is copied unchanged between repositories.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _tasks


def _write_project(path: Path, name: str) -> Path:
    path.mkdir(parents=True)
    (path / "pyproject.toml").write_text(f'[project]\nname = "{name}"\nversion = "1.0"\n')
    return path


def test_sync_args_default_and_override():
    assert _tasks.get_sync_args({}) == list(_tasks.SYNC_ARGS)
    assert _tasks.get_sync_args({}) is not _tasks.SYNC_ARGS
    assert "gpu" not in _tasks.SYNC_ARGS
    assert _tasks.get_sync_args({"UV_DEPS_SYNC_ARGS": "--extra motion --group dev"}) == [
        "--extra",
        "motion",
        "--group",
        "dev",
    ]


def test_parse_local_editables(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FOO", str(tmp_path / "foo"))
    value = os.pathsep.join(["~/a", "$FOO/b", "", f" {tmp_path / 'c'} "])
    assert _tasks.parse_local_editables(value) == [
        (tmp_path / "home" / "a").resolve(),
        (tmp_path / "foo" / "b").resolve(),
        (tmp_path / "c").resolve(),
    ]
    assert _tasks.parse_local_editables(None) == []
    assert _tasks.parse_local_editables("") == []


def test_read_project_name(tmp_path):
    assert _tasks.read_project_name(_write_project(tmp_path / "a", "Bio_Psy.Kit")) == "bio-psy-kit"
    assert _tasks.read_project_name(tmp_path / "missing") is None


def test_select_editables_filters_self_and_not_installed(tmp_path):
    own = _write_project(tmp_path / "own", "openvida")
    other = _write_project(tmp_path / "other", "biopsykit")
    foreign = _write_project(tmp_path / "foreign", "not-installed-pkg")
    to_install, notes = _tasks.select_editables(
        [own, other, foreign, tmp_path / "nope"], "openvida", ["BioPsyKit", "openvida"]
    )
    assert to_install == [("biopsykit", other)]
    assert len(notes) == 3
    assert "itself" in notes[0]
    assert "not installed" in notes[1]


def test_classify_direct_url():
    assert _tasks.classify_direct_url(None) == "PyPI"
    editable = {"url": "file:///x/BioPsyKit", "dir_info": {"editable": True}}
    assert _tasks.classify_direct_url(editable) == "local editable /x/BioPsyKit"
    git = {"url": "https://github.com/a/b", "vcs_info": {"vcs": "git", "commit_id": "abc123"}}
    assert _tasks.classify_direct_url(git) == "git https://github.com/a/b@abc123"
    assert _tasks.classify_direct_url({"url": "file:///x/w.whl", "archive_info": {}}) == "local /x/w.whl"


def test_parse_local_editables_relative_to_base(tmp_path):
    assert _tasks.parse_local_editables("../x", base=tmp_path / "proj") == [(tmp_path / "x").resolve()]


def test_classify_direct_url_percent_encoded_and_non_editable():
    editable = {"url": "file:///x/my%20pkg", "dir_info": {"editable": True}}
    assert _tasks.classify_direct_url(editable) == "local editable /x/my pkg"
    assert _tasks.local_editable_path(editable) == Path("/x/my pkg")
    assert _tasks.local_editable_path({"url": "file:///x", "dir_info": {}}) is None
    assert _tasks.local_editable_path(None) is None
    assert _tasks.classify_direct_url({"url": "file:///x/my%20pkg", "dir_info": {}}) == "local /x/my pkg"
    assert _tasks.classify_direct_url({"url": "https://h/p.whl", "archive_info": {}}) == "url https://h/p.whl"


def test_classify_direct_url_git_without_commit():
    assert (
        _tasks.classify_direct_url({"url": "https://h/r", "vcs_info": {"vcs": "git"}}) == "git https://h/r (no commit)"
    )


def test_normalization(tmp_path):
    assert _tasks.normalize_name("My_Project") == "my-project"
    assert _tasks.normalize_name("empkins_io") == _tasks.normalize_name("empkins-io") == "empkins-io"
    pkg = _write_project(tmp_path / "p", "Empkins_IO")
    to_install, _ = _tasks.select_editables([pkg], "My_Project", ["empkins-io"])
    assert to_install == [("empkins-io", pkg)]


def test_read_project_name_invalid(tmp_path):
    (tmp_path / "noname").mkdir()
    (tmp_path / "noname" / "pyproject.toml").write_text("[tool.x]\na = 1\n")
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "pyproject.toml").write_text("[project\n")
    (tmp_path / "binary").mkdir()
    (tmp_path / "binary" / "pyproject.toml").write_bytes(b"\xff\xfe\x00")
    (tmp_path / "notable").mkdir()
    (tmp_path / "notable" / "pyproject.toml").write_text("project = 3\n")
    (tmp_path / "badname").mkdir()
    (tmp_path / "badname" / "pyproject.toml").write_text("[project]\nname = 3\n")
    for sub in ("noname", "bad", "binary", "notable", "badname"):
        assert _tasks.read_project_name(tmp_path / sub) is None


def test_find_requirements_and_satisfies():
    pyproject = {
        "project": {
            "dependencies": ["numpy>=1", "biopsykit>=0.13"],
            "optional-dependencies": {"motion": ["BioPsyKit<0.14"]},
        },
        "dependency-groups": {"dev": ["pytest", {"include-group": "x"}]},
    }
    reqs = _tasks.find_requirements(pyproject, "biopsykit")
    assert reqs == ["biopsykit>=0.13", "BioPsyKit<0.14"]
    assert _tasks.satisfies(reqs, "0.13.2") == "ok"
    assert _tasks.satisfies(reqs, "0.14.0") == "MISMATCH"
    assert _tasks.satisfies(reqs, "0.12") == "MISMATCH"
    assert _tasks.find_requirements(pyproject, "empkins-io") == []
    assert _tasks.satisfies([], "1.0") == "n/a"


def test_find_requirements_markers():
    pyproject = {
        "project": {
            "dependencies": [
                "foo<2; python_version < '3'",
                "foo>=1; python_version >= '3'",
                "bar; sys_platform == 'nope'",
            ]
        }
    }
    assert _tasks.find_requirements(pyproject, "foo") == ["foo>=1; python_version >= '3'"]
    assert _tasks.find_requirements(pyproject, "bar") == []


def test_requirements_without_packaging(monkeypatch):
    monkeypatch.setattr(_tasks, "_packaging", lambda: None)
    assert _tasks.find_requirements({"project": {"dependencies": ["foo"]}}, "foo") == []
    assert _tasks.satisfies(["foo>=1"], "0.1") == "n/a"


def test_worktree_guard_message():
    guard = _tasks.worktree_guard_message
    assert guard("/r/.git", "/r/.git", {}) is None
    assert guard(None, None, {}) is None
    assert "worktree" in guard("/r/.git/worktrees/w", "/r/.git", {})
    assert guard("/r/.git/worktrees/w", "/r/.git", {"UV_DEPS_ALLOW_WORKTREE": "1"}) is None
    assert guard("/r/.git/worktrees/w", "/r/.git", {"UV_DEPS_ALLOW_WORKTREE": "0"}) is not None


@pytest.mark.parametrize(
    ("git_output", "aborts"),
    [("/r/.git\n/r/.git", False), ("/r/.git/worktrees/w\n/r/.git", True), (None, False)],
)
def test_guard_worktree_uses_git(monkeypatch, git_output, aborts, tmp_path):
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(_tasks, "HERE", tmp_path)
    monkeypatch.delenv("UV_DEPS_ALLOW_WORKTREE", raising=False)
    monkeypatch.setattr(_tasks, "_git", lambda *a, **k: git_output)
    if aborts:
        with pytest.raises(SystemExit, match="worktree"):
            _tasks._guard_worktree()
    else:
        _tasks._guard_worktree()


def test_uv_aborts_in_worktree_before_running(monkeypatch):
    monkeypatch.delenv("UV_DEPS_ALLOW_WORKTREE", raising=False)
    monkeypatch.setattr(_tasks, "_git", lambda *a, **k: "/r/.git/worktrees/w\n/r/.git")
    monkeypatch.setattr(_tasks.subprocess, "run", lambda *a, **k: pytest.fail("uv must not run"))
    with pytest.raises(SystemExit):
        _tasks._uv("sync")


def test_project_env_and_mismatch(tmp_path):
    assert _tasks._project_env({}, tmp_path) == (tmp_path / ".venv").resolve()
    assert _tasks._project_env({"UV_PROJECT_ENVIRONMENT": str(tmp_path / "e")}, tmp_path) == (tmp_path / "e").resolve()
    assert _tasks._project_env({"UV_PROJECT_ENVIRONMENT": "rel"}, tmp_path) == (tmp_path / "rel").resolve()
    assert _tasks.environment_mismatch_message(tmp_path / ".venv", tmp_path / ".venv") is None
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    assert _tasks.environment_mismatch_message(link, tmp_path) is None
    message = _tasks.environment_mismatch_message(tmp_path / "a", tmp_path / "b")
    assert message.startswith("Refusing: running in ")
    assert "uv sync targets" in message


@pytest.fixture
def uv_calls(monkeypatch, tmp_path):
    """Run the tasks in a plain checkout with the matching environment and record the subprocess calls."""
    calls = []
    monkeypatch.delenv("UV_DEPS_ALLOW_WORKTREE", raising=False)
    monkeypatch.delenv("UV_DEPS_SYNC_ARGS", raising=False)
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / "env"))
    monkeypatch.setattr(_tasks.sys, "prefix", str(tmp_path / "env"))
    monkeypatch.setattr(_tasks, "_git", lambda *a, **k: "/r/.git\n/r/.git")
    monkeypatch.setattr(_tasks.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    monkeypatch.setattr(_tasks, "task_deps_status", lambda: None)
    return calls


def test_deps_remote_runs_sync_in_project_root(uv_calls):
    _tasks.task_deps_remote()
    assert uv_calls == [(["uv", "sync", "--locked", *_tasks.SYNC_ARGS], {"cwd": _tasks.HERE, "check": True})]


def test_deps_local_pins_python_for_editable_install(uv_calls, monkeypatch, tmp_path):
    other = _write_project(tmp_path / "other", "other-pkg")
    monkeypatch.setenv("UV_LOCAL_EDITABLES", str(other))
    monkeypatch.setattr(_tasks, "_installed_distributions", lambda: {"other-pkg": None})
    _tasks.task_deps_local()
    assert uv_calls[0][0][:3] == ["uv", "sync", "--locked"]
    assert uv_calls[1][0] == ["uv", "pip", "install", "--python", _tasks.sys.executable, "--no-deps", "-e", str(other)]
    assert uv_calls[1][1]["cwd"] == _tasks.HERE


@pytest.mark.parametrize("task", ["task_deps_remote", "task_deps_local"])
def test_tasks_abort_before_sync_on_environment_mismatch(uv_calls, monkeypatch, tmp_path, task):
    monkeypatch.setattr(_tasks.sys, "prefix", str(tmp_path / "somewhere-else"))
    with pytest.raises(SystemExit, match="Refusing: running in"):
        getattr(_tasks, task)()
    assert uv_calls == []


def test_tasks_abort_in_worktree_without_opt_in(uv_calls, monkeypatch):
    monkeypatch.setattr(_tasks, "_git", lambda *a, **k: "/r/.git/worktrees/w\n/r/.git")
    with pytest.raises(SystemExit, match="worktree"):
        _tasks.task_deps_remote()
    assert uv_calls == []
    monkeypatch.setenv("UV_DEPS_ALLOW_WORKTREE", "1")
    _tasks.task_deps_remote()
    assert len(uv_calls) == 1


def test_installed_distributions_skips_nameless_and_deduplicates(monkeypatch):
    class Dist:
        def __init__(self, name):
            self.metadata = {"Name": name}

    dists = [Dist("Foo_Bar"), Dist(None), Dist(""), Dist("foo-bar")]
    monkeypatch.setattr(_tasks.metadata, "distributions", lambda: dists)
    result = _tasks._installed_distributions()
    assert list(result) == ["foo-bar"]
    assert result["foo-bar"] is dists[0]


def test_guard_fallback_without_git(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("UV_DEPS_ALLOW_WORKTREE", raising=False)
    monkeypatch.setattr(_tasks, "_git", lambda *a, **k: None)
    monkeypatch.setattr(_tasks, "HERE", tmp_path)
    _tasks._guard_worktree()
    assert "guard is inactive" in capsys.readouterr().out
    (tmp_path / ".git").write_text("gitdir: /r/.git/worktrees/w\n")
    with pytest.raises(SystemExit, match="worktree"):
        _tasks._guard_worktree()
    monkeypatch.setenv("UV_DEPS_ALLOW_WORKTREE", "1")
    _tasks._guard_worktree()
    monkeypatch.delenv("UV_DEPS_ALLOW_WORKTREE")
    (tmp_path / ".git").unlink()
    (tmp_path / ".git").mkdir()
    _tasks._guard_worktree()
    assert "inactive" not in capsys.readouterr().out


def test_guard_message_wording():
    assert "may point" in _tasks.worktree_guard_message("/r/.git/worktrees/w", "/r/.git", {})


def test_satisfies_invalid_version():
    assert _tasks.satisfies(["foo>=1"], "not a version") == "n/a"


def test_select_editables_duplicates_first_wins(tmp_path):
    first = _write_project(tmp_path / "a", "dup-pkg")
    second = _write_project(tmp_path / "b", "Dup_Pkg")
    to_install, notes = _tasks.select_editables([first, second], "my-project", ["dup-pkg"])
    assert to_install == [("dup-pkg", first)]
    assert len(notes) == 1
    assert "duplicate" in notes[0]
    assert str(second) in notes[0]


def test_deps_local_without_qualifying_package(uv_calls, monkeypatch, capsys):
    monkeypatch.delenv("UV_LOCAL_EDITABLES", raising=False)
    monkeypatch.setattr(_tasks, "_installed_distributions", dict)
    _tasks.task_deps_local()
    assert "UV_LOCAL_EDITABLES is empty" in capsys.readouterr().out
    assert [c[0][:2] for c in uv_calls] == [["uv", "sync"]]


def test_deps_local_skipped_package_means_no_pip_install(uv_calls, monkeypatch, tmp_path):
    foreign = _write_project(tmp_path / "foreign", "not-installed-pkg")
    monkeypatch.setenv("UV_LOCAL_EDITABLES", str(foreign))
    monkeypatch.setattr(_tasks, "_installed_distributions", dict)
    _tasks.task_deps_local()
    assert [c[0][:2] for c in uv_calls] == [["uv", "sync"]]


def test_deps_local_warns_without_uv_no_sync(uv_calls, monkeypatch, capsys):
    monkeypatch.delenv("UV_NO_SYNC", raising=False)
    _tasks.task_deps_local()
    assert "UV_NO_SYNC is not set" in capsys.readouterr().out
    monkeypatch.setenv("UV_NO_SYNC", "1")
    _tasks.task_deps_local()
    assert "UV_NO_SYNC is not set" not in capsys.readouterr().out
