import json
import os
import platform
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

HERE = Path(__file__).parent

# Arguments for `uv sync` (overridable through the environment variable UV_DEPS_SYNC_ARGS).
SYNC_ARGS = ["--all-extras", "--group", "dev"]
# Packages that are always reported by `deps_status` (if installed), besides all other editable installs.
STATUS_PACKAGES = ("biopsykit", "empkins-io", "empkins-macro", "openvida")


def task_docs():
    """Build the html docs using Sphinx."""
    if platform.system() == "Windows":
        return subprocess.run([HERE / "docs/make.bat", "html"], check=False)
    return subprocess.run(["make", "-C", HERE / "docs", "html"], check=False)


def update_version_strings(file_path, new_version):
    # taken from:
    # https://stackoverflow.com/questions/57108712/replace-updated-version-strings-in-files-via-python
    version_regex = re.compile(r"(^_*?version_*?\s*=\s*\")(\d+\.\d+\.\d+-?\S*)\"", re.M)
    with file_path.open("r+") as f:
        content = f.read()
        f.seek(0)
        f.write(
            re.sub(
                version_regex,
                lambda match: f'{match.group(1)}{new_version}"',
                content,
            )
        )
        f.truncate()


def update_version(version: Sequence[str]):
    if len(version) == 0:
        # no argument passed => return the current version
        subprocess.run(["uv", "version"], shell=False, check=True, capture_output=False)
    else:
        # update the version
        subprocess.run(["uv", "version", *version], shell=False, check=True)
        new_version = (
            subprocess.run(["uv", "version"], shell=False, check=True, capture_output=True)
            .stdout.decode()
            .strip()
            .split(" ", 1)[1:][0]
        )

        update_version_strings(HERE.joinpath("src/empkins_io/__init__.py"), new_version)


def task_update_version():
    version_arr = sys.argv[1:] if len(sys.argv) > 1 else []
    update_version(version_arr)


# ---------------------------------------------------------------------------
# Local/remote dependency overlay.
# pyproject.toml and uv.lock only contain remote sources. Sibling checkouts are overlaid as editable installs,
# configured from outside through the environment variables UV_LOCAL_EDITABLES and UV_NO_SYNC (see .envrc.example).
# ---------------------------------------------------------------------------


def get_sync_args(env: Mapping[str, str] | None = None) -> list[str]:
    env = os.environ if env is None else env
    value = env.get("UV_DEPS_SYNC_ARGS")
    return shlex.split(value) if value is not None else list(SYNC_ARGS)


def parse_local_editables(value: str | None) -> list[Path]:
    """Split UV_LOCAL_EDITABLES at ``os.pathsep`` and expand ``~`` and environment variables."""
    if not value:
        return []
    paths = []
    for part in value.split(os.pathsep):
        part = part.strip()
        if part:
            paths.append(Path(os.path.expandvars(part)).expanduser())
    return paths


def read_project_name(path: Path) -> str | None:
    """Read ``[project].name`` from ``<path>/pyproject.toml`` (None if not available)."""
    pyproject = Path(path) / "pyproject.toml"
    if not pyproject.is_file():
        return None
    with pyproject.open("rb") as f:
        return tomllib.load(f).get("project", {}).get("name")


def select_editables(paths: Sequence[Path], own_name: str, installed: Sequence[str]):
    """Decide for each path what to do.

    Returns a list of ``(path, name, action, note)`` with action in ``install`` / ``skip``.
    """
    installed_names = {canonicalize_name(n) for n in installed}
    own = canonicalize_name(own_name)
    result = []
    for path in paths:
        name = read_project_name(path)
        if name is None:
            result.append((path, None, "skip", "no [project].name found in pyproject.toml"))
        elif canonicalize_name(name) == own:
            result.append((path, name, "skip", "is the project itself"))
        elif canonicalize_name(name) not in installed_names:
            result.append((path, name, "skip", "not installed in this environment (not a dependency of this repo)"))
        else:
            result.append((path, name, "install", ""))
    return result


def classify_source(direct_url: Mapping | None) -> str:
    """Describe the install source of a distribution from its ``direct_url.json`` content."""
    if not direct_url:
        return "PyPI"
    url = direct_url.get("url", "")
    if "vcs_info" in direct_url:
        vcs = direct_url["vcs_info"]
        return f"{vcs.get('vcs', 'git')} {url}@{vcs.get('commit_id', '?')[:12]}"
    if direct_url.get("dir_info", {}).get("editable"):
        path = url.removeprefix("file://")
        return f"local editable {path}"
    if url.startswith("file://") and "dir_info" in direct_url:
        return f"local {url.removeprefix('file://')}"
    return f"url {url}"


def _direct_url(dist: metadata.Distribution) -> dict | None:
    text = dist.read_text("direct_url.json")
    return json.loads(text) if text else None


def _project_requirements() -> list[Requirement]:
    with (HERE / "pyproject.toml").open("rb") as f:
        project = tomllib.load(f)["project"]
    reqs = list(project.get("dependencies", []))
    for extra_reqs in project.get("optional-dependencies", {}).values():
        reqs.extend(extra_reqs)
    return [Requirement(r) for r in reqs]


def _run_uv(*args: str):
    return subprocess.run(["uv", *args], cwd=HERE, check=True)


def _git(path: str, *args: str) -> str:
    out = subprocess.run(["git", "-C", path, *args], capture_output=True, text=True, check=False)
    return out.stdout.strip() if out.returncode == 0 else "?"


def _own_name() -> str:
    return read_project_name(HERE) or "empkins-io"


def task_deps_remote():
    """Restore the locked (remote) dependencies."""
    _run_uv("sync", "--locked", *get_sync_args())
    task_deps_status()


def task_deps_local():
    """Sync the locked dependencies, then overlay sibling checkouts from UV_LOCAL_EDITABLES as editable installs."""
    _run_uv("sync", "--locked", *get_sync_args())
    paths = parse_local_editables(os.environ.get("UV_LOCAL_EDITABLES"))
    if not paths:
        print("UV_LOCAL_EDITABLES is not set or empty; nothing to overlay.")
    installed = [d.metadata["Name"] for d in metadata.distributions()]
    for path, name, action, note in select_editables(paths, _own_name(), installed):
        if action == "skip":
            print(f"skip {path}: {note}")
            continue
        print(f"install {name} editable from {path}")
        _run_uv("pip", "install", "--python", sys.executable, "--no-deps", "-e", str(path))
    if not os.environ.get("UV_NO_SYNC"):
        print(
            "\nWARNING: UV_NO_SYNC is not set. The next `uv run` re-syncs and resets the environment to the lock. "
            "Set UV_NO_SYNC=1 (see .envrc.example) or use `uv run --no-sync`."
        )
    task_deps_status()


def task_deps_status():
    """Show name, version and source of the relevant dependencies."""
    requirements = {canonicalize_name(r.name): r for r in _project_requirements()}
    rows = []
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        canon = canonicalize_name(name)
        source = classify_source(_direct_url(dist))
        if canon not in {canonicalize_name(n) for n in STATUS_PACKAGES} and "editable" not in source:
            continue
        rows.append((name, dist.version, source, requirements.get(canon)))
    for name, version, source, req in sorted(rows, key=lambda r: canonicalize_name(r[0])):
        print(f"{name} {version}: {source}")
        if source.startswith("local"):
            path = source.split(" ", 2)[-1]
            print(f"    git branch: {_git(path, 'rev-parse', '--abbrev-ref', 'HEAD')}")
            dirty = _git(path, "status", "--porcelain")
            print(f"    dirty: {'yes' if dirty not in ('', '?') else 'no' if dirty == '' else '?'}")
            if req is not None:
                ok = req.specifier.contains(version, prereleases=True)
                print(f"    satisfies '{req.specifier}': {'yes' if ok else 'NO'}")
    print(f"UV_NO_SYNC: {os.environ.get('UV_NO_SYNC', 'not set')}")
