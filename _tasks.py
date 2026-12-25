"""Poe tasks of the project.

The section "Local development against sibling repositories" at the bottom is generic and copied 1:1 between
repositories; only the block "repo-specific" below differs. It needs `tomllib` (Python >= 3.11). Repositories that still
support Python 3.10 must add `tomli; python_version < '3.11'` to their dev dependency group (the fallback import below
uses it). `packaging` is only used lazily for the requirement check.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from importlib import metadata, util
from pathlib import Path
from types import ModuleType

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

HERE = Path(__file__).parent

# ----------------------------------------------- repo-specific -------------------------------------------------------
# Arguments for `uv sync` (the extras/groups of this repository).
# Can be overridden with the environment variable `UV_DEPS_SYNC_ARGS`.
SYNC_ARGS = ["--all-extras", "--group", "dev"]
# --------------------------------------------- end repo-specific -----------------------------------------------------

# Packages that are always listed by `deps_status` (if installed), in addition to the project itself.
WATCHED_PACKAGES = ("biopsykit", "empkins-io", "empkins-macro")


def task_docs():
    """Build the html docs using Sphinx."""
    import platform  # noqa: PLC0415

    if platform.system() == "Windows":
        return subprocess.run([HERE / "docs/make.bat", "html"], check=False)
    return subprocess.run(["make", "-C", HERE / "docs", "html"], check=False)


def update_version_strings(file_path: Path, new_version: str) -> None:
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


def update_version(version: Sequence[str]) -> None:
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


def task_update_version() -> None:
    version_arr = sys.argv[1:] if len(sys.argv) > 1 else []
    update_version(version_arr)


# ---------------------------------------------------------------------------------------------------------------------
# Local development against sibling repositories (see README, "Local development against sibling repositories")
# ---------------------------------------------------------------------------------------------------------------------


def normalize_name(name: str) -> str:
    """Normalize a distribution name according to PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def get_sync_args(env: Mapping[str, str] | None = None) -> list[str]:
    """Return the arguments for `uv sync`, optionally overridden by `UV_DEPS_SYNC_ARGS`."""
    env = os.environ if env is None else env
    override = env.get("UV_DEPS_SYNC_ARGS")
    return shlex.split(override) if override else list(SYNC_ARGS)


def parse_local_editables(value: str | None, base: Path | None = None) -> list[Path]:
    """Parse `UV_LOCAL_EDITABLES` (paths separated by `os.pathsep`).

    Expands `~` and environment variables and resolves the paths. Relative entries are relative to the project root
    (`base`, defaults to the directory of this file).
    """
    if not value:
        return []
    base = HERE if base is None else Path(base)
    paths = []
    for raw in value.split(os.pathsep):
        part = raw.strip()
        if part:
            paths.append((base / Path(os.path.expandvars(part)).expanduser()).resolve())
    return paths


def read_project_name(path: Path) -> str | None:
    """Read the normalized `[project].name` from the pyproject.toml in `path`; None if missing or unusable."""
    try:
        with (Path(path) / "pyproject.toml").open("rb") as f:
            project = tomllib.load(f).get("project")
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    name = project.get("name") if isinstance(project, dict) else None
    return normalize_name(name) if isinstance(name, str) and name else None


def select_editables(
    paths: Iterable[Path], project_name: str, installed: Iterable[str]
) -> tuple[list[tuple[str, Path]], list[str]]:
    """Decide which paths are installed as editables.

    Returns
    -------
    to_install
        Tuples of (package name, path) that should be installed with `uv pip install --no-deps -e`.
    notes
        Human-readable messages about skipped paths.
    """
    installed_names = {normalize_name(n) for n in installed}
    project_name = normalize_name(project_name)
    to_install: list[tuple[str, Path]] = []
    notes: list[str] = []
    seen: set[str] = set()
    for path in paths:
        name = read_project_name(path)
        if name is None:
            notes.append(f"skip {path}: no readable pyproject.toml with [project].name")
        elif name in seen:
            notes.append(f"skip {path}: duplicate entry for {name} (the first entry wins)")
        elif name == project_name:
            notes.append(f"skip {path}: {name} is the project itself")
        elif name not in installed_names:
            notes.append(f"skip {path}: {name} is not installed in the current environment (never installed here)")
        else:
            to_install.append((name, path))
            seen.add(name)
    return to_install, notes


def _file_url_to_path(url: str) -> str | None:
    """Decode a `file:` URL (percent-encoding etc.) to a local path; None for other schemes."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "file":
        return None
    return urllib.request.url2pathname(parsed.path)


def local_editable_path(direct_url: dict | None) -> Path | None:
    """Return the checkout path of an editable install described by `direct_url.json`, otherwise None."""
    if not direct_url or not direct_url.get("dir_info", {}).get("editable"):
        return None
    path = _file_url_to_path(direct_url.get("url", ""))
    return Path(path) if path else None


def classify_direct_url(direct_url: dict | None) -> str:
    """Describe the source of a distribution from the content of its `direct_url.json`."""
    if not direct_url:
        return "PyPI"
    url = direct_url.get("url", "")
    path = _file_url_to_path(url)
    if direct_url.get("dir_info", {}).get("editable") and path is not None:
        return f"local editable {path}"
    if "vcs_info" in direct_url:
        commit = direct_url["vcs_info"].get("commit_id")
        return f"git {url}@{commit[:12]}" if commit else f"git {url} (no commit)"
    if path is not None:
        return f"local {path}"
    return f"url {url}"


def _packaging() -> ModuleType | None:
    try:
        from packaging import requirements  # noqa: PLC0415
    except ImportError:
        return None
    return requirements


def find_requirements(pyproject: dict, name: str) -> list[str]:
    """Find all requirements on `name` that apply to the current environment.

    Considers the base dependencies, all optional dependencies (extras) and all dependency groups. Requirements whose
    environment marker does not match the current environment are ignored. Returns the requirement strings.
    """
    requirements = _packaging()
    if requirements is None:
        return []
    name = normalize_name(name)
    project = pyproject.get("project", {})
    candidates = list(project.get("dependencies", []))
    for reqs in project.get("optional-dependencies", {}).values():
        candidates.extend(reqs)
    for reqs in pyproject.get("dependency-groups", {}).values():
        candidates.extend(r for r in reqs if isinstance(r, str))
    found = []
    for candidate in candidates:
        try:
            req = requirements.Requirement(candidate)
        except requirements.InvalidRequirement:
            continue
        if normalize_name(req.name) == name and (req.marker is None or req.marker.evaluate()):
            found.append(candidate)
    return found


def satisfies(requirements: Sequence[str], version: str) -> str:
    """Return 'MISMATCH' if any requirement rejects `version`, 'ok' if all accept it, 'n/a' without requirements."""
    parser = _packaging()
    if parser is None or not requirements:
        return "n/a"
    from packaging.version import InvalidVersion, Version  # noqa: PLC0415

    try:
        parsed = Version(version)
        ok = all(parser.Requirement(r).specifier.contains(parsed, prereleases=True) for r in requirements)
    except InvalidVersion:
        return "n/a"
    return "ok" if ok else "MISMATCH"


def _git(path: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def git_state(path: Path) -> str:
    """Return 'branch <name>, clean|dirty' for a checkout, or 'not a git checkout'."""
    branch = _git(path, "rev-parse", "--abbrev-ref", "HEAD")
    if branch is None:
        return "not a git checkout"
    dirty = _git(path, "status", "--porcelain")
    return f"branch {branch}, {'dirty' if dirty else 'clean'}"


def worktree_guard_message(git_dir: str | None, common_dir: str | None, env: Mapping[str, str]) -> str | None:
    """Return an abort message if we are in a git worktree (git dir differs from common dir), else None.

    Without a git repository (`None`) there is no guard. `UV_DEPS_ALLOW_WORKTREE=1` disables it.
    """
    if git_dir is None or common_dir is None or env.get("UV_DEPS_ALLOW_WORKTREE") == "1":
        return None
    if Path(git_dir).resolve() == Path(common_dir).resolve():
        return None
    return (
        "Refusing to run `uv` in a git worktree: with UV_PROJECT_ENVIRONMENT may point to the main checkout's "
        "environment, `uv sync` would modify that environment. Run this task in the main checkout, or use a "
        "separate environment (UV_PROJECT_ENVIRONMENT=<other path>) and set UV_DEPS_ALLOW_WORKTREE=1 to opt in."
    )


def _guard_worktree() -> None:
    out = _git(HERE, "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir")
    lines = out.splitlines() if out else []
    git_dir, common_dir = (lines[0], lines[1]) if len(lines) == 2 else (None, None)
    if git_dir is None:
        # git is missing or too old: in a worktree, `.git` is a file instead of a directory.
        if (HERE / ".git").is_file():
            git_dir, common_dir = "<worktree>", "<main checkout>"
        elif not (HERE / ".git").is_dir():
            print(
                "WARNING: could not determine whether this is a git worktree; the worktree guard is inactive.",
                flush=True,
            )
    message = worktree_guard_message(git_dir, common_dir, os.environ)
    if message:
        sys.exit(message)


def _project_env(env: Mapping[str, str] | None = None, root: Path | None = None) -> Path:
    """Return the environment `uv sync` targets: `UV_PROJECT_ENVIRONMENT` (relative to the root) or `<root>/.venv`."""
    env = os.environ if env is None else env
    root = HERE if root is None else Path(root)
    configured = env.get("UV_PROJECT_ENVIRONMENT")
    return (root / configured if configured else root / ".venv").resolve()


def environment_mismatch_message(prefix: Path, target: Path) -> str | None:
    """Return an abort message if the running interpreter's environment differs from the one `uv sync` targets."""
    prefix, target = Path(prefix).resolve(), Path(target).resolve()
    if prefix == target:
        return None
    return f"Refusing: running in {prefix}, but uv sync targets {target}. Use `uv run poe ...`."


def _check_environment() -> None:
    message = environment_mismatch_message(Path(sys.prefix), _project_env())
    if message:
        sys.exit(message)


def _project_name() -> str:
    name = read_project_name(HERE)
    if name is None:
        sys.exit(f"Cannot read [project].name from {HERE / 'pyproject.toml'}.")
    return name


def _uv(*args: str) -> None:
    _guard_worktree()
    print(f"$ uv {shlex.join(args)}", flush=True)
    subprocess.run(["uv", *args], cwd=HERE, check=True)


def _sync() -> None:
    _check_environment()
    _uv("sync", "--locked", *get_sync_args())


def _installed_distributions() -> dict[str, metadata.Distribution]:
    """Installed distributions by normalized name; distributions without a name are skipped, duplicates deduplicated."""
    dists: dict[str, metadata.Distribution] = {}
    for dist in metadata.distributions():
        name = normalize_name(dist.metadata["Name"] or "")
        if name and name not in dists:
            dists[name] = dist
    return dists


def task_deps_status() -> None:
    """Show name, version, source and (for local checkouts) git state of the relevant packages."""
    with (HERE / "pyproject.toml").open("rb") as f:
        pyproject = tomllib.load(f)
    dists = _installed_distributions()
    watched = (*WATCHED_PACKAGES, _project_name())
    rows = []
    for name, dist in sorted(dists.items()):
        raw = dist.read_text("direct_url.json")
        direct_url = json.loads(raw) if raw else None
        path = local_editable_path(direct_url)
        if name not in watched and path is None:
            continue
        line = f"{name:<16} {dist.version:<12} {classify_direct_url(direct_url)}"
        if path is not None:
            reqs = find_requirements(pyproject, name)
            line += f" [{git_state(path)}; requirement {satisfies(reqs, dist.version)}"
            line += f" ({'; '.join(reqs)})]" if reqs else "]"
        rows.append(line)
    print("Package status:")
    for row in rows:
        print(f"  {row}")
    for name in watched:
        if name not in dists:
            print(f"  {name:<16} (not installed)")
    print(f"UV_NO_SYNC: {os.environ.get('UV_NO_SYNC', 'not set')}")
    _print_pythonpath_note()


def _print_pythonpath_note() -> None:
    """Warn if PYTHONPATH is set: the imported project code can then differ from the editable install."""
    if not os.environ.get("PYTHONPATH"):
        return
    project = _project_name()
    try:
        spec = util.find_spec(project.replace("-", "_"))
        imported = spec.origin if spec else "not importable"
    except (ImportError, ValueError):
        imported = "not importable"
    print(
        f"NOTE: PYTHONPATH is set; {project} is imported from {imported}, which can differ from the "
        "editable install listed above."
    )


def task_deps_remote() -> None:
    """Reset the environment to the locked remote versions (PyPI / git) and show the status."""
    _sync()
    task_deps_status()


def task_deps_local() -> None:
    """Like deps_remote, then overlay the checkouts in UV_LOCAL_EDITABLES as editable installs."""
    _sync()
    paths = parse_local_editables(os.environ.get("UV_LOCAL_EDITABLES"))
    if not paths:
        print("UV_LOCAL_EDITABLES is empty; nothing to overlay.")
    to_install, notes = select_editables(paths, _project_name(), _installed_distributions())
    for note in notes:
        print(note)
    for name, path in to_install:
        print(f"install {name} as editable from {path}", flush=True)
        _uv("pip", "install", "--python", sys.executable, "--no-deps", "-e", str(path))
    task_deps_status()
    if not os.environ.get("UV_NO_SYNC"):
        print(
            "\nWARNING: UV_NO_SYNC is not set. The next `uv run` resets the environment to the lock and drops the "
            "local overlay. Set UV_NO_SYNC=1 (see .envrc.example)."
        )
