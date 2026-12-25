# Repository instructions

empkins-io is a Python package for loading, converting, and synchronizing EmpkinS sensor data and providing datasets.
Source code lives in `src/empkins_io` (import as `empkins_io`), tests in `tests`, and examples and notebooks in
`examples`.

The dependency chain is BioPsyKit → empkins-io → empkins-macro → d03/d07 analysis repositories. Public API changes
here can break empkins-macro and downstream analyses. OpenVida must never become a required dependency of empkins-io.

## Environment

- Use the existing project environment in `.venv` of the main checkout (Python 3.11, extras `opencv` and `psg`, and
  the `dev` group installed). Do not create new virtual environments, conda environments, or tox/nox environments,
  and do not use `pip install`.
- Run every tool through uv without syncing: `uv run --no-sync <command>`.
- Never run a plain `uv sync`: it removes the extras from the environment. If dependencies really have to change,
  ask first. In the main checkout, edit `pyproject.toml` (or use `uv add`), run `uv lock`, and run
  `uv sync --locked --all-extras --group dev`. In a worktree, see below.
- The `notebooks` and `typing` groups are optional; preserve them by including their respective `--group` flags
  when syncing an environment that uses them. For dependency overlay tasks, set `UV_DEPS_SYNC_ARGS` as described
  below.
- Do not run `uv lock --upgrade` or bump dependency bounds unless the task asks for it.

### Git worktrees

A git worktree has no `.venv` of its own. Use the main checkout's environment and put the worktree's sources first on
the import path, otherwise the editable install imports the main checkout's code. Shell state does not persist between
tool calls, so prefix **every** command with all three variables in the same call:

```bash
export UV_PROJECT_ENVIRONMENT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv" \
  UV_NO_SYNC=1 PYTHONPATH="$(git rev-parse --show-toplevel)/src" && \
  uv run --no-sync pytest tests/test_empkins_io.py
export UV_PROJECT_ENVIRONMENT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv" \
  UV_NO_SYNC=1 PYTHONPATH="$(git rev-parse --show-toplevel)/src" && \
  uv run --no-sync poe ci_check
```

- Never omit a variable. Without `UV_PROJECT_ENVIRONMENT`, uv creates an empty `.venv` in the worktree. Without
  `UV_NO_SYNC=1`, nested `uv run` calls can sync, re-point the main environment's editable install at the worktree,
  and change installed packages. Without `PYTHONPATH`, the main checkout's code is imported.
- `poe format`, `poe lint`, and `poe test` work the same way.
- Never run `uv sync` or `uv add` in a worktree: with `UV_PROJECT_ENVIRONMENT` set they modify the main checkout's
  environment. `uv lock` only writes `uv.lock` and is safe.
- Dependency changes in a worktree (after asking first): edit `pyproject.toml`, run `uv lock`, and tell the user to run
  `uv sync --locked --all-extras --group dev` in the main checkout after merge.
- Verify the setup: `uv run --no-sync python -c "import empkins_io; print(empkins_io.__file__)"` (with the variables
  above) must print a path inside the worktree, and no `.venv` may appear in the worktree.

### Local dependency overlays

- In the main checkout, copy `.envrc.example` to `.envrc`, adapt `UV_LOCAL_EDITABLES` to the sibling checkout paths
  (colon-separated), and run `direnv allow`. `.envrc` is git-ignored; `UV_NO_SYNC=1` preserves the editable overlays.
- `uv run --no-sync poe deps_local` syncs to the lock and overlays already installed packages with the local editable
  checkouts listed in `UV_LOCAL_EDITABLES`.
- `uv run --no-sync poe deps_remote` restores the locked remote dependencies. Both sync tasks default to
  `--all-extras --group dev` and drop the `notebooks` and `typing` groups. To preserve other groups, set
  `UV_DEPS_SYNC_ARGS` to the complete argument list before running either task, for example
  `export UV_DEPS_SYNC_ARGS="--all-extras --group dev --group notebooks --group typing"`. The override replaces
  the default arguments; the tasks always supply `--locked` themselves.
- `uv run --no-sync poe deps_status` reports versions and sources, plus git state and requirement compatibility
  for local editable installs. With `PYTHONPATH` set, the imported package may differ from the installed
  distribution listed in the status.
- Never run `deps_local` or `deps_remote` inside a worktree: they sync the main environment. Do not bypass the guard.

## Commands

In a worktree, run each command with the variable prefix from "Git worktrees".

- Targeted tests first: `uv run --no-sync pytest tests/<file_or_folder>`
- Full test suite with coverage: `uv run --no-sync poe test`
- Format: `uv run --no-sync poe format`
- Format check: `uv run --no-sync poe format_check`
- Lint: `uv run --no-sync poe lint` (only checks E9, F63, F7, F82, NPY201)
- Optional full Ruff lint rules: `uv run --no-sync poe lint_strict`
- Same lint and format checks as CI: `uv run --no-sync poe ci_check`

Before finishing a task, run the relevant tests and `poe ci_check`, and report what you ran and the result.

## Code style

- Format and lint with Ruff (`ruff.toml`): line length 120, target Python 3.10. Do not add other formatters or linters.
- NumPy-style docstrings for all public functions, classes, and methods (checked by Ruff's `D` rules in strict lint).
- Use type hints for public APIs; support Python 3.10 by importing `Self` and newer typing helpers from
  `typing_extensions` where needed.
- Datasets use tpcp: preserve constructor parameters unchanged and build dataset indices using `create_index`.
  For tpcp algorithms, actions return `self` and store results in attributes with a trailing underscore.
- Add or update tests in `tests` for every behavior change. New regression tests must fail on main and pass with
  the fix. For changes intended to preserve results, commit a reference generator, run it on main and compare
  results with the changed code using a tolerance appropriate for macOS/Linux floating-point differences.
- Quantify any numerical or scientific result change with a small reproducible before/after example, pin the new
  results in tests, and explicitly flag the change to the user.
- Record user-facing changes and changes to numerical or scientific results under "Unreleased" in `CHANGELOG.md`.
  Until `CHANGELOG.md` exists on main (introduced by PR #26), do not create it; put the pending changelog entry
  in the PR description or report instead.

## Handoff between agents

- Keep a `HANDOFF.md` in the root of your worktree (it is git-ignored, never commit it).
- If it exists when you start, read it first and continue from there.
- Update it after each meaningful step and before you stop for any reason (finished, blocked, usage or rate
  limit): goal, what is done, what is open, decisions made and why, commands/tests run with results, next step.
- If you learn something that holds for the whole repository, propose an addition to `AGENTS.md` in your final
  report instead of editing it.

## Lanes

Every change goes through one of three lanes. When in doubt, take the stricter lane.

- **Direct to main:** only documentation, typos, comments outside `src`/`tests`, `AGENTS.md`, and `CHANGELOG.md`;
  no code in `src` or `tests`, no dependency changes. The orchestrator shows the diff and pushes to `main` only after
  explicit user approval.
- **Small PR:** a local change (roughly <= 3 files and <= 150 changed lines) with no change to the public API,
  dependencies, or numerical/scientific results. Draft PR, one reviewer, at most 3 review rounds.
- **Full PR:** everything else, in particular public API changes, changes to numerical or scientific results,
  dependency changes, and new algorithms. Draft PR, reviewer, and the change is explicitly flagged to the user.

## Git and pull requests

- Work only on your own feature branch (in a worktree). Never commit to, push to, or rebase `main`, except for a
  direct-to-main lane change that the user explicitly approved.
- Commit in logical chunks with imperative commit messages.
- Push your branch and open a pull request only when told to. Then use `git push -u origin <branch>` and
  `gh pr create --draft`; the PR description lists what changed and why, tests run with results, and open questions.
- This is a public GitHub repository (`empkins/empkins-io`). PRs, issues, commits, and test data must contain no
  participant data, internal study results, or unpublished paper names. Use synthetic data for new tests.
- Never merge PRs, mark them ready for review, force-push, or delete remote branches.
- Never commit generated files (`coverage.xml`, `.coverage`, `htmlcov`, `build`, `dist`, `sdist`, `.ipynb_checkpoints`)
  or `HANDOFF.md`.
- Stage explicit paths instead of using `git add -A`; check `git show --stat` before pushing.
- On macOS, use `sed -i ''` for in-place edits.
