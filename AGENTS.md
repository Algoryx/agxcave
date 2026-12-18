# Agent Instructions

AGX Cave is a Python package for AGX Dynamics-based robotics simulation and learning workflows.

## Setup

- If there is not a .venv use `uv sync --extra learn` to create it. If it fails, read [Getting started](docs/guides/getting_started.md) to help user setup correctly.
- If uv is not executable, suggest that user installs it, see [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

## Plans and Specifications

- When asked to create a specification, write the spec to
  `_spec/<slug>.md` in this repo.
- When asked to plan a non-trivial change, write the plan to
  `_plan/<slug>.md` in this repo, the plan should include at least
  Goal, Implementation Steps, Verification, Decisions.
- Keep plan and spec files up to date as the implementation evolves; treat
  them as living design docs, not one-off scratch notes.

## Decision log

- Review `decision-log.md` before making a significant architectural or workflow decision.
- Do not modify `decision-log.md`; only the user records decisions there.

## Documentation

- Start at [Documentation](docs/README.md) for guides, concepts, and reference.
- Organize pages by purpose: `guides/` for workflows, `tutorials/` for
  complete lessons, `concepts/` for explanations, `reference/` for exact
  behavior and interfaces, `tasks/` for task documentation, and
  `development/` for contributor documentation.
- Keep the root README concise and `docs/README.md` as the central index.
  Update the index and incoming links when adding, moving, or removing pages.
- Give each topic one canonical home and link to it from related pages.
- When changing documentation or task catalogue inputs, follow
  [Documentation maintenance](docs/development/developer_guidelines.md#documentation-maintenance).
- When a code change makes docs or docstrings inaccurate or leaves out
  information readers need, update them. Keep the edit focused on that gap.

## Development

- Keep changes scoped to the package, scripts, tests, or docs relevant to the task.
- Follow the existing CLI and configuration patterns in `agxcave/cli`, `scripts/`, and `pyproject.toml`.
- Do not commit generated experiment outputs from `logs/`, `outputs/`, `wandb/`, or profiling artifacts unless explicitly requested.
- Create tests for all new features
- Never remove tests without asking

## Asset authoring

- Before adding an asset, read and follow [Asset authoring](docs/development/developer_guidelines.md#asset-authoring), which defines the asset authoring policy.
- If an exception to that policy appears necessary, stop, explain the limitation and alternatives, and wait for direction from the person requesting the work before implementing it. Adding configuration through existing interfaces does not require a pause.

## Configuration Ownership

- When adding a field to `XXXCfg`, handle the corresponding behavior in `XXX` or a clearly named base class that owns that config contract.
- Prefer explicit base-class methods for optional lifecycle contracts instead of scene-level ad hoc method discovery.
- Scene and manager classes should orchestrate configured objects, not own asset-specific semantics that belong in asset classes.

## AGX API Usage

- Prefer concrete AGX APIs over duck-typed compatibility helpers when AGX types are known.
- Do not broaden production code to support test-only fake shapes. Tests should use real AGX objects or fakes that implement the same AGX methods used by production code.
- Avoid defensive adapters for unsupported input forms unless the public API explicitly needs them.
- For AGX vectors, use `Vec3.length()`, `x()`, `y()`, and `z()` directly as appropriate.

## Pytest resource cleanup

- When creating or modifying pytest tests and fixtures, use `CleanupStack` from `agxcave.agxenvs.utils.cleanup` to register cleanup immediately after successfully constructing each owned AGX resource, before reset or other setup that can fail. See [Close Callchain in pytest](docs/reference/teardown.md#close-callchain-in-pytest).
- Register callbacks in acquisition order so dependent objects close before their simulation context. `CleanupStack` attempts all callbacks even when cleanup raises and preserves earlier failures in exception chains.
- Register cleanup for the highest-level owner: use `env.close()` for an environment and let it close its scene and assets. Fixture-provided resources remain the fixture's responsibility; tests close only resources they own.

## Checks

If there is not an AGX_DIR environment variable set then AGX has not been source:d and pytest will fail, tell user to source the local AGX Dynamics environment.

Run the ruff check and format from [Developer guidelines](docs/development/developer_guidelines.md) before handing off code changes:

```bash
uv run ruff check
uv run ruff format
```

Run `uv run pytest` unless user has opted out - they take about 75 sec in total. Prefer -k flag when there is an appropriate test that was changed or created to limit the time.

## Code guidelines

Use this both when generating code and reviewing code

- Add a short comment only to explain a constraint or workaround that a future maintainer needs to know and cannot infer from the code. Make it understandable without the task or conversation history.
- Follow the [file-header policy](docs/development/developer_guidelines.md#file-headers): remove personal author/contact and optional inspiration blocks when editing files, while preserving required third-party copyright and license notices.
- using getattr is discouraged, use only when absolutely needed. Specifically do not use for class attributes or instance attributes defined in `__init__`.


## Releaselog entries

For each pull request or merge request that affects users, write one brief entry under `changes/`. Follow the
[releaselog entry guidelines](docs/development/developer_guidelines.md#releaselog-entries) for content, naming, and format.

## Releases

To prepare a release

0. Make sure the local branch is up to date with `origin/main` (`git fetch` and `git status`). Otherwise stop the release process and tell the user.
1. Run `uv run python scripts/update_releaselog.py --dry-run` and check the printed entry. The version defaults to the latest x.x.x git tag with the patch number bumped; pass `--version x.x.x` to choose another non-existing tag. If the script reports invalid change files, show them to the user and fix their formatting before continuing.
2. Run `uv run python scripts/update_releaselog.py` (with the same `--version` if used). It adds a `x.x.x (YYYY-MM-DD):` entry with all `changes/*.md` files, in alphabetical order, at the top of `releaselog.md`, then `git rm`s the change files and stages `releaselog.md`.
3. Update the ## AGX Compatibility matrix in README.md
4. Update the external-dependencies entry for AGX Compatibility
5. Update version in pyproject.toml and run uv sync --extra learn
6. Commit with message "Prepare release x.x.x" where x.x.x is the actual version.
7. Tell user to push
8. Before tagging, check out the final merged `main` and verify that `changes/` contains only `.gitkeep`. MRs merged while the release was in review bring back their change files. If any are present, move their entries into the release's section in `releaselog.md` (the script refuses an existing version), `git rm` the files, and commit with the message "Add late changes to release x.x.x".
9. If the user confirms everything looks good, create an annotated tag on the final main commit with exactly the version in `pyproject.toml`. Copy the matching release section from `releaselog.md` verbatim into the tag message: start with `x.x.x (YYYY-MM-DD):`, followed by all release-note bullets, preserving their indentation and nested bullets. Include only that version's section. For example:

   ```text
   0.1.28 (2026-11-23):
     - Release AGX Cave under the BSD 3-Clause license.
     - GoFa: Lower the arm joints' controller damping.
   ```

10. Let the user push the tag themselves, as this will trigger the PyPi publish action automatically.
