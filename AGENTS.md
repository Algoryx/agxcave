# Agent Instructions

AGXCave is a Python package for AGX Dynamics-based robotics simulation and learning workflows.

## Setup

- If there is not a .venv use `uv sync --extra learn` to create it. If it fails, read [docs/getting_started.md](docs/getting_started.md) to help user setup correctly.
- If uv is not executable, suggest that user installs it, see [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

## Development

- Keep changes scoped to the package, scripts, tests, or docs relevant to the task.
- Follow the existing CLI and configuration patterns in `agxcave/cli`, `scripts/`, and `pyproject.toml`.
- Do not commit generated experiment outputs from `logs/`, `outputs/`, `wandb/`, or profiling artifacts unless explicitly requested.
- Create tests for all new features
- Never remove tests without asking

## Checks

If there is not an AGX_DIR environment variable set then AGX has not been source:d and pytest will fail, tell user to source the local AGX Dynamics environment.

Run the ruff check and format from [docs/developer_guidelines.md](docs/developer_guidelines.md) before handing off code changes:

```bash
uv run ruff check
uv run ruff format
```

Run `uv run pytest` but ask user first because they take some time, use -k flag when there is an appropriate test that was changed or created.


## Releases

To prepare a release

1. Make sure releaselog contains entry for the next release, it should be x.x.x-SNAPSHOT where x.x.x is a non-existing git tag.
2. Remove the -SNAPSHOT from releaselog.
3. Update version in pyproject.toml and run uv sync --learn
4. Commit with message "Prepare release x.x.x" where x.x.x is the actual version.
5. Tag the new version
6. Tell user to push
