# Developer Guidelines

## Code Review prerequisites

Before committing to code review, please make sure
- Tests run with no failures
- There are no linting and formatting issues from ruff
- There are no pyright errors - see [pyright](###pyright) below
- No more `# type: ignore` or other ignores are introduced, and if one is then there is a comment explaining the reason - use very rarely!
- There is a high-level description of what this MR adds in its own Markdown file under `changes/`, following [Releaselog entries](#releaselog-entries) below

We also encourage asking Codex, Claude or other LLM to perform code review before human code review takes place.

## Releaselog entries

Do not edit `releaselog.md` directly for merge requests. Each MR must add its own Markdown file under `changes/`, with a unique filename based on the branch name. Replace `/` with `-`: for example, branch `fix/interactive-scene` uses `changes/fix-interactive-scene.md`. Add a distinguishing suffix if needed to keep the filename unique.

The file must contain the entry exactly as it should appear in `releaselog.md`, including the two leading spaces before top-level list bullets and the indentation of any nested bullets or continuation lines. Do not add a heading or wrap the entry in a code fence. For example, the file contents could be:

```markdown
  - Fix interactive scene updates.
```

## Running tests, linting and formatting

### With UV
```bash
uv run pytest
uv run ruff check
uv run ruff format
```

### From within conda or Python venv
```bash
pytest
ruff check
ruff format
```

### Pytest commandline parameters

```bash
uv run pytest -n 5 --dist=loadscope
```

Pytest uses five worker processes by default from `pyproject.toml`. Override this with
`-n N` for a different worker count, or `-n 0` to run serially.
`--dist=loadscope` groups test functions by module and test methods by class.

### pyright
```bash
# You must run `uv sync --extra learn` to get the correct project-wide count
uv sync --extra learn
uv run pyright
```

When fixing pyright errors you should
- not introduce Any - that goes againts the purpose of typing
- not introduce `# type: ignore` or `pyright: ignore`, but if you absolutely have to then add a comment explaining the reason
- try hard not to introduce an assert, and if you do - add an explanation, e.g. `assert False,  "we always want to fail here"`

## Code Reviews

When performing Code Reviews these are things to look for

- That [the prerequisites](#code-review-prerequisites) of code review are met
- That tests are triggering the close callchain to prevent memory leaks, see [close callchain in pytest](./architecture.md#close-callchain-in-pytest) for more info.
- That `# type: ignore` or `pyright: ignore` are not introduced, and if they are there is a comment explaining the reason

## Upgrading AGX

When upgrading AGX there is typically also an upgrade of the dependency OpenPLX, which may have breaking Python API changes, naming changes, or .openplx changes.

The typical workflow for solving is:

0. Activate the target AGX version, i.e. `agxViewer --version` must show the target AGX version.
1. Determine which source OpenPLX version and target version are, e.g. in [AGX Changelog](https://www.algoryx.se/documentation/complete/agx/tags/latest/doc/UserManual/source/changelog.html)
2. Download OpenPLX migration files from OpenPLX repository for the version range in 1 into `_spec/openplx-migrations`
3. Example prompt: "Create a OpenPLX migration file using _spec/openplx-0-26-7-to-0.30.3.md as template, then perform the migration from OpenPLX `<source version>` to `<target version>`"
