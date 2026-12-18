# Developer Guidelines

## File headers

Do not add personal author names, email addresses, or optional "inspired by" comment blocks. Remove these blocks when editing existing files. Use a concise module docstring where it helps explain the module's purpose.

Preserve copyright and license notices belonging to copied or adapted third-party code. If provenance is unclear, investigate before removing those notices.

## Code Review prerequisites

Before committing to code review, please make sure

- Tests run with no failures
- There are no linting and formatting issues from ruff
- There are no pyright errors - see [pyright](#pyright) below
- No more `# type: ignore` or other ignores are introduced, and if one is then there is a comment explaining the reason - use very rarely!
- If the pull request or merge request affects users, it has one brief [releaselog entry](#releaselog-entries) under `changes/`

We also encourage asking Codex, Claude or other LLM to perform code review before human code review takes place.

## Asset authoring

For all new assets, define as much of the model and behavior as possible in the corresponding `.openplx` files. Reuse existing Python configuration interfaces and introduce as little new Python code as possible.

For robot assets, use the existing `Articulation` configured through `ArticulationCfg`. Only subclass `Articulation` when absolutely necessary because the required behavior cannot be expressed through OpenPLX and the existing configuration interfaces.

The `Articulation` requirement applies only to robot assets. All other assets follow the OpenPLX and minimal Python policy above using their existing configuration interfaces.

## Releaselog entries

If a pull request or merge request includes changes users will notice or need to know about, write exactly one Markdown file under `changes/`. If the changes are confined to the project's tests, CI, or internal refactoring, summarize them in the request's description.

If the request already has a change file, update it. When creating a change file, use the branch name with `/` replaced by `-`. For example, `fix/invalid-first-camera-frame` uses `changes/fix-invalid-first-camera-frame.md`. Add a suffix only if another request already uses that filename.

Reserve edits to `releaselog.md` for release preparation, when the release script collects the change files.

Write in the present tense using a neutral, professional tone. Focus on the affected feature or component and describe what users can now do or what now works correctly. Avoid addressing the reader directly (“you”, “your”) or referring to the authors (“we”, “our”).

Use active or passive voice, whichever makes the entry clearer and more concise. Avoid commit-style commands such as “Add support for…” or “Fix…”. Reserve the imperative for migration steps that users need to take.

| Avoid | Prefer |
| --- | --- |
| Fix parallel LeRobot collection with a custom `--dataset-root` directory. | LeRobot datasets can now be collected in parallel with a custom `--dataset-root` directory. |
| You can now pause and resume teleoperation. | Teleoperation can now be paused and resumed. |
| We added support for AGX 2.50. | AGX Cave now supports AGX 2.50. |
| Fix invalid camera frames after reset. | `CameraSensor` now returns a valid frame on the first read after reset. |

Aim for one or two short bullets. Use more when the request has several distinct changes users need to know about. Use nested bullets for related details, such as migration steps.

The file must contain the entry exactly as it should appear in `releaselog.md`, including the two leading spaces before top-level list bullets and the indentation of any nested bullets or continuation lines. Do not add a heading or wrap the entry in a code fence.

For example, the file contents could be:

```markdown
  - `CameraSensor` now returns a valid frame on the first read after reset.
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

### Pytest with Python 3.14.4

If pytest fails under Python 3.14.4, try a newer Python 3.14 patch release,
provided your AGX build has Python 3.14 bindings. Python 3.14.0–3.14.4 used an
incremental garbage collector that was reverted in 3.14.5 following reports of
significant memory pressure; see the
[Python release notes](https://docs.python.org/3.14/whatsnew/3.14.html#notable-changes-in-3-14-5).

For example, select Python 3.14.5 and rerun the tests:

```bash
uv sync --python 3.14.5 --extra learn
uv run pytest
```

Keep Python's major/minor version matched to AGX.

### Pytest commandline parameters

```bash
uv run pytest
```

Pytest uses the default `load` scheduler with five worker processes and
`--maxschedchunk=1` from `pyproject.toml`, so expensive tests can be distributed
between workers in smaller batches. Override the worker count with `-n N` for a
different worker count, or `-n 0` to run serially.

The optional `--dist=loadscope` scheduler groups test functions by module and test
methods by class; `--maxschedchunk` has no effect with this scheduler.

### Tests that require a GPU

Use `@pytest.mark.requires_gpu` for tests or individual parameterized cases
that require AGX rendering. Pytest checks marked cases before fixture setup.
Use `-m "not requires_gpu"` to deselect marked cases.

For conditional rendering, call `gpu_test_support.require_gpu(request.session)`
before starting the renderer. The task-space fixtures do this when `--view-agx`
enables rendering. Set `NO_GPU=1` to skip rendering cases without starting a
probe. Leave `NO_GPU` unset to enable GPU detection.

On Linux, pytest probes the AGX renderer in a memory-capped systemd user scope.
On Windows, the probe runs in a Job Object that limits committed process memory
and cleans up the probe processes on timeout. Both platforms share the result
across local workers. An unavailable or failed probe skips rendering cases by
default. Set `AGXCAVE_REQUIRE_GPU_TESTS=1` on GPU CI to fail them instead. With
`--run-rendering-tests`, a known-working graphics environment can run the tests
when a capped probe is unavailable, including on macOS. This option preserves
the result of a probe that ran and failed. `NO_GPU`
takes precedence over both settings.

### pyright
```bash
# You must run `uv sync --extra learn` to get the correct project-wide count
uv sync --extra learn
uv run pyright
```

When fixing pyright errors you should

- not introduce Any - that goes against the purpose of typing
- not introduce `# type: ignore` or `pyright: ignore`, but if you absolutely have to then add a comment explaining the reason
- try hard not to introduce an assert, and if you do - add an explanation, e.g. `assert False,  "we always want to fail here"`

## Code Reviews

When performing Code Reviews these are things to look for

- That [the prerequisites](#code-review-prerequisites) of code review are met
- That tests are triggering the close callchain to prevent memory leaks, see [close callchain in pytest](../reference/teardown.md#close-callchain-in-pytest) for more info.
- That `# type: ignore` or `pyright: ignore` are not introduced, and if they are there is a comment explaining the reason

## Documentation maintenance

Update canonical references and affected examples when changing commands or
configuration. Keep the tables in [the documentation README](../README.md) current when adding or moving pages, and
update documentation data-file entries in `pyproject.toml` for new directories.

The pytest suite checks local documentation links, heading anchors, and whether the task catalogue is current and has screenshots.
Failures report the affected links or tasks and how to fix them.
For a quick link check without AGX, run `python3 scripts/check_docs.py`.
External URLs are not checked.

Use relative links for pages and images installed together under `share/agxcave`.
Use public GitHub links when readers need to view files outside that installed tree.

### Task catalogue and screenshots

From your local checkout, edit task summaries in [`docs/tasks/descriptions.toml`](../tasks/descriptions.toml), then
regenerate the [catalogue](../tasks/catalogue.md) after changing task registrations,
configurations, or bundled policies. Property tables are read from resolved task
defaults without starting a simulation:

```bash
uv run python scripts/generate_task_catalogue.py --screenshots
uv run python scripts/generate_task_catalogue.py --check
```

The generator discovers bundled tasks and SB3/LeRobot policies under `pretrained/<task ID>/<framework>/`.

 Run with AGX sourced and Git LFS assets fetched.
`--screenshots` captures missing images using each task's configured camera and
initial reset state. Use `--refresh-screenshots`
after scene or camera changes, or omit capture flags to reuse existing images.

To refresh only one task's screenshot while regenerating the full catalogue, pass
its task ID. Without a task ID, `--refresh-screenshots` refreshes all tasks:

```bash
uv run python scripts/generate_task_catalogue.py --refresh-screenshots agxcave/BucketFilling-Easy-v0
```

`--check` reports stale Markdown and missing screenshots without writing files.

Commit the generated Markdown and `docs/tasks/screenshots/*.png` so readers can
browse the catalogue without AGX. Detailed task guides remain hand-written.

## Upgrading AGX

When upgrading AGX there is typically also an upgrade of the dependency OpenPLX, which may have breaking Python API changes, naming changes, or .openplx changes.

The typical workflow for solving is:

0. Activate the target AGX version, i.e. `agxViewer --version` must show the target AGX version.
1. Determine which source OpenPLX version and target version are, e.g. in [AGX Changelog](https://www.algoryx.se/documentation/complete/agx/tags/latest/doc/UserManual/source/changelog.html)
2. Download OpenPLX migration files from OpenPLX repository for the version range in 1 into `_spec/openplx-migrations`
3. Example prompt: "Create a OpenPLX migration file using _spec/openplx-0-26-7-to-0.30.3.md as template, then perform the migration from OpenPLX `<source version>` to `<target version>`"
