# Group-level observation history overrides - issue #127

## Goal

Allow a group to override each term's history length and flattening independently.
Preserve existing defaults, per-term buffers, sample ordering, reset behavior, and
concatenation. Do not modify the caller's configuration.

Worktree: `agxcave-group-history-overrides_127`.
Branch: `feature/group-history-overrides_127`, tracking its matching origin branch.
Investigated and implemented against base `83dca991`.

## Findings

- `ObservationGroupCfg` currently defines only `concatenate_terms` and
  `enable_corruption`; term discovery explicitly excludes those names.
- `ManagerBase.__init__()` deep-copies the configuration before `_prepare_terms()`.
  Overrides can safely modify these copied term configs; no second copy is needed.
- `_prepare_terms()` validates/resolves each active term before calling
  `_ObservationTerm.create()`. Apply overrides before validation and construction.
- `_ObservationTerm` and `ObservationHistory` already own sampling, shape inference,
  buffering, and rejection of lengths below one. They need no new behavior.
- Group shape compatibility checks can remain as implemented. Different stacked
  lengths remain incompatible with concatenation unless overridden consistently.
- Configuration restoration needs a small integration fix: `ConfigBase.from_dict()`
  calls `update_class_from_dict()`, which currently rejects `None -> int` and
  `None -> bool`. Reproduced both failures using the existing scalar-update code.
  SB3 playback uses this path for saved environment settings and CLI overrides.

## Implementation Steps

- [x] Add `num_steps: int | None = None` and `flatten_history: bool | None = None`
  to `ObservationGroupCfg`, with docstrings explaining independent precedence.
- [x] Exclude both fields from observation term discovery.
- [x] After identifying an active term, apply each group setting when it is not
  `None`, before term validation, callable resolution, and runtime construction.
  Use explicit `is not None` checks so `False` and invalid zero are not ignored.
- [x] Keep history length validation on resolved values in the existing history
  constructor. A valid group length may replace an invalid per-term length.
- [x] Add narrow annotation-aware support for optional scalar restoration in the
  shared config loader, reusing its existing annotation-resolution machinery.
  Preserve other type checks; do not accept arbitrary values merely because the
  current field is `None`, or duplicate loading logic in the group config class.
- [x] Add compact regression coverage using existing observation test helpers and
  config conversion tests. Keep existing FIFO/reset/image tests as regression coverage.
- [x] Update `docs/observation_history.md` with group examples and precedence, and
  add `changes/feature-group-history-overrides_127.md` under the release-fragment policy.
  Apply the file-header policy to edited files and retain required third-party notices.
- [x] Run focused verification and record results before preparing the MR.

## Decisions and Options

The issue settles the behavioral choices; no further author clarification is needed.
The recommended implementation is direct resolution in the observation manager,
which owns group configuration and already iterates copied term configs.

- Each setting overrides independently: `None` preserves the term value. A group
  `num_steps=1` overrides longer term histories; `flatten_history=False` is explicit.
- Group values override even explicit term values. Other groups and caller-owned
  configs remain independent.
- Apply settings before runtime term creation; retain one buffer per term. There
  is no second history buffer or history operation after group concatenation.
- Keep the term ordering and existing initialization/reset paths untouched.
- Reuse existing validation rather than add a separate history-length rule.
- For config loading, a narrow shared-loader fix is recommended. Leaving it alone
  would limit the feature to configurations whose fields were already populated;
  group-specific `from_dict()` handling would duplicate shared conversion behavior.
- SB3 image-channel stacking belongs to issue #129 and is outside this change.

## Verification

Use a small matrix covering distinct acceptance requirements, not every combination:

| Case | Required assertions |
| --- | --- |
| Both group settings unset | Existing distinct per-term settings and outputs are preserved. |
| Both group settings set | Explicit term values are overridden; `False` produces stacked output; verify values, shapes, spaces, and concatenation order. |
| Length-only override | Length changes on every active term; individual flattening settings remain. |
| Flattening-only override | Flattening changes on every active term; individual lengths remain. |
| Invalid resolved lengths | Group zero/negative lengths and an unoverridden invalid term are rejected; a valid group override replaces an invalid term length. |
| Configuration ownership | Caller group/term values remain unchanged; another manager/group is unaffected. |
| Configuration restoration | Load integer/boolean settings from `None` defaults, restore saved YAML/config values, reset settings to `None`, and preserve invalid-type rejection. |

Prefer extending existing helpers and parameterizing only meaningful cases. Do not
duplicate tests for deque mechanics, reset padding, or policy behavior.

Planned checks: focused observation manager/history and configuration conversion
pytest, scoped Ruff check/format, `git diff --check`, and focused Pyright comparison
against the same main baseline/interpreter. Source AGX before pytest and include
the existing headless lifecycle regression; no new training or GUI test is needed.
The user retains the final full-suite run unless they request otherwise.

### Results

- 95 focused tests passed in 120.90 seconds across observation history/manager,
  configuration conversion/helpers, and environment lifecycle, including the
  existing native headless reset/step/close regression.
- Added 13 cases in five functions: five independent/default/one-step override
  cases, two concatenation/precedence cases, three invalid-length cases, one YAML
  restore/reset case, and two optional-scalar invalid-type cases. No existing
  tests were removed.
- Scoped Pyright: zero errors/warnings in the five changed Python files. The
  identical-interpreter baseline reports five AGX typing diagnostics in its native
  lifecycle test; no diagnostics are introduced by the feature.
- The initial test attempt used uv-selected Python 3.12.15, which the installed
  AGX 2.42.3.0 bindings reject. Recreated only this worktree's `.venv` with the
  installed Python 3.12.10 and `uv sync --locked --extra learn`; all locked
  dependencies and the lockfile are preserved. Use an exact compatible interpreter
  rather than a generic `--python 3.12` selector for this AGX installation.
- Ruff check and format check passed for all five changed Python files;
  `git diff --check` passed.
- The user retains the full-suite run for the final commit candidate.

Implementation is ready for review. Nothing has been staged, committed, or pushed.
Main and the issue #129 worktree were not modified.
