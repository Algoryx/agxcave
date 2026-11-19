# Observation history - issue #111

## Goal

Implement Viktor's simplified observation history: a bounded deque per term,
configured by sample count, with sampling owned by the existing environment
lifecycle. This supersedes the duration-based implementation in commit 640026b5.

## Implementation Steps

- [x] Replace duration settings and group overrides with per-term
  `num_steps: int = 1` and `flatten_history: bool = True`.
- [x] Replace the tensor ring with `ObservationHistory` using `collections.deque`.
  Remove timestamps, duration rounding, update flags, and runtime tensor checks.
- [x] Initialize histories from processed observations and use their output shapes
  for dimensions and Gymnasium spaces. Check concatenation compatibility upfront.
- [x] Reset stateful terms and repeat-fill histories after the scene, sensors,
  other managers, and episode counters reset. Return initial cached observations
  without appending again.
- [x] Keep HUD reads passive. Adapt LeRobot idle collection and separate policy
  history to avoid duplicate initial samples or duplicate step computations.
- [x] Remove optional-scalar configuration changes that the old group duration
  override required. Update documentation and replace superseded tests.
- [x] Run focused tests, lint/format, and a typing comparison against main.
- [ ] User runs the final full suite before committing/publishing.

## Decisions

- Every term owns a history, including `num_steps=1`, which preserves original
  shape. Counts include current; outputs are oldest first, current last.
- History owns detached copies. Reset fills all slots from one processed sample.
- Review comment 3: history outputs do not alias stored samples, including for
  `num_steps=1`. Reading cached `observations` does not make another copy.
- Review comment 4: store each resolved term's config, history, shape, and dtype
  in `_ObservationTerm` under `_terms[group][name]`; derive public term properties
  from these records. Initialize metadata from the first processed sample and
  reset all states before evaluating any initial observations across groups.
- Review comment 5: use history's cloned `latest` sample for passive logging and
  remove `_current_obs`; retain `_obs_buffer` as the assembled-observation cache.
- Review comment 6: reject configured groups with no active terms for either
  concatenation setting. A group configured as `None` is skipped as before.
- Review comment 7: complete manager/helper/property annotations with a shared
  `GroupObservation` alias, use descriptive names, and remove stale comments.
  Preserve documentation of batch shapes, tensor ownership, and two-pass reset.
- Follow-up review, comment 1: `_ObservationTerm.create()` owns initial sampling,
  history filling, shape, and dtype. Records have regular, fully initialized
  dataclass fields; the manager no longer assigns their metadata afterward.
- Follow-up review, comment 2: derive the term shape from the processed sample
  and history settings without materializing `history.data` during construction.
- November 12 final validation review: restore the positive-length requirement
  in `ObservationHistory.__init__()`. Remove the `ObservationTermCfg.validate()`
  override and the observation manager's `term_cfg.validate()` call. The earlier
  relocation, committed in c145bfde, still recurses on preconstructed stateful
  terms through `cfg.func.cfg`, even before callable resolution. Keep existing
  environment config validation in `ManagerBasedEnv.__init__()` and generic
  validation unchanged. No resolver callback/partial is needed.
- In the same batch, use `first_shape` and compare remaining shapes only; clarify
  that concatenated group dimensions exclude batch while dictionary groups retain
  full term shapes. Remove decorative section headings from the observation
  manager while preserving behavioral/design comments.
- `compute()` always appends. `observations` and HUD logging read cached results.
  No clock or duplicate-call protection is maintained in the manager.
- History settings belong to terms only. Concatenation remains along the last
  dimension and requires all preceding dimensions to match.
- Normal action-driven environment steps compute after physics/sensor updates.
  Idle `step(None)` retains its existing cached-observation behavior; collection
  explicitly computes once when the environment reports `action_source="none"`.
- Separate collection policy history keeps its explicit episode-reset callback.
  The first action uses reset observations; later requests compute one new sample.
- Keep existing SB3/SafeRL tensor-space conversion and LeRobot flattened dataset
  support. Do not add temporal image encoding or backend features in this refactor.
- Replace tests for the removed duration, timestamp, override, and runtime-check
  contracts with compact deque, lifecycle, layout, space, and integration coverage.
- Review comment 2: built-in RGB/depth observations include the leading batch
  dimension. All Gym spaces describe a single sample, including dictionary terms.
  LeRobot image metadata excludes batch; conversion removes batch before CHW-to-HWC.

## Verification

Validated with this worktree's Python and AGX Dynamics 2.42.3.0:

- 114 focused tests passed in 29.55 seconds across observation manager/history,
  configuration helpers, environment lifecycle, SB3 wrappers, LeRobot collection,
  and sensor timing. Includes a real headless reset/step/idle/reset/close check.
- New feature coverage totals 16 functions / 25 parameterized cases: 22 history
  cases and 3 collector cases, replacing the previous 44-case design.
- Ruff check and format check passed for all 15 Python files changed from the
  main baseline; git diff --check passed.
- Focused Pyright comparison against the main source baseline at 9fcbc949, using
  identical dependencies and interpreter: one existing SB3 Space indexing error
  on both sides; no introduced diagnostics.
- The first run found a test-helper dtype promotion; corrected the helper and
  reran the focused checks successfully.

The user reported that the full suite passed for the simplified implementation
before these review fixes. Review comments are applied as separate local changes;
the user commits and publishes them.

Review comment 2 validation:

- 82 focused tests passed, including four built-in RGB/depth history cases across
  stacked/flattened layouts and two single-step LeRobot metadata/conversion cases.
- Updated existing camera and dictionary-space assertions to the batch convention.
- Ruff check/format and git diff --check passed.
- Scoped Pyright: zero errors/warnings in all six changed Python files, and zero
  in their five existing counterparts at the merged main baseline 4c766314.

Review comment 3 validation:

- 36 focused history/manager tests passed, including four returned-tensor mutation
  cases covering one-step/multi-step and flattened/stacked histories.
- Ruff check/format and git diff --check passed; Pyright reported zero diagnostics
  in both changed Python files.

Review comment 4 validation:

- 125 focused tests passed across history, manager, config, environment, wrappers,
  collection, and sensor timing, including headless lifecycle coverage.
- Added a regression proving one initial evaluation per term and that all term
  states across groups reset before any first-episode observation is evaluated.
- Ruff check/format and git diff --check passed; Pyright reported zero diagnostics
  in both changed Python files. `_current_obs` cleanup is handled separately in comment 5.

Review comment 5 validation:

- 47 focused history, manager, and environment tests passed.
- Extended existing mutation-isolation cases to `latest` for one-step/multi-step
  and flat/stacked histories. Extended the stateful/noise regression to confirm
  logging returns only the latest sample without evaluation or history updates.
- Ruff check/format and git diff --check passed; Pyright reported zero diagnostics
  in both changed Python files. No `_current_obs` references remain in Python code.

Review comment 6 validation:

- 50 focused manager/history/environment tests passed, including empty groups
  with concatenation on/off and a disabled `None` group alongside an active group.
- Ruff check/format and git diff --check passed; Pyright reported zero diagnostics
  in both changed Python files.

Review comment 7 validation:

- 128 focused tests passed across observation history, manager/config/environment,
  wrappers, LeRobot collection, and sensor timing after all seven review fixes.
- Ruff check/format and git diff --check passed. No new tests were needed for this
  annotation, naming, and comment cleanup.
- Pyright across all 16 Python files changed by the MR and their 15 counterparts
  at main baseline 4c766314: the same existing SB3 Space indexing error on both
  sides, with no introduced diagnostics.
- The user retains the final full-suite run after the review round. Changes for
  comment 7 are ready for a separate user-created commit.

Follow-up review, comment 1 validation:

- 50 focused history, manager, and environment tests passed.
- Existing regressions verify one initial observation evaluation per term, shared
  processed-sample metadata, and two-pass reset. Added an explicit assertion that
  initialization applies noise exactly once, without adding another test case.
- Ruff check/format and git diff --check passed; Pyright reported zero diagnostics
  in both changed Python files.

Follow-up review, comment 2 validation:

- 56 focused history, manager, and environment tests passed.
- Six factory cases compare inferred shape with actual one-step/stacked/flattened
  vector and image outputs, while prohibiting `history.data` access in creation.
- Ruff check/format and git diff --check passed; Pyright reported zero diagnostics
  in both changed Python files.

November 12 review batch validation (three comments together; validation relocation superseded below):

- 56 focused tests passed in 21.96 seconds across observation history, observation
  manager and configuration validation, using this worktree's Python 3.12.10 and
  installed AGX Dynamics 2.42.3.0. Includes real headless environment lifecycle
  coverage and the existing stateful-term reset/noise regressions.
- Updated the invalid-length test to cover zero/negative values through config
  validation after mutation, and through manager preparation before stateful
  construction. The initial test run exposed recursive validation of resolved
  stateful terms; ordering validation before shared resolution fixed it without
  changing generic config validation. The final ordering uses direct calls and
  preserves the original callable-resolution/noise-disabling order.
- Scoped Ruff check/format and git diff --check passed. Scoped Pyright reports
  zero errors/warnings in all three changed Python files, with dependency lookup
  using this worktree's interpreter outside the sandbox.
- The user committed this batch as c145bfde. The validation relocation is
  superseded by the final review below; the shape and comment cleanups remain.

November 12 final validation review:

- Restored the constructor length check and removed the config override/manager
  call exactly as requested. Updated the invalid-length tests to exercise the
  constructor directly and the manager with preconstructed stateful terms.
- Regression cases cover zero/negative lengths raising `ValueError` rather than
  `RecursionError`, and a valid preconstructed term initializing, advancing and
  resetting its history. The earlier tests only covered term classes that the
  manager constructed, so they missed the preconstructed case.
- 57 focused observation history, manager and config-validation tests passed in
  28.13 seconds with `uv run --no-sync pytest`, this worktree's Python 3.12.10,
  and installed AGX Dynamics 2.42.3.0. Includes headless environment lifecycle
  coverage. Scoped Ruff/format checks, Pyright (zero diagnostics), and
  `git diff --check` passed.
- This follow-up is uncommitted for the user. No branch/history changes were
  made; the final full-suite run remains with the user as established above.
