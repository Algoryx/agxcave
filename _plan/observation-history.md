# Observation history - issue #111

## Goal

Provide optional recent observations to controllers through the normal observation
interface, configured in simulation seconds. A requested 0.1 s window must span
at least 0.1 s between the oldest and current recorded samples after warm-up.
Preserve existing task inputs when history is disabled.

## Implementation Steps

- [x] Compare the observation manager, environment lifecycle, controller consumers,
  wrappers, and configuration serialization with the Isaac Lab reference.
- [x] Implement per-term duration and optional group override in the configuration
  owner and ObservationManager, with bounded per-term ring storage.
- [x] Integrate explicit sampling at environment reset/control steps and direct
  controller queries, and reset separate collection policy observation managers.
- [x] Update spaces and SB3/SafeRL tensor conversion; support flattened concatenated
  LeRobot history and reject unsupported dataset layouts explicitly.
- [x] Document the contract and add changes/feature-observation-history.md.
- [x] Review and consolidate regression coverage to 31 new functions / 44 cases.
- [x] Run focused runtime, lint/format, diff, and matching-main typing checks.
- [ ] Record the user's final full-suite result for the exact commit candidate.
- [ ] Commit/push and prepare the MR when instructed.

## Decisions

1. Configure history_duration in seconds: term default 0.0 disables history;
   group default None preserves individual settings. A non-None group duration
   overrides term duration and flattening, including zero to disable all history.
2. Include current. Resolve ceil(duration / step_dt) + 1 samples, correcting
   floating-point ratios near positive integers and retaining at least two samples
   for any positive duration. Thus 0.1 s at 0.02 s intervals uses six samples;
   0.1 s at 0.03 s intervals uses five and spans 0.12 s. No interpolation.
3. Use explicit compute(update_history=True) sampling, gated by actual simulation
   timestamps and at least step_dt since the last recording, with floating-point
   tolerance. Reads, HUD inspection and construction probes do not record samples.
   Do not reconstruct missed measurements; larger gaps can produce a longer span.
4. Return oldest to newest, current recorded sample last. Flatten each term before
   concatenating by default; support stacked and dictionary layouts when shapes
   are compatible. Enabled terms use (1, *features); scalars use (1, 1).
5. Store owned, detached samples after noise. Preserve inferred dtype/device and
   reject runtime changes to shape/dtype/device. Returned history does not alias
   ring storage; declared history spaces reflect inferred shapes/dtypes.
6. Reset clears old-episode history and stateful observation terms. Repeat the
   first recorded sample into missing slots; those entries are padding, not genuine
   pre-episode measurements. Rewinding time requires manager reset.
7. Policy-controlled LeRobot collection owns a separate observation manager.
   Supply an explicit policy_reset callback at episode start to clear its history.
   Keep support for ordinary stateless policy callables.
8. Fix optional scalar configuration restoration so None defaults and subsequent
   integer/float overrides work for saved history settings and playback overrides.
9. Keep one native headless lifecycle regression. Retain distinct behavior tests
   and representative parameter classes; remove overlap and unrealistic numerical
   extremes. Strengthen group isolation, stacked concatenation and wrapper order
   assertions rather than adding more cases.
10. Existing checkpoints require their original input contract. History does not
    automatically add temporal image encoding to every backend; LeRobot dataset
    conversion currently requires flattened concatenated history.

## Verification

Base revision: origin/main at 9fcbc949 when implementation began.
Use this worktree's Python 3.12.10 and AGX Dynamics 2.42.3.0 environment.

- New coverage: 28 history-test functions / 39 cases; 2 configuration-test
  functions / 4 cases; 1 collector-test function / 1 case. Total: 31 / 44.
- After consolidation: 133 focused tests passed in 30.11 seconds across observation
  manager/history, config helpers/restore, environment reset, SB3 wrappers, LeRobot
  collector/environment/entry point, and sensor timing tests. This includes a real
  headless Franka reset/step/no-action sampling/reset/close check.
- Scoped Ruff check and format check passed for all changed/new Python files;
  git diff --check passed.
- Focused Pyright comparison uses the same interpreter/dependencies/AGX setup
  for the feature and a main Python-source snapshot. No introduced diagnostics:
  both have three existing errors (two utils/dict.py return types and one SB3
  wrapper Space indexing diagnostic).
- Previous full-suite report: 1610 passed, 1 skipped, 1 existing warning in
  519.14 seconds with five workers. That report predates the final optional-numeric
  override correction and test consolidation; do not present it as final validation
  of the exact commit candidate.
- The user will run the final full suite. No training, GUI/GPU verification, commit,
  push, or MR publication has been performed by the agent.

Keep generated reports and ignored local diagnostics out of the commit. The
contract remains subject to maintainer review; test results establish the selected
behavior, not an approval of the chosen semantics.
