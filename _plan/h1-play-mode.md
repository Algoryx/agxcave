# H1 playback configuration

## Goal

Give H1 policy playback a fixed task-owned evaluation profile through the shared
`play_mode()` hook. Keep training behavior and model archives unchanged.

Status: task profile implemented and checked after the shared infrastructure was
committed as `26d52f93` on `feature/task-owned-play-mode`. On 2026-11-13 Nikia
selected the 0.54872-second endpoint for playback and the full forward command
range, including when evaluating intermediate checkpoints.

## Implementation steps

1. Expose only the starting gait period through
   `curriculums.vel_prog.params.initial_cycle_time`. `WalkingCurriculum` consumes
   it at construction, before observations are read. Missing values retain the
   legacy 0.64-second training start. Reject booleans, nonnumeric values and
   nonpositive/nonfinite periods at consumption to prevent invalid phase
   calculations. Store accepted integers/floats as a float.
2. Override `LocomotionEnvCfg.play_mode()`, call the base hook, set the period to
   0.54872 seconds and forward commands to [-1, 2] m/s, and disable advancement
   through the existing command `curriculum` switch. Retain `vel_prog` because
   observations and rewards need its phase. Keep random phase on reset and
   ordinary command sampling, including configured lateral/yaw ranges and timing.
3. Use the existing shared caller order: saved configuration before the hook,
   explicit Hydra overrides afterwards. Preserve unrelated saved settings and
   new training instances. Do not add an opt-out flag or infer checkpoint state.
4. Update playback documentation and the branch release fragment. Record the
   current other-task inventory in the framework audit without choosing their
   owners' numerical profiles or changing their behavior.

## Verification

- Existing tests cover unchanged training start, phase resets, and successful
  episode progression before command resampling.
- Add a real saved-config/explicit-override test with legacy missing parameters
  and instance isolation; do not change saved snapshot or model formats.
- Exercise real command/curriculum managers and `ManagerBasedEnv.reset` with the
  lightweight reset fixture: first phase, phase timing, command resampling, random
  reset phase, and repeated qualifying episodes with frozen period/ranges.
  Include an explicit 0.6-second override, above the training floor, so accidental
  period decay would be detected.
- Check invalid initial periods without constructing a simulator.
- Run focused gait and shared playback tests, scoped Ruff/format, diff checks and
  Pyright against the known three-error project baseline. No full H1 simulation,
  training, or visible playback is part of these checks.

Verification results:

- Naming/type review on 2026-11-18: replace the cast with runtime validation of
  numeric initial periods and normalize accepted values to float. Expanded the
  rejection test and added accepted integer/float cases. All 18 gait cases pass;
  scoped Ruff/format, Pyright (zero diagnostics) and whitespace checks pass.
- Focused gait/shared-playback batch: 54 passed, 1 expected skip in 17.07 s.
  H1 is skipped by the base-no-op compatibility check and covered by its own
  assertions. This adds three test functions / seven cases to the gait module.
- After the final parameter type annotation, all 11 gait cases passed again
  in 7.18 s. No physics simulation, rendering or model inference was run.
- Scoped Ruff check and formatting pass for all three changed Python files;
  `git diff --check` passes.
- Sourced project-wide Pyright analyzed 444 files and reported the same three
  existing errors as the framework commit, matched by path/rule/message.
  An initial check lacked the sourced SDK and was discarded; the sourced check
  identified a parameter-union annotation, corrected using the repository's
  existing `cast` convention. No type ignores or unrelated fixes were added.
- After the caller-review fixes, the focused playback/Hydra/H1 batch passed
  158 cases with one expected skip. Nikia subsequently reported completing the
  suggested visible H1 playback smoke runs through the main CLI and standalone
  SB3 script. Their terminal output was not captured in this chat.

## Decisions

- This profile selects evaluation conditions; it does not prove any checkpoint
  completed the curriculum. A known intermediate period/range can be overridden.
- Keep configured lateral/yaw ranges and resampling interval from the loaded run;
  registered defaults are +/-0.5 m/s, +/-1 rad/s, and 10 seconds respectively.
- H1 has no configured observation noise or randomization events to disable.
- Expose the required starting period only; do not add a generic curriculum stage
  schema or make every hard-coded training endpoint configurable for this change.
- Other task profiles remain separate owner decisions. The framework audit
  documents their active curricula, sampling, and inheritance exceptions.
