# H1 playback configuration

## Goal

Give H1 policy playback an explicit, fixed evaluation configuration using a
task-owned `play_mode()` hook, following Isaac Lab's develop-branch design.
Use the mature gait period and velocity range without changing model archives
or training checkpoint serialization.

Status: historical proposed design; implementation and tests have not started.

November 13 scope: the user requested the shared playback infrastructure first,
with all task-owned numerical/profile choices deferred. The base hook and callers
are implemented on `feature/task-owned-play-mode`; H1 behavior is unchanged
in that MR. The steps below remain a future task-owner proposal.

November 12 update: the framework audit has been revalidated against fetched main
(`4c766314`); see its November proposal for the current contract/caller scope.
The user has **not accepted** the mature H1 period/range as universal playback
defaults and raised the intermediate-checkpoint mismatch. Choosing a fixed mature
profile does not demonstrate that a model completed training's curriculum.
The mature-profile choice and `--use-training-config` flag below remain proposals,
not implementation requirements. Trenching's configured-difficulty freeze was
accepted separately. No production changes have been made.

Scope update (2026-10-16): the framework audit found other task families and
inference callers affected by fresh curriculum initialization. This document
remains the H1 sub-plan; see [curriculum-playback-audit.md](curriculum-playback-audit.md)
for the expanded findings and proposed scope before implementation.

## Findings

- `WalkingCurriculum` currently initializes its gait period to 0.64 seconds.
  Training reduces it toward 0.54872 seconds while expanding forward velocity
  commands toward [-1.0, 2.0] m/s.
- Playback constructs a new environment, so it currently starts with that
  initial curriculum state. Restoring startup `env.yaml` does not recover
  curriculum progress accumulated during training.
- H1 observations and rewards obtain their phase from `vel_prog`. Removing
  that term would break phase calculation. Its existing command `curriculum`
  flag can disable progression while retaining the phase provider.
- The packaged H1 checkpoint's matching training log finished at 0.54872
  seconds and the full velocity range. This supports the mature configuration
  for that policy; it does not establish the state of arbitrary checkpoints.

## Implementation Steps

1. Add an explicit `ManagerBasedEnvCfg.play_mode()` lifecycle method. Initially
   the base implementation is a documented no-op, keeping unrelated tasks'
   behavior unchanged. Task configurations own their playback overrides.
2. Expose the H1 curriculum's initial/minimum gait periods and backward/forward
   velocity endpoints through the existing `CurriculumTermCfg.params` contract.
   `WalkingCurriculum` reads them at construction, before the first observation.
   Keep current training defaults: 0.64 / 0.54872 seconds and -1.0 / 2.0 m/s.
3. Override `LocomotionEnvCfg.play_mode()` to call the base method, initialize
   the gait at the configured minimum period, set the forward-command range
   to the configured endpoints, and disable curriculum advancement. Retain
   `vel_prog`, phase randomization on reset, and normal command resampling.
4. In SB3 playback, use this order:
   registered config -> saved env.yaml -> play_mode -> explicit Hydra overrides
   -> existing playback CLI overrides -> environment construction.
   Do not apply the hook in a generic config parser used by training or
   teleoperation. Do not change the existing saved-env loading decision.
5. Add `--use-training-config` to skip the playback hook when users explicitly
   want the restored training configuration. This restores startup settings,
   not checkpoint curriculum progress. Explicit Hydra overrides also allow
   selecting a known period for an intermediate checkpoint.
6. Document the playback contract and the intermediate-checkpoint limitation.

## Verification

- Training still starts at 0.64 seconds with progression enabled, expands its
  ranges after qualifying episodes, and stops decaying at the configured floor.
- Playback initializes the actual curriculum object at 0.54872 seconds and
  produces phase observations using that period from its first episode.
- Successful episodes and resets do not change playback's period or ranges;
  resets still randomize the phase offset.
- Legacy saved env.yaml with startup settings does not undo the playback
  profile. Explicit overrides win, and --use-training-config skips the hook.
- Config instances remain independent: playback does not mutate subsequent
  training configurations or shared class defaults.
- Other tasks retain their existing configuration through the base hook.
- Run focused gait/command/playback tests after user approval, then lint and
  format the changed files. Ask separately before any visible simulator check.

## Decisions

- The task configuration owns the evaluation profile; the CLI invokes it.
- Select the mature H1 period for normal playback. This does not infer or
  restore the exact training state of an arbitrary model.zip.
- Keep gait phase generation in its current owner for this fix. Separating it
  from the curriculum would be a distinct refactor.
- No changes to SB3 ZIP contents, train/save/resume paths, physics timestep,
  render interval, video capture, or unrelated tasks' noise/randomization.
- Initial H1-only caller scope is superseded by the framework audit. Review
  SB3/LeRobot playback and training-video evaluation together before choosing
  the implementation scope.

## References

- Isaac Lab base hook:
  https://github.com/isaac-sim/IsaacLab/blob/develop/source/isaaclab/isaaclab/envs/manager_based_rl_env_cfg.py
- Isaac Lab velocity-task override (Viktor's example):
  https://github.com/isaac-sim/IsaacLab/blob/develop/source/isaaclab_tasks/isaaclab_tasks/core/velocity/velocity_env_cfg.py
- Official inference example calling the hook before environment creation:
  https://isaac-sim.github.io/IsaacLab/develop/source/how-to/policy_inference_in_usd.html
