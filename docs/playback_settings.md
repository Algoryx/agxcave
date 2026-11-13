# Task-owned playback settings

Environment configurations inherit `ManagerBasedEnvCfg.play_mode()`. A policy
playback caller invokes this method before constructing the environment. A task
can override it to select its playback curriculum, commands, rewards, reset
distributions, and domain randomization settings.

The base method does nothing. Existing built-in tasks retain their configuration
and curriculum progression until their owners define a profile. This shared
infrastructure does not choose an initial or final curriculum stage, freeze all
curricula, or disable randomization automatically.

Ordinary users can run the same `agxcave play` command. They do not need to supply
all curriculum settings; a task's method provides its defaults. Explicit playback
overrides can change those defaults where the caller supports them.

## Implementing a task profile

Override `play_mode()` on the owning environment config, modify that instance in
place, and call `super().play_mode()`. The method returns `None`. The configuration
has been loaded, but there is no runtime environment or manager state to inspect.

For example, a locomotion task whose command config already exposes a curriculum
switch can freeze its configured gait/command progression while keeping the gait
phase provider and ordinary velocity-command sampling:

```python
def play_mode(self) -> None:
    super().play_mode()
    self.commands.base_velocity.curriculum = False
```

This example does not select a gait period or enlarge command ranges. Those are
separate task-owner choices. If a curriculum currently hard-codes a starting
value, expose it through that curriculum's configuration before selecting it in
the profile. The shared hook does not make hard-coded runtime values configurable.

Task owners should:

- Choose explicit evaluation conditions, including whether progression continues.
  Full command ranges can be a deliberate evaluation target even for an early
  checkpoint; they do not establish what that checkpoint mastered.
- Preserve curriculum objects that also provide runtime values needed by
  observations, rewards, terrain generation, or terminations. Disable progression
  through the owning curriculum's API rather than removing required providers.
- Select randomization deliberately. Reset sampling, observation noise, command
  resampling, and external perturbations need not share the same playback policy.
- Modify the relevant loaded fields rather than replacing whole configs with
  fresh task defaults, which can discard saved run settings.
- Preserve inherited easier variants, disabled terms, and per-instance isolation.
  Test the effective runtime behavior as well as the config values when adding a
  task-specific profile.

## Configuration precedence

SB3 PPO and SAC playback use this order:

1. Registered task configuration, including selected Hydra configuration.
2. Saved `env.yaml`, when present, loaded into the task-config instance.
3. The task's `play_mode()` method.
4. Explicit `--hydra-override env...` values.
5. Playback CLI settings and rendering requirements.
6. Environment construction, including existing configuration validation.

The task subclass and its method survive YAML loading. Fields untouched by the
profile retain their saved values. Without `env.yaml`, playback uses the loaded
registered configuration as its baseline. Agent loading and normalization retain
their existing behavior.

The separate SafeRL playback script applies the task method after Hydra config
loading, reapplies explicit environment Hydra overrides, then applies playback
CLI options. It does not acquire SB3's saved-environment loading behavior.

LeRobot playback currently loads registered environment configuration, without
SB3-style `env.yaml` restoration. Its shared environment helper applies the task
profile only when `play_mode=True` is explicitly supplied. Rendering options,
screen-text settings, and the existing termination/max-step options then apply.
Sync playback opts in directly; async playback sets `AgxCaveRobotConfig.play_mode`
to true. The helper and robot config default to false for other workflows.

## Workflow boundaries

| Workflow | Applies the task profile |
| --- | --- |
| SB3 PPO/SAC policy playback | Yes |
| LeRobot synchronous policy playback | Yes |
| LeRobot asynchronous policy playback | Yes |
| SafeRL policy playback script | Yes |
| SB3 training-video evaluation | Yes, on an independent run-config copy |
| Training environments and resume | No |
| Dataset collection, including policy-controlled collection | No |
| Dataset replay through `AgxCaveRobot` | No, unless explicitly opted in |
| Teleoperation, random-agent CLI, general config loading, direct `gym.make` | No |

The LeRobot helper's control mode alone does not identify playback: a policy can
also control dataset collection. Callers must opt in based on the workflow.

SB3 evaluation videos copy the supplied resolved training configuration, apply the
task profile, and enable rendering. The copy does not rerun task initialization,
so unrelated run overrides survive and the original training config is untouched.
Video evaluation uses the task profile rather than each worker's live curriculum
state. Operational rendering settings can differ from the headless training run.

## Checkpoint limitations

A task profile selects evaluation conditions. It does not recover the conditions
reached by a particular checkpoint. Neither policy loading nor the startup
`env.yaml` provides live curriculum progress. An intermediate model may have
trained at different difficulty, reward weights, or gait settings.

Known values can be supplied through explicit overrides of configurable fields.
Checkpoint-specific curriculum state files and model-archive changes are outside
this feature. Existing policies require no conversion.
