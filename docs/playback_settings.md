# Task-owned playback settings

Environment configurations inherit `ManagerBasedEnvCfg.play_mode()`. A policy
playback caller invokes this method before constructing the environment. A task
can override it to adjust any part of its environment configuration: terrain
size, assets, sensors, observations, actions, rewards, simulation settings,
curricula, commands, reset distributions, or domain randomization.

The hook belongs to the configuration class (`ManagerBasedEnvCfg`, in
`manager_based_env_cfg.py`). It changes the inputs used to construct the runtime
`ManagerBasedEnv`; it does not resize or rebuild an already-running environment.
Training and playback can therefore share one config class, with their differences
declared in its `play_mode()` method. Separate train/play config files are not
required.

The base method does nothing. Tasks inheriting it retain their configuration
and curriculum progression until their owners define a profile. This shared
infrastructure does not choose an initial or final curriculum stage, freeze all
curricula, or disable randomization automatically.

Ordinary users can run the same `agxcave play` command. They do not need to supply
all playback settings; a task's method provides its defaults. Explicit playback
overrides can change those defaults where the caller supports them.

## Implementing a task profile

Override `play_mode()` on the owning environment config, modify that instance in
place, and call `super().play_mode()`. The method returns `None`. The configuration
has been loaded, but there is no runtime environment or manager state to inspect.

For example, a locomotion task can use a smaller terrain for playback and freeze
curriculum progression in the same method. With a rigid-terrain config whose
training grid is 201 by 201, this example selects a 101-by-101 playback grid:

```python
def play_mode(self) -> None:
    super().play_mode()
    self.scene.terrain.num_elements_x = 101
    self.scene.terrain.num_elements_y = 101
    self.commands.base_velocity.curriculum = False
```

Training still uses the configured 201-by-201 grid because it does not call this
method. Playback uses the changed grid when constructing the terrain. This is an
illustration, not H1's selected terrain size; the current H1 profile below changes
only its gait period and forward-command settings.

The method can also modify or replace configured assets, sensors, observation
groups, reward terms, or other task fields. Fields it leaves untouched retain the
loaded run settings. Explicit overrides can still change the playback grid, for
example `--hydra-override env.scene.terrain.num_elements_x=151` in SB3 playback.

Values must be exposed in configuration to be selected here. If a curriculum or
another runtime object hard-codes a value, expose it through its owning config
before selecting it in the profile.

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

## H1 playback profile

`UnitreeH1-Locomotion-v0` defines these playback defaults:

| Setting | Training starts with | Playback |
| --- | --- | --- |
| Gait period | 0.64 s | 0.54872 s |
| Forward velocity commands | -0.5 to 0.5 m/s | -1 to 2 m/s |
| Curriculum advancement | Enabled | Disabled |

The profile preserves the configured lateral/yaw ranges (registered defaults:
±0.5 m/s and ±1 rad/s), command resampling interval (default: 10 s), and random
gait phase on reset. The `vel_prog` term remains active as the gait-phase provider.
H1 currently configures no observation noise or randomization events to disable.
Other tasks still inherit the base no-op until their owners add profiles.

These are evaluation conditions, including for an intermediate checkpoint. To
evaluate SB3 playback at another known gait period, for example, add
`--hydra-override env.curriculums.vel_prog.params.initial_cycle_time=0.6` to the
play command. To narrow forward commands, add
`--hydra-override "env.commands.base_velocity.ranges.lin_vel_x=[-0.5,0.5]"`.
The gait period must be finite and greater than zero. Explicit overrides apply
after the profile, so they can also deliberately re-enable progression with
`--hydra-override env.commands.base_velocity.curriculum=true`.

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

The standalone `scripts/reinforcement_learning/sb3/play.py` script uses the same
environment order: Hydra task config, saved `env.yaml` when present, task profile,
explicit Hydra overrides, then visible rendering requirements. It preserves its
existing run/checkpoint selection, agent configuration and normalization-file
detection. Supply Hydra overrides as positional arguments to this script rather
than using the main CLI's `--hydra-override` option.

The separate SafeRL playback script applies the task method after Hydra config
loading, reapplies explicit environment Hydra overrides, then applies playback
CLI options. It does not acquire SB3's saved-environment loading behavior.
Reapplication preserves Hydra's ordinary, add (`+env...`) and force-add
(`++env...`) override forms in both standalone scripts and SB3's main CLI.

LeRobot playback currently loads registered environment configuration, without
SB3-style `env.yaml` restoration. Its shared environment helper applies the task
profile only when `apply_play_mode=True` is explicitly supplied. Rendering options,
screen-text settings, and the existing termination/max-step options then apply.
Sync playback opts in directly; async playback sets `AgxCaveRobotConfig.apply_play_mode`
to true. The helper and robot config default to false for other workflows.

### Migrating saved joint command delays
In older `env.yaml` files (AGXCave version <= 0.1.18), delayed joint controllers stored delay as a count of target submissions. Convert each saved value to simulation seconds by dividing by the original number of target submissions per simulated second. For an excavator that received 60 commands per simulated second:

| Old YAML | Updated YAML |
|---|---|
| delay: 14 | delay: 0.23333333333333334 |
| delay: 0 | delay: 0.0 |

## Workflow boundaries

| Workflow | Applies the task profile |
| --- | --- |
| SB3 PPO/SAC policy playback | Yes |
| Standalone SB3 PPO playback script | Yes |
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
