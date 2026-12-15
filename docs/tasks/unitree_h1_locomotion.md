# Unitree H1 Locomotion

The Unitree H1 locomotion task trains a humanoid policy to follow commanded forward, lateral, and yaw velocities on rigid terrain. It uses Stable-Baselines3 PPO and the standard AGX Cave manager-based environment.

This page describes the task-specific workflow. For installation, AGX setup, and the generic CLI, see the [getting-started guide](../guides/getting_started.md).

## Task overview

| Property | Value |
| --- | --- |
| Requirements | Compatible licensed AGX and bundled H1 assets; default rigid terrain |
| Actions | Joint-position control |
| Observations | Robot proprioception, velocity commands, gait phase, stance and foot-contact terms |
| Objective | Track forward, lateral, and yaw commands while maintaining locomotion |
| Episode end | Configured fall conditions or timeout; inspect behavior as well as reward |
| Learning | SB3 PPO |
| Pretrained policy | `pretrained/agxcave/UnitreeH1-Locomotion-v0/sb3/final_model.zip` |

The [task configuration](https://github.com/Algoryx/agxcave/blob/main/agxcave/agxtasks/locomotion/config/unitree_h1/locomotion_cfg.py)
defines the complete observation, reward and termination terms.

## Task

The registered task ID is:

```text
agxcave/UnitreeH1-Locomotion-v0
```

The default PPO configuration preserves the validated 192-environment H1 recipe. `--num-envs` and `--total-timesteps` can override parallelism and training budget, but a run with different PPO rollout characteristics should be treated as a new training recipe rather than assumed equivalent to the reference policy. The shipped YAML defaults to 40 million timesteps; the explicit 200-million-step override below matches the historical reference-model budget.

## Train

From the repository root, start a headless 192-environment run with:

```bash
uv run agxcave train agxcave/UnitreeH1-Locomotion-v0 --headless --num-envs 192 --total-timesteps 200000000 --device cpu
```

If you are using an already activated virtual environment rather than `uv`, omit `uv run`.

For checkpoint-based adaptation to deformable soil, use the separate
[deformable-terrain locomotion task](unitree_h1_locomotion_deformable_terrain.md).
The rigid task keeps its original scene and reset-only snapshot height scanner.

Training outputs are written below:

```text
agxcave_outputs/sb3/UnitreeH1-Locomotion-v0/unitree_h1_locomotion/<timestamp>/
```

The final checkpoint is `final_model.zip`; intermediate checkpoints use the form `model_checkpoint_<steps>_steps.zip`. New runs also save their resolved `agent.yaml` and `env.yaml` beside the model so playback can restore the training configuration. If observation normalization is enabled, the matching final statistics are saved as `vec_normalize.pkl`. Hydra metadata lives in `.hydra/` and TensorBoard events in `tensorboard/` inside the same run directory.

Open TensorBoard with:

```bash
uv run tensorboard --logdir agxcave_outputs/sb3/UnitreeH1-Locomotion-v0/unitree_h1_locomotion
```

Monitor episode length, reward terms, PPO diagnostics, and command-range curriculum progress. A high aggregate reward is not sufficient by itself: validate the policy in interactive play.

## Playback profile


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

## Interactive velocity-command play

Play the bundled reference policy while setting its velocity command from the keyboard:

```bash
uv run agxcave play sb3 agxcave/UnitreeH1-Locomotion-v0 pretrained/agxcave/UnitreeH1-Locomotion-v0/sb3/final_model.zip --command-device keyboard
```

To play a local model, replace the pretrained path with its explicit `.zip` path, for example `agxcave_outputs/sb3/UnitreeH1-Locomotion-v0/unitree_h1_locomotion/<timestamp>/final_model.zip`. `--deterministic` is the default; use `--no-deterministic` only when stochastic actions are intentional.

`--command-device keyboard` enables the task's configured velocity-command interface. It is an optional mode of the regular `agxcave play` command, not a separate H1 CLI.

Keyboard controls:

- `Up` / `Down`: increase or decrease forward velocity.
- `a` / `d`: increase or decrease lateral velocity.
- `Left` / `Right`: increase or decrease yaw velocity.
- `x`: set all commanded velocities to zero.
- `n`: reset the episode.
- `e`: pause or resume simulation stepping.
- `r`: advance one step while paused.

In agxRender, release the right mouse button to use A/D for H1. Holding it gives those keys to the fly camera.

The configured command ranges are forward velocity `[-1.0, 2.0] m/s`, lateral velocity `[-0.5, 0.5] m/s`, and yaw velocity `[-1.0, 1.0] rad/s`.

### Joystick command control

Use a gamepad instead of the keyboard with:

```bash
uv run agxcave play sb3 agxcave/UnitreeH1-Locomotion-v0 pretrained/agxcave/UnitreeH1-Locomotion-v0/sb3/final_model.zip --command-device joystick
```

The sticks and triggers use direct control: their current deflection sets the
command, and releasing them returns that command dimension to zero.

- Left stick up/down: set forward/backward velocity.
- Left stick left/right: set left/right yaw velocity.
- L2/LT and R2/RT: set left/right lateral velocity.
- Right stick: orbit the camera around the robot.
- D-pad Up/Down: zoom the camera in/out.
- Cross / A: reset all velocity commands to zero.
- Create / View: start a new episode.
- Square / X: pause or continue simulation stepping.
- Triangle / Y: advance one step while paused.
- Options / Menu: close the simulation.

AGX Cave uses SDL's standardized controller mapping when available. H1 also
supplies the standard AGX Cave fallback index map for controllers SDL does not
recognize. If an unsupported controller has a different physical layout, adjust
`fallback_input_map` in `command_play_cfg.py`; see the general
[teleoperation fallback-map documentation](../reference/teleoperation.md#fallback-input-map).

## Task layout

```text
agxcave/agxtasks/locomotion/
├── __init__.py                         # task registration
├── config/unitree_h1/
│   ├── base_locomotion_cfg.py          # shared H1 scene, policy and timing
│   ├── locomotion_cfg.py               # rigid terrain and ordinary H1 specialization
│   ├── command_play_cfg.py             # keyboard/joystick command configuration
│   └── agents/sb3_ppo_cfg.yaml          # PPO configuration
└── mdp/                                # commands, observations, rewards, events, and curriculum

agxcave/agxenvs/assets/unitree_h1/
└── unitree_h1.py                       # H1 articulation, controllers, and reference pose
```

`locomotion_cfg.py` selects the rigid scene and inherits the shared H1 policy
and timing definitions from `base_locomotion_cfg.py`. The deformable task is a
sibling specialization of that same base. Edit shared rewards/observations or
common timing in the base; specialize a concrete task when a change should only
affect that task. Existing configuration imports through `locomotion_cfg.py`
remain available. Use the MDP modules when changing the corresponding implementation.

The shared scene declares terrain before the robot to preserve the original
deformable scene order. The rigid task explicitly configures ScaleBox friction
for the foot–ground pair. This selects the friction model that the original
robot-first scene picked up from OpenPLX.

## Terrain experiments

Rigid terrain supports an optional diffuse `texture` image and `texture_scale`
(U/V coordinate multipliers). H1 uses AGX's bundled `textures/grid.png` with
`texture_scale=(30.0, 30.0)`. Relative paths use AGX's resource search paths;
an absolute image path can be supplied for a custom texture. Images repeat,
and `color` tints the visual. Set `texture=None` to restore a plain surface.
These settings affect rendering only. Saved `env.yaml` settings take precedence
over task defaults during playback; use `--hydra-override` to override them.

The default task uses flat rigid terrain. To manually test a rigid heightfield, edit `SceneCfg.terrain` in `locomotion_cfg.py` and use the current terrain API:

```python
from agxcave.agxenvs.terrains import HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import ExplicitFunctionCfg

terrain = RigidTerrainCfg(
    name="UnitreeH1.RigidTestTerrain",
    material_name="UnitreeH1.FloorMaterial",
    heightfield=HeightfieldGeneratorCfg(
        recipe=ExplicitFunctionCfg(function="0.05*x")
    ),
)
```

The H1 fall condition compares pelvis height with the heightfield beneath the robot, so it remains meaningful on slopes and uneven rigid terrain. See the general [terrain documentation](../guides/terrains.md) for terrain configuration details.

The supplied policy is trained for flat terrain. Treat uneven-terrain play as manual evaluation, not as a guaranteed supported capability or evidence of uneven-terrain training.

## Development checks

After changing the task, verify it in proportion to the change:

1. List the task and start a short play session.
2. Reset several times with `n` and confirm the robot stands and accepts commands.
3. Run the relevant test suite and formatting checks described in the [developer guidelines](../development/developer_guidelines.md).

[Task catalogue](catalogue.md)
