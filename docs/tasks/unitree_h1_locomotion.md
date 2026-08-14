# Unitree H1 Locomotion

The Unitree H1 locomotion task trains a humanoid policy to follow commanded forward, lateral, and yaw velocities on rigid terrain. It uses Stable-Baselines3 PPO and the standard AGXCave manager-based environment.

This page describes the task-specific workflow. For installation, AGX setup, and the generic CLI, see the [getting-started guide](../getting_started.md).

## Task

The registered task ID is:

```text
agxcave/UnitreeH1-Locomotion-v0
```

The default PPO configuration preserves the validated 192-environment H1 recipe. `--num_envs` and `--total_timesteps` can override parallelism and training budget, but a run with different PPO rollout characteristics should be treated as a new training recipe rather than assumed equivalent to the reference policy.

## Train

From the repository root, start a headless 192-environment run with:

```powershell
uv run agxcave train agxcave/UnitreeH1-Locomotion-v0 --headless --num_envs 192 --total_timesteps 200000000 --device cpu
```

If you are using an already activated virtual environment rather than `uv`, omit `uv run`.

Training outputs are written below:

```text
logs/sb3/unitree_h1_locomotion/<timestamp>/
```

The final checkpoint is `final_model.zip`; intermediate checkpoints use the form `model_checkpoint_<steps>_steps.zip`. A checkpoint is not bundled with AGXCave, so train a policy or provide a compatible run directory before using `play`.

Open TensorBoard with:

```powershell
uv run tensorboard --logdir logs/sb3/unitree_h1_locomotion
```

Monitor episode length, reward terms, PPO diagnostics, and command-range curriculum progress. A high aggregate reward is not sufficient by itself: validate the policy in interactive play and with the command evaluator below.

## Interactive velocity-command play

Play a saved policy while setting its velocity command from the keyboard:

```powershell
uv run agxcave play agxcave/UnitreeH1-Locomotion-v0 <timestamp> --checkpoint final --deterministic --command-device keyboard
```

Replace `<timestamp>` with the run directory name. `--deterministic` is recommended when evaluating a trained policy because it uses the policy's mean action rather than adding sampling noise.

`--command-device keyboard` enables the task's configured velocity-command interface. It is an optional mode of the regular `agxcave play` command, not a separate H1 CLI.

Keyboard controls:

- `Up` / `Down`: increase or decrease forward velocity.
- `a` / `d`: increase or decrease lateral velocity.
- `Left` / `Right`: increase or decrease yaw velocity.
- `z`: set all commanded velocities to zero.
- `n`: reset the episode.
- `e`: pause or resume simulation stepping.
- `PageUp`: advance one step while paused.

The configured command ranges are forward velocity `[-1.0, 2.0] m/s`, lateral velocity `[-0.5, 0.5] m/s`, and yaw velocity `[-1.0, 1.0] rad/s`.

## Quantitative command evaluation

Use `scripts/debug/humanoid_command_eval.py` to measure tracking rather than relying only on visual inspection:

```powershell
uv run python scripts/debug/humanoid_command_eval.py agxcave/UnitreeH1-Locomotion-v0 <timestamp> --checkpoint final --scenario_set yaw_bias_speed --seeds 0 1 2 --warmup 50 --reset_per_scenario
```

The `yaw_bias_speed` scenario set checks forward-speed and yaw tracking. Use `lateral_speed` for lateral and mixed commands. The output reports commanded and measured velocity, tracking error, displacement, contact force, slip, and falls.

## Task layout

```text
agxcave/agxtasks/locomotion/
├── __init__.py                         # task registration
├── config/unitree_h1/
│   ├── locomotion_cfg.py               # scene, managers, rewards, and terminations
│   ├── command_play_cfg.py             # keyboard-command and viewer configuration
│   └── agents/sb3_ppo_cfg.yaml          # PPO configuration
└── mdp/                                # actions, commands, observations, rewards, and terminations

agxcave/agxenvs/assets/unitree_h1/
└── unitree_h1.py                       # H1 articulation, controllers, and reference pose
```

`locomotion_cfg.py` is the central task configuration. Change reward weights, command ranges, observation terms, episode duration, terrain, or curriculum there. Use the MDP modules only when changing the corresponding implementation.

## Terrain experiments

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

The H1 fall condition compares pelvis height with the heightfield beneath the robot, so it remains meaningful on slopes and uneven rigid terrain. See the general [terrain documentation](../terrains.md) for terrain configuration details.

The supplied policy is trained for flat terrain. Treat uneven-terrain play as manual evaluation, not as a guaranteed supported capability or evidence of uneven-terrain training.

## Development checks

After changing the task, verify it in proportion to the change:

1. List the task and start a short play session.
2. Reset several times with `n` and confirm the robot stands and accepts commands.
3. Run the command evaluator for changes that can affect locomotion behavior.
4. Run the relevant test suite and formatting checks described in the [developer guidelines](../developer_guidelines.md).
