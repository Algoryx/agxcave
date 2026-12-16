# Unitree H1 locomotion on deformable terrain

Fine-tune a pretrained Unitree H1 policy to follow velocity commands on rough,
deformable soil. The robot's OpenPLX foot deformers displace soil as it walks.
The task shares the [rigid-ground H1](unitree_h1_locomotion.md) policy interface
and reward terms, and adds terrain-aware spawn placement and a roughness curriculum.

## Task overview

| Property | Value |
| --- | --- |
| Task ID | `agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0` |
| Requirements | Licensed AGX 2.50.0.0, including native OpenPLX external deformers |
| Actions | 19 joint-position targets |
| Observations | 75 policy inputs for base motion, orientation, commands, joints, prior actions, gait phase and foot contacts |
| Objective | Track forward, lateral and yaw commands while maintaining locomotion |
| Episode end | Pelvis height below the threshold relative to the terrain, or a 2,000-step timeout (40 s at 50 Hz) |
| Learning | Stable-Baselines3 PPO fine-tuning from a locomotion checkpoint |
| Bundled policies | `sand_trained.zip` and `solid_trained.zip` |

See [Getting started](../guides/getting_started.md) for installation and AGX setup.

## Train from a locomotion checkpoint

Start with the bundled rigid-ground policy. Checkpoint-based fine-tuning is the
validated workflow. The command limits Numba and numerical libraries to one thread per process
so parallel workers share the available CPU cores.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
uv run --locked agxcave train \
  agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0 \
  --checkpoint pretrained/agxcave/UnitreeH1-Locomotion-v0/sb3/final_model.zip \
  --headless --render-interval 0 --device cpu --logger tensorboard
```

The default run uses 48 environments and adds 2,304,000 environment steps.
With the bundled source policy's 96 rollout steps per environment, that is
500 rollouts of 4,608 steps each. The source checkpoint retains its PPO settings,
including learning rate `0.0003`, minibatch size `576`, ten epochs and target KL
`0.02`. The timestep counter includes the previous training. Use `--num-envs`
and `--total-timesteps` to match your hardware and budget. With 96 rollout steps,
worker counts 6, 12, 24 and 48 produce whole minibatches of 576. The worker
count determines how many transitions PPO collects before each update.

Run artifacts appear under
`agxcave_outputs/sb3/UnitreeH1-Locomotion-DeformableTerrain-v0/`. In addition to
reward and episode length, monitor terrain difficulty, success rate and the
forward, lateral and yaw tracking metrics. See the [SB3 guide](../guides/stable_baselines3.md#training-artifacts)
for checkpoint and logging details.

### Roughness curriculum

Each environment starts at difficulty 0. After five scored episodes, at least
four successes raise difficulty by 0.5 and at most one success lowers it by 0.5.
The level stays between 0 and 5. A level change starts a fresh scoring window.
Success requires staying upright to the 2,000-step timeout and reaching
normalized forward, lateral and yaw tracking scores of at least 0.8, 0.7 and
0.4. Falls count as failures. Startup and manual resets leave the window unchanged.

Worker-local difficulty and scoring windows are initialized on each training
launch. To resume from another level, pass the previous checkpoint and set the
initial difficulty explicitly. For example, append this to the training command:

```bash
--hydra-override env.curriculums.terrain_prog.params.initial_difficulty=2.5
```

If you change the episode limit, keep the curriculum's `min_episode_steps`
consistent with the intended minimum duration for success.

## Play a bundled policy

Use `sand_trained.zip` to see the policy trained on deformable sand. Change the
filename to `solid_trained.zip` to evaluate the rough rigid-ground policy on the
same deformable terrain. Both use the foot deformers and share the bundled
playback configuration. [Checkpoint provenance](../../pretrained/agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0/sb3/README.md)

```bash
MODEL="pretrained/agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0/sb3/sand_trained.zip"
uv run --locked agxcave play sb3 \
  agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0 "$MODEL" \
  --command-device keyboard --deterministic --device cpu \
  --num-episodes 10 --realtime 1 --render-interval 10
```

Both H1 tasks share the keyboard controls. Use the arrow keys for forward speed
and turning, `a`/`d` for lateral speed, `x` to zero commands, `n` for a new
episode, `e` to pause or resume, and `r` to step while paused. For controls and
gamepad setup, see [interactive H1 play](unitree_h1_locomotion.md#interactive-velocity-command-play).

Omit `--command-device keyboard` to sample velocity commands automatically. For
nonvisual evaluation, replace `--render-interval 10` with
`--headless --render-interval 0` and omit `--realtime 1`.
See the [playback guide](../guides/playback.md) for video capture and other CLI options.

### Playback settings and overrides

SB3 loads the saved environment configuration, applies the task's
[playback profile](../reference/playback_settings.md), then applies explicit
Hydra overrides. The profile uses finer terrain, fixed difficulty 5, an orbit
camera and soil-compaction visualization. Gait phase still randomizes at reset.

| Setting | Training | Playback |
| --- | --- | --- |
| Heightfield grid | 751 × 751 vertices | 801 × 801 vertices |
| Grid spacing | 0.08 m | 0.02 m |
| Terrain coverage | 60 × 60 m | 16 × 16 m |
| Soil particle scale | 1.0 | 0.5 |
| Roughness | Curriculum from 0 to 5 | Fixed at 5 |

Both use `sand_1`, 1 m soil depth and initial compaction 0.85 in the top 0.10 m.
The gait period is 0.54872 s. Forward commands range from −1 to 2 m/s, lateral
commands from −0.5 to 0.5 m/s, and yaw commands from −1 to 1 rad/s. Random
commands resample every 10 simulation seconds. Terrain resets restore initial
heights and compaction and queue AGX's full native avalanche evaluation.

To play at another roughness level, append:

```bash
--hydra-override env.curriculums.terrain_prog.params.initial_difficulty=2.5 \
--hydra-override env.curriculums.terrain_prog.params.max_difficulty=2.5
```

Float overrides take a decimal point. The 16 m playback grid suits short
maneuvers. For long, fast trajectories, choose a larger grid or keep the robot
within the test area. The task terminates on low pelvis height and timeout.

### Spawn and terrain settings

The default [flat spawn patch](../guides/terrains.md#optional-flat-center) is a
0.8 m square with a 0.25 m blend on each side. It gives the feet a level starting
surface while keeping the surrounding roughness. The patch remains deformable.
The flat center is the third recipe step (`children.2`), after difficulty
scaling. To change its width or disable it, append the relevant override to
training or playback:

```bash
--hydra-override env.scene.terrain.heightfield.recipe.children.2.width=0.6
```

```bash
--hydra-override env.scene.terrain.heightfield.recipe.children.2.enabled=false
```

The curriculum term sets the difficulty of a generated heightfield, including
when its progression is off. To use a supplied heightfield in a custom task
configuration, remove or replace that term. See the [terrain guide](../guides/terrains.md)
for material settings, particle sizing and the live height scanner used for
placement, rewards and fall detection.

## Task configuration

`DeformableLocomotionEnvCfg` and the rigid task specialize the shared
`H1LocomotionEnvCfg` in `base_locomotion_cfg.py`. Edit shared observations,
actions, rewards and timing in the base. The deformable specialization owns
terrain, spawning, command ranges and the roughness curriculum. It creates
terrain before adding the robot to preserve the original soil interaction.
See [H1 scene construction order](unitree_h1_locomotion.md#task-layout).
