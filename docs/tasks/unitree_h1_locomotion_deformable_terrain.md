# Unitree H1 Locomotion on Deformable Terrain

This task adapts a pretrained H1 locomotion policy to deformable soil using
OpenPLX-defined external deformers on its original feet. It is a separate task
from [rigid-ground H1 locomotion](unitree_h1_locomotion.md), with the same rewards,
75 policy observations and 19 actions. The tested workflow is checkpoint-based
fine-tuning; training from scratch has not been validated.

For installation, AGX setup and the generic CLI, see the
[getting-started guide](../getting_started.md). This experiment branch was
validated with AGX 2.50 master at `281abcb2c7`, which provides agxRender,
the external-deformer edge-selection fix, and OpenPLX support for deformers.
The bundled sand-trained checkpoint was trained on AGX 2.42.3.1 with the
edge-selection fix backported.

## Task

```text
agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0
```

The original `agxcave/UnitreeH1-Locomotion-v0` remains a rigid-ground task. The
new task creates terrain before loading the deformer-equipped robot. It reuses
the original robot geometry, controllers, reward terms, observation order and
action scaling; it adds terrain-specific spawning and roughness progression.

`LocomotionEnvCfg` and `DeformableLocomotionEnvCfg` are separate specializations
of `H1LocomotionEnvCfg` in `base_locomotion_cfg.py`. The shared base owns actions,
observations, rewards, terminations, simulation timing and common playback gait
settings. Each concrete task selects its robot/terrain and specializes commands,
curricula, scanner settings and reset terms as needed. The shared `H1SceneCfg`
owns common scene settings; each specialization declares its entity order.
Deformable terrain precedes its robot for native foot-deformer initialization,
while rigid locomotion retains its original robot-before-terrain order.
Viewer, contact and sensor settings are inherited directly; configuration
instances have independent copied values. The deformable task does not depend
on the concrete rigid config. Both task IDs and their configuration import paths
remain available.

## Training and paper presets

The task defaults to the efficient training preset. Playback calls
`DeformableLocomotionEnvCfg.play_mode()` to select the paper preset automatically,
including SB3 evaluation videos. SB3 first loads the saved configuration, applies
the task profile, and then applies explicit Hydra overrides. Training and dataset
workflows do not call the profile. This selects author-defined playback settings;
it does not recover the checkpoint's learned curriculum state.

| Setting | Training defaults | Default paper/playback |
| --- | --- | --- |
| Grid | 751 × 751 | 801 × 801 |
| Element size | 0.08 m | 0.02 m |
| Coverage | 60 × 60 m | 16 × 16 m |
| Soil particle size scaling | 1.0 | 0.5 |
| Roughness difficulty | 0 to 5 curriculum | Fixed at 5 |
| Flat spawn center | 0.8 × 0.8 m, 0.25 m transition per side | Same |
| Environments | 48 | 1 |
| Velocity commands | Random, resampled every 10 s | Keyboard or explicit video script |

Both presets use `sand_1`, initial compaction **0.85 in the top 0.10 m**, and
maximum soil depth **1 m**. Deeper soil starts at nominal compaction. Heights,
particles and authored compaction reset each episode; soil then evolves normally.
The two grid/particle presets differ physically; successful transfer was tested,
not assumed to be exact physical equivalence.

The new task flattens a **0.8 × 0.8 m central square to z=0**, with a smooth
0.25 m transition on each side. This supports the initial feet on uneven ground;
the surrounding rough heightfield is unchanged outside the nominal 1.3 m square.
The patch remains deformable sand with the same compaction and foot deformers.
It is regenerated on every reset. Grid sampling discretizes these dimensions.

The original paper training/evaluation had no flat spawn patch. This registered
task's default is a changed initialization protocol; historical completion rates
must not be presented as evaluations of the patch. A bounded startup comparison
at difficulty 5 / seed 1001 motivated 0.8 m: it completed 40 s untouched, while
0.6/0.7 m patches later lost balance after drifting off their smaller centers.
This is a practical default, not an optimized size or a survival guarantee.

Configure it through the heightfield generator, for example:

```bash
# Add these to a train or play command to use a smaller center:
--hydra-override env.scene.terrain.heightfield.flat_patch.width=0.6
--hydra-override env.scene.terrain.heightfield.flat_patch.transition_width=0.25

# To retain the historical unflattened terrain:
--hydra-override env.scene.terrain.heightfield.flat_patch.enabled=false
```

Old saved H1 snapshots do not contain `flat_patch`; loading them with this new
task keeps its registered patch default. No historical snapshot/model is edited.
The setting reuses AGXCave's `AndFlatInCenterCfg`, with smooth blending and
`randomize_orientation=False` selected explicitly for this task. The helper's
existing sharp/randomized defaults are preserved for other users.
Other tasks default to no patch. Disabling it leaves the original generated
heightfield unchanged. The patch adds no global random draws.

Shared timing and policy settings:

- Physics timestep 0.002 s, decimation 10: 50 Hz control.
- Episode limit 2,000 controls, approximately 40 s.
- Gait period 0.54872 s, with randomized reset phase.
- Command ranges: forward `[-1.0, 2.0]`, lateral `[-0.5, 0.5]` m/s,
  yaw `[-1.0, 1.0]` rad/s. Velocity-range expansion is disabled for adaptation.
- Same 75 observations and 19 actions as the original locomotion policy;
  deforming-heightfield data support placement, rewards and fall detection.

Material, compaction, layer depth, particle scaling, grid and roughness remain
configurable. These defaults describe the tested domain, not a guarantee that
a supplied policy generalizes to every soil preset or resolution. Difficulty
is a recipe-amplitude multiplier, not a universal roughness measure.

## Train from a locomotion checkpoint

From the repository root, with AGX sourced:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
uv run --locked agxcave train \
  agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0 \
  --checkpoint pretrained/agxcave/UnitreeH1-Locomotion-v0/sb3/final_model.zip \
  --headless --render-interval 0 --device cpu --logger tensorboard
```

This uses **48 environments** and **2,304,000 additional samples**, equal to
500 rollouts when the loaded PPO model uses 96 steps per environment. The
reference PPO configuration is learning rate 0.0003, batch size 576, ten epochs
and target KL 0.02. Each 48 × 96 rollout contains 4,608 samples, or eight complete
576-sample minibatches per epoch. Inline video evaluation is disabled by default;
use separate playback/evaluation to assess checkpoints.

The original locomotion checkpoint is not modified. Each run saves a new model,
resolved `env.yaml` and `agent.yaml`, checkpoints and logs. PPO continuation
restores the checkpoint's policy, optimizer and PPO settings; it does not apply
every agent-YAML value to the loaded learner. Use a compatible source checkpoint
and inspect its settings. The bundled reference matches this rollout recipe.
The displayed timestep counter includes the source model's previous training.

The default is a server reference and may require substantial RAM. Override
`--num-envs` and `--total-timesteps` for other hardware. Worker counts 6, 12, 24
and 48 yield complete 576-sample minibatches with `n_steps=96`; they change
rollout diversity/update timing and are not equivalent training recipes. Neither
the default budget nor the maximum curriculum level guarantees convergence.

The thread environment variables apply to the learner and its spawned
workers. They limit parallel work in OpenMP, BLAS, and Numba for the
many-worker configuration. AGX simulation threads are configured separately.
See [terrain/sensor configuration](../terrains.md) for the opt-in live-height
scanner and its restrictions. Terrain resets retain the full native avalanche
scan; the guarded reset optimization is reviewed separately.

Outputs use the usual layout:

```text
agxcave_outputs/sb3/UnitreeH1-Locomotion-DeformableTerrain-v0/
  unitree_h1_locomotion_deformable_terrain/<timestamp>/
```

Monitor with:

```bash
uv run --locked tensorboard --logdir \
  agxcave_outputs/sb3/UnitreeH1-Locomotion-DeformableTerrain-v0
```

Watch episode length, termination reasons, normalized tracking fractions, terrain
difficulty, success rate and PPO diagnostics. Evaluate the policy itself rather
than selecting only the largest timestep counter or highest aggregate reward.

## Terrain curriculum and continuation

Roughness starts at 0 and changes by 0.5, up to 5. Each environment tracks its
own five scored episodes: at least four successes promote, at most one demotes.
Success requires a full 2,000-step timeout without a simultaneous failure and
normalized forward/lateral/yaw tracking fractions of at least **0.8/0.7/0.4**.
A changed level starts a fresh scoring window. Startup/manual/duplicate resets
do not count as completed episodes. The yaw fraction accounts for both tracked
body components.

These worker-local difficulty levels and scoring windows are not saved in the
PPO ZIP. A continued training run begins at its explicitly configured terrain
stage; it is not an exact restoration of the previous workers' curriculum.
For example, start a new continuation at level 2.5 with:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
uv run --locked agxcave train \
  agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0 \
  --checkpoint /absolute/path/to/your/run/final_model.zip \
  --headless --render-interval 0 --device cpu --logger tensorboard \
  --hydra-override env.curriculums.terrain_prog.params.initial_difficulty=2.5
```

Keep the curriculum's `min_episode_steps` consistent with an intentionally
changed episode horizon. Training without `--checkpoint` is technically possible,
but the full command envelope and fast gait are adaptation settings, not a
validated from-scratch learning curriculum.

## Suggested paper playback: keyboard controls

Normal playback restores the model's saved `env.yaml` and `agent.yaml` first,
then calls the task's `play_mode()` profile. This selects the paper terrain,
learned gait period, full command ranges, a fixed difficulty of 5, the flat spawn
patch, orbit camera, compaction/particle rendering and a 2,000-step horizon.
No environment overrides are needed for the default recipe. The command below
uses the bundled `sand_trained.zip` policy (run C final). To play the policy
trained on rough rigid ground on the same deformable sand, change the filename
to `solid_trained.zip`. Both use the same playback configuration and foot
deformers. See the [checkpoint provenance](../../pretrained/agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0/sb3/README.md)
for the training settings and checksums.

```bash
MODEL="pretrained/agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0/sb3/sand_trained.zip"
uv run --locked agxcave play sb3 \
  agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0 "$MODEL" \
  --command-device keyboard --deterministic --device cpu \
  --num-episodes 10 --realtime 1 --render-interval 10
```

The playback profile disables terrain progression/scoring while retaining the
terrain curriculum term that applies fixed difficulty on reset. Gait-phase
randomization and command sampling remain active. To select another difficulty,
append only the settings you want to change, for example:

```bash
--hydra-override env.curriculums.terrain_prog.params.initial_difficulty=2.5 \
--hydra-override env.curriculums.terrain_prog.params.max_difficulty=2.5
```

Explicit overrides take precedence over the playback profile, including `+`/`++`
forms. Float-valued overrides need a decimal point. You can similarly override
soil properties, grid, spawn patch, commands or gait for a particular experiment.
The profile configures a flat patch for generated heightfields; an explicitly
authored heightfield source retains its own source behavior.

Keyboard controls are shared with rigid locomotion: `Up/Down` forward/backward,
`a/d` lateral, `Left/Right` yaw, `z` stop, `n` new episode, `e` pause and `PageUp`
single-step. Replace `keyboard` with `joystick` for the same task's gamepad
interface and orbit-camera controls; see the
[locomotion controls](unitree_h1_locomotion.md#joystick-command-control).

For autonomous random-command evaluation, omit `--command-device keyboard`.
The same task-owned profile supplies ranges, gait and terrain difficulty. Add `--headless` and
`--render-interval 0` and omit realtime pacing for nonvisual evaluation.
The paper patch is only 16 m square: monitor boundary exits separately from
falls and shorten/reshape a high-speed demonstration if necessary. Full command
ranges do not imply the robot can remain on this patch for every 40-second
trajectory. The training task has no new boundary-censoring termination here.

To compare against the original locomotion policy, use its pretrained ZIP as
`MODEL` while selecting this deformable task and the same seed/terrain/command
protocol. Playback selects the task's fixed profile rather than automatically
recovering the checkpoint's learned curriculum state. Custom video/evaluation
scripts that construct configurations directly should load any saved baseline,
call `cfg.play_mode()`, and then apply explicit experiment overrides before
constructing the environment.

Historical experimental H1 runs may contain the obsolete
`scene.foot_ground_cm.mode: create` field, the experimental
`scene.terrain.reset_avalanche_mode` field, and an unused `scene.target_position: null`
placeholder in `env.yaml`. For those runs, copy the model, `env.yaml` and
`agent.yaml` into a new folder, remove those obsolete entries from the
copied configuration if present, and use the new task ID with the copied model.
Preserve the original records. The bundled C reference already contains this
migrated configuration; its weights are unchanged. Playback uses the full native
avalanche scan, so reset timing differs from the guarded training setup.
Playback upgrades saved H1 configurations from the temporary Python foot
deformers to the authored OpenPLX model. The OpenPLX planes use the original
geometry and the checkpoint weights are preserved. Other schema differences
require their own review.

## Video and reproducible comparisons

Add `--video` to the playback command. Native capture writes
`video/output_<timestamp>.webm` beside the checkpoint and finalizes it on exit.
For visible interactive recording the window controls the aspect ratio; custom
headless capture must keep camera projection and render-target aspect consistent.

The playback preset enables soil compaction visualization.
For fair policy comparisons, fix and
record seeds, actual applied commands, terrain parameters, initial state
(including gait phase), dependency versions, camera and checkpoint hashes. A scripted video needs its own recorded command
schedule; the available command envelope does not establish that a clip tests
every speed in that envelope. The task does not impose a figure-eight route.

## Task layout and development checks

```text
agxcave/agxtasks/locomotion/
├── __init__.py
├── config/unitree_h1/
│   ├── base_locomotion_cfg.py            # shared H1 scene, policy, timing and playback
│   ├── locomotion_cfg.py                 # rigid terrain and ordinary H1 specialization
│   ├── deformable_locomotion_cfg.py      # soil scene, adaptation commands/curricula/reset
│   ├── command_play_cfg.py               # shared keyboard/gamepad controls
│   └── agents/sb3_ppo_deformable_cfg.yaml
└── mdp/
    ├── terrain_curriculum.py
    └── events.py

agxcave/agxenvs/assets/unitree_h1/
└── openPLX/unitree_h1_deformable.openplx  # native tools on the original foot bodies
```

Run the checks in the [developer guidelines](../developer_guidelines.md), including
both task configurations, checkpoint inference, repeated native reset/step/close,
terrain progression and fixed-difficulty playback. Changes to soil, grid or
curriculum need evaluation beyond successful imports/configuration parsing.
