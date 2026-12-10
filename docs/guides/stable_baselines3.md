# Reinforcement learning with Stable-Baselines3

Train a policy from task rewards using the `agxcave` CLI. Install the `sb3` extra
and verify the simulator using [Getting started](getting_started.md).
LeRobot's demonstration-based workflow has a separate [guide](lerobot.md).
Run the commands below from the repository root with AGX sourced.

## Train a policy

```bash
uv run agxcave train agxcave/Rock-Capturing-v0 \
  --headless --render-interval 0 \
  --logger tensorboard --num-envs 8 --device cpu --save-freq 1000
```

The CLI defaults to PPO. Select SAC with `--algorithm SAC` on tasks that register
an SB3 SAC configuration. Algorithm availability depends on the task; the CLI
supports PPO and SAC. `--device` selects the learning device, not a GPU physics
backend. Choose environment count and hardware for your task rather than assuming
one parallelism setting is optimal for every simulation.

For a short pipeline check, add `--total-timesteps 10000`. This verifies training
and checkpoint writing; it is not evidence that the resulting policy solves the task.
The [H1 task guide](../tasks/unitree_h1_locomotion.md) provides a task-specific recipe.

## Monitor and resume

TensorBoard events are written under the run's `tensorboard/` directory. Open them with:

```bash
uv run tensorboard --logdir agxcave_outputs/sb3
```

Inspect task behavior as well as episode reward and length. Use the [playback guide](playback.md)
to evaluate a saved checkpoint. To resume, pass `--checkpoint /path/to/final_model.zip`
to a new training command. Keep matching normalization statistics with the checkpoint.

The SB3 reward/curriculum callback preserves full metric names in saved logs.
Human-readable output widens when needed so distinct long names do not truncate
to the same label and interrupt training. TensorBoard, CSV and JSON use the
original metric names and episode averages.
Console tables with long names can therefore be wider than a terminal window.

## SB3 random seeds

`env.seed`, when set, seeds Python, NumPy and Torch before scene construction
and initial command sampling. Each worker gets an isolated copy of the
resolved environment configuration, including its construction seed.
Programmatic `create_sb3_env(..., seed=None)` also uses that seed for action-space
sampling when it is set.

`agent.seed` controls the training process. The SB3 CLI gives worker `k` the
seed `agent.seed + k` at its first reset, including when resuming from a
checkpoint. That worker seed also seeds the action space at startup. Later
episode resets continue the existing random streams.

An explicit terrain `seed` selects its own repeatable stream. When unset, the
terrain derives a private seed from the NumPy stream during scene construction.
Set `env.seed` or the terrain seed to reproduce terrain generation. Workers with
the same terrain seed can produce matching terrain sequences and different
commands on reset. Components such as log piles may need their own seed as well.
Record the code revision, dependency versions and initial state for comparisons.

## Training artifacts

New SB3 runs are stored in
`agxcave_outputs/sb3/<task>/<agent.experiment_name>/<timestamp>/`, relative to the
directory where training was launched. Each run contains its checkpoints,
matching normalization files, effective `env.yaml` and `agent.yaml`, Hydra's
`.hydra/` metadata, and `tensorboard/` events. Local W&B files and evaluation
videos also stay inside the run. General application logs remain in `logs/`.

`<task>` includes the task name and version, such as `UnitreeH1-Locomotion-v0`.
Task variants are stored in separate folders even when they share the same
experiment name. Within each task folder, `agent.experiment_name` groups runs
with different training settings.

To save a training run in a different folder:

```bash
uv run agxcave train agxcave/UnitreeH1-Locomotion-v0 --headless \
  --hydra-override hydra.run.dir=agxcave_outputs/sb3/h1-pilot
```

Relative paths start from the folder where you run the command. You can also
use an absolute path. Choose a new output folder for each run; training stops
if the folder already contains training results. Rejected runs leave existing
files unchanged.

Multiruns default to
`agxcave_outputs/sb3/<task>/<agent.experiment_name>/sweeps/<timestamp>/<job-number>/`.
Override `hydra.sweep.dir` and `hydra.sweep.subdir` to customize that layout.
Each job keeps its own metadata and training files together.

`--checkpoint` reads an existing model and its matching normalization state;
the resumed run writes models and TensorBoard events into its newly selected
directory. Existing explicit model paths, including paths under `logs/sb3/`
and bundled `pretrained/` policies, still work. Existing artifacts are not moved.

For LeRobot's corresponding `agxcave_outputs/lerobot/` layout and overrides,
see [the LeRobot guide](lerobot.md#output-paths).

## Configure policy inputs and networks

### Choose observations and a policy

In the task’s SB3 agent YAML, set `policy` to the desired policy and `obs_groups.policy` to the observation groups it should use. If `obs_groups` is omitted, the policy uses the `policy` observation group.

Choose a policy that matches the selected observations:

| Policy | Required observations |
|---|---|
| `MlpPolicy` | A single vector `Box` observation, from either a concatenated group or a non-concatenated group containing one vector term. |
| `CnnPolicy` | A single image `Box` observation from a non-concatenated group containing one image term. |
| `MultiInputPolicy` | A dictionary of observations assembled from one or more groups. |

For dictionary observations, terms in non-concatenated groups become keys such as `images__rgb`, even when the group contains only one term.

For example, to use `CnnPolicy`, configure a dedicated `images` group with `concatenate_terms=False` and a single camera term, then select it in the agent config:

```yaml
policy: CnnPolicy
obs_groups:
  policy: [images]
```

If the desired term shares a non-concatenated group with other terms, place it in a dedicated group before using it with `MlpPolicy` or `CnnPolicy`.

### Configure the policy network

Use the optional `policy_kwargs` mapping to pass additional settings to SB3. For example, to configure an MLP with two hidden layers of 256 units and Tanh activation:

```yaml
policy_kwargs:
  net_arch: [256, 256]
  activation_fn: nn.Tanh
```

### Configure image observations

Images must be at least **36 × 36 pixels**. Supported formats are:

| Format | Bounds | Scaling |
|---|---|---|
| Channel-first float images | `[0, 1]` or `[-1, 1]` | The adapter disables SB3 image scaling. |
| Raw `uint8` images | `[0, 255]` | SB3 scales the images. |

Mixing float and `uint8` images in the same dictionary policy is not currently supported.

With SB3's default feature extractor, float images cannot be combined with non-image 3D observation tensors: SB3 treats every 3D tensor as an image. Vector observations can be combined with float images.

**RGB images**

Float camera terms must declare their bounds using `clip`. For example, `camera_rgb` returns values in `[0, 1]`, but its observation space remains unbounded unless you set `clip=(0.0, 1.0)`:

```python
rgb = ObservationTermCfg(
    func=mdp.camera_rgb,
    params={"camera_cfg": SceneEntityCfg(name="camera")},
    clip=(0.0, 1.0),
)
```

Raw `camera_rgb_raw` terms do not need `clip`: their bounds are inferred from the `uint8` dtype.

**Depth images**

For depth observations, configure `max_depth` and an appropriate `invalid_value` before clipping. These settings normalize metric depths and handle non-finite values.

**Observation and reward normalization**

Set `normalize_obs` in the SB3 agent config to enable `VecNormalize`. For a single image observation, it leaves the image unchanged but can still normalize rewards.
For dictionary observations, image and boolean keys are excluded from observation normalization by default. Set `norm_obs_keys` to explicitly choose which keys to normalize.

> **Note**: Boolean values concatenated into another observation are normalized with that observation.

Training and playback with camera observations require a working rendering environment.

Training-video evaluation uses the task's playback profile on an independent copy
of the run configuration. See [task-owned playback settings](../reference/playback_settings.md)
for the evaluation behavior and workflow boundaries.

## Standalone scripts

For script-based integrations, the repository also includes:

```bash
uv run scripts/reinforcement_learning/sb3/train.py --help
uv run scripts/reinforcement_learning/sb3/play.py --help
```

The standalone trainer uses PPO. Its playback script accepts `--load-run` and
`--checkpoint` and takes Hydra overrides as positional arguments, for example
`env.scene.terrain.num_elements_x=101`. The main CLI instead accepts an explicit
model path and repeated `--hydra-override` options. Check each entry point's help
rather than carrying flags between them.

See [CLI reference](../reference/cli.md), [configuration overrides](configuration.md),
and [playback profiles](../reference/playback_settings.md).

[All documentation](../README.md)
