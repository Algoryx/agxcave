# Using the LeRobot Ecosystem with AGXCave

This guide shows the usual imitation-learning workflow for AGXCave tasks with
[LeRobot](https://huggingface.co/docs/lerobot/main/en/):

1. collect demonstrations from an AGXCave environment,
2. inspect the generated LeRobot dataset,
3. fine-tune a policy such as GR00T or PI0, and
4. run the trained policy back inside AGXCave.

## Supported Policies

Currently available policies:

- ACT
- SmolVLA
- π0 (Pi0)
- π0-Fast (Pi0Fast)
- π0.5 (Pi05)
- NVIDIA GR00T N1.7
- X-VLA
- Multitask DiT Policy
- WALL-X
- Diffusion Policy
- EO-1
- MolmoAct2
- VLA-JEPA

> The set of supported policies may change as new LeRobot models are released.

## Prerequisites

To train policies with the LeRobot ecosystem, install the `learn` extra:

```bash
uv sync --extra learn
```

To use NVIDIA GR00T, also install the `gr00t` extra, which includes the
flash-attn dependency:

```bash
uv sync --extra gr00t
```

>**Note:** The configured `flash-attn` wheel is pinned for CUDA 12, Linux x86_64,
Python 3.12, Torch 2.8, and `cxx11abiTRUE`. Use this extra on compatible
CUDA-enabled Linux systems. If your environment does not match
these requirements, you may need to build `flash-attn` from source, which can
take a significant amount of time.

### Hugging Face Authentication
To access pretrained models from Hugging Face, you need to log in with a Hugging Face access token on the machine that will train or run the policy. Some models also require accepting their license terms on Hugging Face before access is granted.
```bash
huggingface-cli login
```

## Setting up compatible AGXCave task
For an AgxCave task to be compatible with the LeRobot ecosystem, it has to define the observation groups `state` and `images`.

See `agxcave/agxtasks/excavator/trenching/config/trenching_vision_cfg.py` for an example of how a LeRobot-compatible task can look.


## Dataset Names and Paths

LeRobot identifies datasets with a `repo_id`, for example
`agx/teleop_gofa_vision`. In AGXCave local runs, that id is stored under the
dataset root:

```text
datasets/agx/teleop_gofa_vision
```

Use the same dataset ID and dataset root when collecting, visualizing,
training, and running inference.

## Collect Demonstrations

Use `scripts/imitation_learning/collect_dataset.py` to record episodes from an
AGXCave task into LeRobot format.

### Collect data by teleoperating:
```bash
uv run scripts/imitation_learning/collect_dataset.py \
  --task agxcave/Lift-Cube-GoFa-Vision-v0 \
  --dataset-id agx/teleop_gofa_vision \
  --task-instruction "lift cube" \
  --teleop-device keyboard \
  --control human \
  --num-episodes 10 \
  --on-exist append
```

### Collect data with pretrained policy:
```bash
uv run scripts/imitation_learning/collect_dataset.py \
  --task agxcave/Lift-Cube-Franka-Vision-v0 \
  --dataset-id agx/franka_lift_cube \
  --task-instruction "lift cube" \
  --control policy \
  --policy-task agxcave/Lift-Cube-Franka-v0 \
  --load-run 0000-00-00_00-00-00 \
  --headless \
  --num-episodes 30 \
  --num-envs 4 \
  --on-exist overwrite
```

Options:

- `--task`: AGXCave task to instantiate.
- `--dataset-id`: LeRobot dataset id. Locally this becomes a path below
  `--dataset-root` (which defaults to `datasets/`).
- `--dataset-root`: local directory containing dataset-id paths.
- `--task-instruction`: natural-language instruction stored with every
  collected episode. This is relevant for language-conditioned policies.
- `--teleop-device`: `keyboard` or `joystick`.
- `--control`: who supplies actions during collection. Use `human` for manual
  teleoperation, `random` for random actions, or `policy` for a trained SB3
  policy.
- `--num-episodes`: number of complete episodes to record (default: `10`).
- `--num-envs`: number of parallel collection environments. It is supported
  only with `--control random` or `--control policy`; human control uses one
  environment.
- `--fps`: frame rate saved in the dataset metadata (default: `60`).
- `--use-videos`: store image observations as MP4 videos rather than image
  data in Parquet files.
- `--on-exist`: choose `append` to add more episodes to an existing dataset,
  `overwrite` to replace it, or `error` to stop if it already exists.
- `--headless`: run without a visible simulation window. It cannot be used
  with `--control human`.
- `--render-interval`: render every N simulation steps (default: `1`).
- `--max-steps`: override the maximum number of steps per episode.
- `--keep-task-terminations`: retain task-defined termination conditions.
  Without this option, collection ends episodes only at the maximum-step
  timeout.
- `--policy-task`: task configuration used by the pretrained policy. It
  defaults to `--task` and is used only with `--control policy`.
- `--load-run`: required for policy collection; the SB3 run timestamp under
  `logs/sb3/`.
- `--checkpoint`: SB3 checkpoint step to load; omit it or use `final` for
  `final_model.zip`.
- `--deterministic-policy`: use deterministic actions from the loaded policy.
- `--device`: Torch device for policy loading: `cpu` (default) or `cuda`.
- `--image-writer-processes`, `--image-writer-threads`, and
  `--batch-encoding-size`: tune LeRobot image/video encoding.
- Arguments after `--` are passed directly to AGX, for example
  `-- --captureVideo 1`.

## Inspect the Dataset

Before training, it may be useful to inspect the dataset to see that it looks correct.

### Dataset vizualization
Open the dataset viewer and inspect the collected data:

```bash
uv run lerobot-dataset-viz \
  --mode local \
  --root datasets/agx/teleop_gofa_vision \
  --repo-id agx/teleop_gofa_vision \
  --episode-index 0
```
> **Note**: Currently, metrics logged under `environment_state` is not being displayed by the viz. (Hardcoded in `.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_dataset_viz.py`)

### Replay collected episodes
Replay episodes 0, 2, 5, 6, and 7:

```bash
uv run scripts/imitation_learning/replay_lerobot.py \
  --dataset-id agx/teleop_gofa_vision \
  --episodes 0,2,5-7
```

> **Note:** The replay only reproduces the recorded actions. Any randomness in the environment initialization is applied again when the episode is replayed. As a result, randomized objects or initial positions may differ from the original recording, which can make a successful episode appear to fail.


## Edit Dataset

To delete episodes 0, 2, and 5 in a dataset, use:

```bash
lerobot-edit-dataset \
  --root datasets/agx/<your_dataset> \
  --repo_id agx/<your_dataset> \
  --new_root datasets/agx/<your_new_dataset> \
  --operation.type delete_episodes \
  --operation.episode_indices "[0, 2, 5]"
```

To create a new dataset without some of the collected features, use:
```bash
lerobot-edit-dataset \
  --root datasets/agx/<your_dataset> \
  --repo_id agx/<your_dataset> \
  --new_root datasets/agx/<your_new_dataset> \
  --operation.type remove_feature \
  --operation.feature_names "['observation.images.over_the_shoulder_view', 'observation.images.side_view', 'observation.images.first_person_view']"
```

To recompute statistics to match relative actions, use:
```bash
uv run lerobot-edit-dataset \
  --root datasets/agx/franka_2000_test_edit \
  --repo_id agx/franka_2000_test_edit \
  --operation.type recompute_stats \
  --operation.relative_action true \
  --operation.chunk_size 50 \
  --operation.relative_exclude_joints "['gripper_action']" \
  --new_root datasets/agx/franka_2000_wow
```

### Convert between action spaces

Use `scripts/imitation_learning/convert_action_space.py` to create a copy of a dataset with its actions converted to a different action space.

For example, to convert end-effector actions to joint actions:

```bash
uv run scripts/imitation_learning/convert_action_space.py \
  --dataset-id agx/teleop_gofa_vision \
  --new-dataset-id agx/teleop_gofa_joint \
  --task-new-dataset agxcave/Lift-Cube-GoFa-Vision-v0 \
  --operation ee_to_joint \
  --on-exist overwrite
```

The script copies the source dataset to `new-dataset-id`, converts its actions and metadata, and recomputes its statistics. The source task defaults to the dataset's `robot_type`; override it with `--task`. `--task-new-dataset` supplies the target action scale and offset and becomes the converted dataset's `robot_type`.

For `ee_to_joint` and `joint_to_ee`, `--source-action-term` selects the action term on the source task to convert (default: `arm_action`). The same term name is used to obtain the target scale and offset from `--task-new-dataset`. Use `--converted-scale` and `--converted-offset` to override those target values.

> **Note:** `joint_to_ee` and `ee_to_joint` only support absolute (positional) actions. If the source dataset uses relative actions, convert them to absolute actions first.

For `ee_to_joint`, `observation.state` must start with the source robot's joint positions. Use `--joint-position-mode absolute` when these are absolute joint positions, or `--joint-position-mode rel_init` when they are relative to the robot's initial pose. The previous converted joint action is used as the IK seed for later frames in an episode.

To convert between absolute and relative actions, use `abs_to_rel` or `rel_to_abs`:

```bash
uv run scripts/imitation_learning/convert_action_space.py \
  --dataset-id agx/<absolute_action_dataset> \
  --new-dataset-id agx/<new_dataset> \
  --operation abs_to_rel \
  --on-exist overwrite
```

For absolute/relative conversions, the task stored as `robot_type` in the source dataset metadata determines whether actions are interpreted in joint or end-effector space.
> **Note:** The conversion script assumes that the first `N` entries in `observation.state` correspond to the joint positions, expressed either as absolute positions or relative to the robot's initial pose.


## Train Models
Detailed documentation for all available policies can be found in the LeRobot [Documentation](https://huggingface.co/docs/lerobot/main/en/index).

Use `scripts/imitation_learning/train_lerobot.py` for policy fine-tuning.
The wrapper uses Hydra configs from `scripts/imitation_learning/policy_configs`.
Select a config with `--config-name` and override settings with Hydra's dotted
syntax.

> **Note:** At the time of writing, the training and inference workflows have been tested
primarily with NVIDIA GR00T and Diffusion Policy.

> **Note:** If you encounter a `torch.OutOfMemoryError: CUDA out of memory error`,
  reducing the batch size may help.

### Configuration Shape
The following is an example of a minimal config file:

```yaml
output_dir: null  # defaults to outputs/<policy_type>/<dataset_id>/<yyyy-mm-dd-HH-MM-SS>
dataset_root: datasets
dataset_id: agx/franka_3000

steps: 20_000
batch_size: 32

policy:
  type: "groot"
  push_to_hub: false
```

This is roughly equivalent to:

```bash
lerobot-train \
--policy.type=groot \
--policy.push_to_hub=false \
--output_dir='outputs/<policy_type>/<dataset_id>/<yyyy-mm-dd-HH-MM-SS>' \
--dataset.repo_id=agx/franka_3000 \
--dataset.root=datasets/agx/franka_3000 \
--steps=20000 \
--batch_size=32
```

If `output_dir` is `null`, the wrapper creates a timestamped directory
under `outputs/<policy_type>/<dataset_id>/`.

Use `policy.path` to fine-tune from a saved LeRobot policy while loading the
saved policy config:

```yaml
policy:
  path: outputs/groot/agx/franka_3000/2026-07-03-12-34-56/checkpoints/last/pretrained_model
  push_to_hub: false
```

Use `policy.pretrained_path` only when you intentionally want to build the
policy config from the YAML/current defaults and load weights from a checkpoint.


### Output paths

To esure that hydra and training outputs gets saved togehter, we recommend having these lines in your config-files:
```yaml
# Keep Hydra metadata and training outputs in the same run directory.
# This is the expected directory layout for loading runs with --run-dir.
# Most users should leave these settings unchanged.
hydra:
  run:
    dir: ${run_dir}
  job:
    chdir: false
  sweep:
    dir: ${sweep_dir}
    subdir: ${hydra:job.num}
```
This makes it possible to find all relevant settings with the `--run-dir` flag during inference. More details on this can be found in the **Inference** section of this doc.

### Dataset Image Transforms

LeRobot image transforms can be configured under `dataset.image_transforms`.
Each transform under `tfs` is converted to LeRobot's `ImageTransformConfig`.

```yaml
dataset:
  image_transforms:
    enable: true
    max_num_transforms: 2
    random_order: false
    tfs:
      brightness:
        weight: 1.0
        type: ColorJitter
        kwargs:
          brightness: [0.8, 1.2]
      sharpness:
        weight: 0.5
        type: SharpnessJitter
        kwargs:
          sharpness: [0.5, 1.5]
```

### Optimizer And Scheduler

If `optimizer` is empty or has `type: policy`, the wrapper uses the selected
policy's optimizer preset. Custom optimizer configs use LeRobot optimizer types:

```yaml
use_policy_training_preset: false

optimizer:
  type: adamw
  lr: 1e-4
  betas: [0.9, 0.95]
  eps: 1e-8
  weight_decay: 0.01
  grad_clip_norm: 10.0

scheduler:
  type: cosine_decay_with_warmup
  num_warmup_steps: 1000
  num_decay_steps: 30000
  peak_lr: 1e-4
  decay_lr: 2.5e-6
```

When `use_policy_training_preset` is `true`, LeRobot may replace
custom optimizer and scheduler settings with policy presets during validation.
Set it to `false` when you want custom optimizer or scheduler settings to take
effect.

### Launching training

The following two commands launches the training script according to the settings in
`gr00t.yaml` and `diffusion.yaml`, respectivly..

```bash
uv run scripts/imitation_learning/train_lerobot.py --config-name gr00t
```
```bash
uv run scripts/imitation_learning/train_lerobot.py --config-name diffusion
```

Override settings from the command line with Hydra dotted syntax:
```bash
uv run scripts/imitation_learning/train_lerobot.py \
--config-name gr00t \
policy.path=<your_pretrained_path> \
batch_size=16
```

For distributed launch, run through `accelerate launch`.
```bash
uv run accelerate launch \
  --num_processes=1 \
  --mixed_precision=bf16 \
  scripts/imitation_learning/train_lerobot.py \
  --config-name gr00t
```

### Trained Model

Training outputs are stored under:

```text
<run_dir>/train
```

The value of `<run_dir>` is defined in the Hydra configuration.

The most recent trained model is saved to:

```text
<run_dir>/train/checkpoints/last/pretrained_model
```

The Hydra configuration used for the training run is stored in:

```text
<run_dir>/.hydra
```

### Resume Training
To resume training from a saved checkpoint, use the `resume_from` setting, and point to the chekpoint's `train_config.json`:
```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-path ../../<run_dir>/.hydra \
  --config-name config \
  +resume_from=<run_dir>/train/checkpoints/last/pretrained_model/train_config.json
```
In this example, `--config-path` and `--config-name` points to the config file saved in the original `run_dir`. This ensures that settings are identical to the original run.
> **Note**: `resume_from` replaces and combines LeRobot's `--config_path` and `resume=true`.
## Inference

When running inference, pass the `run-dir` from the training config as `--run-dir`:
By default, the play scripts load the latest checkpoint from:

```text
<run_dir>/train/checkpoints/last/pretrained_model
```

To load a different checkpoint, specify it with the `--checkpoint` flag.

Alternatively, use `--model-path <path>/pretrained_model` to load a LeRobot pretrained model directly.

When using `--model-path`, you must also specify `--config-name` with a configuration that contains compatible task and dataset settings.


## Run Synchronous Inference

Synchronous inference runs policy evaluation and simulation in the same process. To run one episode of a trained GR00T policy and save it as a video, run:

```bash
uv run scripts/imitation_learning/play_lerobot.py \
  --run-dir outputs/groot/2026-07-03_12-34-56 \
  --task-prompt "lift cube" \
  --num-episodes 1 \
  --video \
  hydra.run.dir=. \
  hydra.output_subdir=null
```

The video will be saved in a `video/` subdirectory next to the loaded
`pretrained_model` directory.

`hydra.output_subdir=null` and `hydra.output_subdir=null` suppresses the creation of a hydra log directory for the inference run.

## Run Asynchronous Inference

Asynchronous inference separates the policy server from the AGXCave robot
client. This is useful for heavier policies because action chunks can be
computed on the GPU while the client continues stepping the environment.

Start the policy server in one terminal:

```bash
uv run python scripts/imitation_learning/serve_lerobot_async.py \
  --host=127.0.0.1 \
  --port=8080 \
  --fps=60
```

Then start an AGXCave robot client in another terminal:

```bash
uv run scripts/imitation_learning/play_lerobot_async.py \
  --server-address 127.0.0.1:8080 \
  --run-dir outputs/groot/2026-07-03_12-34-56 \
  --task-prompt "lift cube" \
  --policy-device cuda \
  --client-device cpu \
  --actions-per-chunk 16 \
  --aggregate-fn-name weighted_average \
  --chunk-size-threshold 0.5 \
  hydra.run.dir=. \
  hydra.output_subdir=null
```

Key async settings:

- `--actions-per-chunk`: number of future actions requested from the policy at
  once.
- `--chunk-size-threshold`: when the queued action count falls below this
  fraction of the chunk size, the client sends a new observation to the server.
- `--aggregate-fn-name`: how overlapping action chunks are combined.
- `--policy-device`: device used by the policy server, normally `cuda`.
- `--client-device`: device used by the robot client, normally `cpu`.

It is not necessesary to specify more setting beyond `--run-dir`. Default values will be used.

> **Note:** Currently, diffusion policy does not work with async inference. This is because of how diffusion policy predicts action chunks and might be fixed in future LeRobot releases ([issue](https://github.com/huggingface/lerobot/issues/3445)).


## Hydra Sweep
```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name diffusion_state_only \
  --multirun \
  steps=30000 \
  +policy.noise_scheduler_type="DDPM" \
  +policy.num_train_timesteps=1000

```
```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name diffusion_state_only \
  --multirun \
  steps=10000 \
  +policy.clip_sample=false \
  policy.horizon=16,32 \
  policy.n_action_steps=8,16
  wandb.enable=true

```
