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

Training policies with the LeRobot ecosystem requires Python 3.12 or later and the `learn` extra:

```bash
uv sync --extra learn
```

> **Note**: Some LeRobot policies needs specifically Python 3.12 or Python 3.13. This includes Gr00t and HIL-SERL.


### Hugging Face Authentication
To access pretrained models from Hugging Face, you need to log in with a Hugging Face access token on the machine that will train or run the policy. Some models also require accepting their license terms on Hugging Face before access is granted.
```bash
huggingface-cli login
```

## Setting up compatible AGXCave task
AGXCave tasks can be recorded in LeRobot format using their observation groups. To train or run a specific policy, ensure the dataset provides the features that policy expects. Typically this includes `state`, and `images` and/or `environment_state`.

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
- `--keep-infeasible-actions`: retain frames whose task-space actions were
  rejected by the inverse kinematics solver. Such frames are filtered by default. Datasets collected with
  this option contain `annotation.action_was_accepted`, where `-1` means not
  evaluated, `0` means rejected, and `1` means accepted.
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

### Collect data by teleoperating:
```bash
uv run scripts/imitation_learning/collect_dataset.py \
  --task agxcave/Trenching-Vision-Easy-v0 \
  --dataset-id agx/teleop_trenching_vision \
  --task-instruction "dig a hole" \
  --teleop-device keyboard \
  --control human \
  --num-episodes 10 \
  --on-exist append
```

### Collect data with pretrained policy:

You can also collect observations while replaying an RL-trained policy. Use --task for the environment you want to record, and --policy-task for the environment configuration used to train the policy. They may be the same. Setting them differently lets you record additional or different observations while retaining an action space compatible with the trained policy.
```bash
uv run scripts/imitation_learning/collect_dataset.py \
  --task <name-of-task-with-desired-observations> \
  --dataset-id agx/<name> \
  --task-instruction "solve task" \
  --control policy \
  --policy-task <name-of-task-with-pretrained-policy> \
  --load-run 0000-00-00_00-00-00 \
  --headless \
  --num-episodes 30 \
  --num-envs 4 \
  --on-exist overwrite
```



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
LeRobot provides the option to edit datasets with `lerobot-edit-dataset`. For all options, refer to the LeRobot documentation.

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

### Convert between action spaces

Use `scripts/imitation_learning/convert_action_space.py` to create a copy of a dataset with its actions converted to a different action space.

For example, to convert end-effector actions to joint actions:

```bash
uv run scripts/imitation_learning/convert_action_space.py \
  --dataset-id agx/<original_dataset> \
  --new-dataset-id agx/<converted_dataset> \
  --task-new-dataset agxcave/<name-of-task-with-joint-space-actions> \
  --operation ee_to_joint \
  --on-exist overwrite
```

The script copies the source dataset to `new-dataset-id`, converts its actions and metadata, and recomputes its statistics. The source task defaults to the original dataset's `robot_type` metadata; override it with `--task`. `--task-new-dataset` supplies the target action scale and offset and becomes the converted dataset's `robot_type`.

`--source-action-term` selects the action term on the source task to convert (default: `arm_action`). Its position is resolved from the source task's action manager, so the dataset action layout must match that task. The same term name is used to obtain the target scale and offset from `--task-new-dataset`. Use `--converted-scale` and `--converted-offset` to override those target values.

> **Note:** `joint_to_ee` and `ee_to_joint` only support absolute (positional) actions. If the source dataset uses relative actions, convert them to absolute actions first.

To convert between absolute and relative actions, use `abs_to_rel` or `rel_to_abs`:

```bash
uv run scripts/imitation_learning/convert_action_space.py \
  --dataset-id agx/<absolute_action_dataset> \
  --new-dataset-id agx/<new_dataset> \
  --operation abs_to_rel \
  --on-exist overwrite
```

For absolute/relative conversions, the task stored as `robot_type` in the source dataset metadata determines whether actions are interpreted in joint or end-effector space.
Only the selected action term is converted. Action dimensions belonging to other terms, such as gripper commands, are copied unchanged.

> **Note:** For conversions that use joint state, the script assumes that the first `N` entries in the feature selected by `--state-feature` correspond to the joint positions, expressed either as absolute positions or relative to the robot's initial pose. The selected feature defaults to `observation.state`. Use `--joint-position-mode absolute` when the joint positions are absolute, or `--joint-position-mode rel_init` when they are relative to the robot's initial pose.


## Train Models
Detailed documentation for all available policies can be found in the LeRobot [Documentation](https://huggingface.co/docs/lerobot/main/en/index).

Use `scripts/imitation_learning/train_lerobot.py` for policy fine-tuning.
Bundled training recipes are located in
[`training_configs/lerobot`](../training_configs/lerobot/), relative to the repository root.
The bundled recipes are `act`, `diffusion`, and `gr00t`;
select one by filename stem using `--config-name` and override settings with
Hydra's dotted syntax.

The bundled recipes leave `dataset_id` unset (`???`). Supply the ID of a dataset under `dataset_root`, either
by changing the recipe's `dataset_id` value or by overriding it when launching
training, for example: `dataset_id=agx/my_dataset`. With the default
`dataset_root: datasets`, this resolves to `datasets/agx/my_dataset`.

You can create your own recipe by copying one of the bundled YAML files to
`training_configs/lerobot/<your_recipe>.yaml`, adapting its settings, and launching it
with `--config-name <your_recipe>`.

> **Note:** At the time of writing, the training and inference workflows have been tested
primarily with ACT and Diffusion Policy.

> **Note:** If you encounter a `torch.OutOfMemoryError: CUDA out of memory error`,
  reducing the batch size may help.

### Configuration Shape
The following is an example of a minimal config file:

```yaml
defaults:
  - override hydra/job_logging: disabled  # Suppress the creation of an (empty) log file
  - _self_

run_dir: outputs/${policy.type}/${now:%Y-%m-%d_%H-%M-%S}
sweep_dir: outputs/${policy.type}/sweeps/${now:%Y-%m-%d_%H-%M-%S}

dataset_root: datasets
dataset_id: ???

steps: 20_000
batch_size: 32

policy:
  type: "groot"
  push_to_hub: false

hydra:
  run:
    dir: ${run_dir}
  job:
    chdir: false
```

This is roughly equivalent to:

```bash
lerobot-train \
--policy.type=groot \
--policy.push_to_hub=false \
--output_dir='outputs/<policy_type>/<yyyy-mm-dd_HH-MM-SS>/train' \
--dataset.repo_id=agx/my_dataset \
--dataset.root=datasets/agx/my_dataset \
--steps=20000 \
--batch_size=32
```

The wrapper derives LeRobot's output directory as `<run_dir>/train` from
Hydra's runtime output directory; it does not read an `output_dir` setting.


### Output paths

To esure that hydra and training outputs gets saved together, we recommend having these lines in your config-files:
```yaml
# Keep Hydra metadata and training outputs in the same run directory.
# Checkpoints are stored under <run_dir>/train/checkpoints/.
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
For inference, pass the checkpoint’s `pretrained_model` directory directly. Playback does not require the training Hydra configuration or dataset; see **Inference** below.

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

### Launching training

The following two commands launch the training script according to the settings
in `gr00t.yaml` and `diffusion.yaml`, respectively. Replace the example dataset
ID with the ID of your local dataset.

```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name gr00t \
  dataset_id=agx/my_dataset
```
```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name diffusion \
  dataset_id=agx/my_dataset
```

Override settings from the command line with Hydra dotted syntax:
```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name gr00t \
  dataset_id=agx/my_dataset \
  policy.path=<your_pretrained_path> \
  batch_size=16
```

For distributed launch, run through `accelerate launch`.
```bash
uv run accelerate launch \
  --num_processes=1 \
  --mixed_precision=bf16 \
  scripts/imitation_learning/train_lerobot.py \
  --config-name gr00t \
  dataset_id=agx/my_dataset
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
> **Note**: `resume_from` replaces and combines LeRobot's `--config_path` and `resume=true`. Resuming reuses the existing `<run_dir>/train` directory and ignores `on_exist` so that the checkpoint is preserved.
## Inference

The unified play command requires the full path to a LeRobot `pretrained_model`
directory. For a training checkpoint, pass its nested model directory directly:

```text
<run_dir>/train/checkpoints/last/pretrained_model
```

Playback restores the policy configuration and saved pre/post-processors from
that directory; it does not require the training run's Hydra configuration or
the training dataset:

```bash
uv run agxcave play lerobot agxcave/<task-id> <path>/pretrained_model
```

The task environment must expose the same observation and action feature names
and shapes as the checkpoint. Playback validates this before evaluating the
policy.


## Run Synchronous Inference

Synchronous inference runs policy evaluation and simulation in the same process. To run one episode of a trained GR00T policy and save it as a video, run:

```bash
uv run agxcave play lerobot \
  agxcave/<task-id> \
  outputs/groot/2026-07-03_12-34-56/train/checkpoints/last/pretrained_model \
  --task-prompt "lift cube" \
  --num-episodes 1 \
  --video
```

The video will be saved in a `video/` subdirectory next to the loaded
`pretrained_model` directory.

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
uv run python scripts/imitation_learning/play_lerobot_async.py \
  agxcave/<task-id> \
  outputs/groot/2026-07-03_12-34-56/train/checkpoints/last/pretrained_model \
  --server-address 127.0.0.1:8080 \
  --task-prompt "lift cube" \
  --device cuda \
  --client-device cpu \
  --n-action-steps 16 \
  --num-episodes 1 \
  --aggregate-fn-name weighted_average \
  --chunk-size-threshold 0.5
```

Key async settings:

- `--n-action-steps` (alias `--actions-per-chunk`): number of future actions
  requested per chunk; defaults to 16.
- `--chunk-size-threshold`: when the queued action count falls below this
  fraction of the chunk size, the client sends a new observation to the server.
- `--aggregate-fn-name`: how overlapping action chunks are combined.
- `--device` (alias `--policy-device`): device used by the policy server;
  defaults to CUDA when available, otherwise CPU.
- `--client-device`: device used by the robot client, normally `cpu`.

Only the positional task identifier and checkpoint path are required. Like
synchronous playback, the async script loads policy features from `config.json`
and validates them against the task environment, without loading a dataset or
Hydra config. The policy server must be able to access the same checkpoint path,
including the saved pre/post-processors.

Shared options include `--task-prompt`, `--seed`, `--max-steps`,
`--num-episodes` (default 10), `--video`, `--headless`, `--render-interval`,
`--rcs`, and `--log-level`. Video is saved next to `pretrained_model` in `video/`.
AGX arguments can be passed after `--`.

`--fps` defaults to the task's simulation control rate. Set the server's `--fps`
to the same rate. The old `--run-dir`, `--checkpoint`, `--model-path`, `--task`,
and Hydra overrides are replaced by the positional task and checkpoint path.


## Hydra Sweep

Use `--multirun` to launch a Hydra sweep. This is useful for comparing different hyperparameter configurations. Hydra runs one training job for every combination of comma-separated override values and stores each job under:

`<sweep_dir>/<job_number>`,

where `<sweep_dir>` is set in the hydra config, for example with:
```yaml
# Save paths for normal training, and hyperparameter sweeping, respectively.
run_dir: outputs/${policy.type}/${now:%Y-%m-%d_%H-%M-%S}
sweep_dir: outputs/${policy.type}/sweeps/${now:%Y-%m-%d_%H-%M-%S}
```
The following command launches four sequential jobs using each combination of specified overrides:
```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name diffusion \
  dataset_id=agx/my_dataset \
  --multirun \
  steps=10000 \
  policy.clip_sample=false \
  policy.horizon=16,32 \
  policy.n_action_steps=8,16 \
  wandb.enable=true
```
If the hyperparameters do not already exist in the hydra config, use a `+` in front of them:
```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name diffusion \
  dataset_id=agx/my_dataset \
  --multirun \
  steps=30000 \
  +policy.noise_scheduler_type="DDPM" \
  +policy.num_train_timesteps=1000
```
