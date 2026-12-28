# Imitation learning with LeRobot

This guide shows the usual imitation-learning workflow for AGX Cave tasks with
[LeRobot](https://huggingface.co/docs/lerobot/main/en/):

1. collect demonstrations from an AGX Cave environment,
2. inspect the generated LeRobot dataset,
3. train or fine-tune a policy,
4. run the trained policy back inside AGX Cave.

## Available policies

AGX Cave installs dependencies for the following policies:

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
- DM0.5
- FastWAM
- LongWAM
- Flux3
- Evo1
- FineART-VLA
- LingBot-VA
- LingBot-VLA 2.0
- WALL-OSS 0.5
- G0.5
- LaWAM
- Cosmos3 Nano and Edge

> **Note:** Training and inference have been tested with ACT and Diffusion Policy.
Other listed policies may not have been verified.

To use a policy from another project, [install its LeRobot plugin](#install-and-train-a-custom-policy).

## Prerequisites

Training and playing policies with the LeRobot ecosystem requires Python 3.12 or later and the `lerobot` extra (also included in `learn`):

```bash
uv sync --extra lerobot
```

> **Note**: Some LeRobot policies needs specifically Python 3.12 or Python 3.13. This includes Gr00t and HIL-SERL.


### Hugging Face Authentication
To access pretrained models from Hugging Face, you need to log in with a Hugging Face access token on the machine that will train or run the policy. Some models also require accepting their license terms on Hugging Face before access is granted.
```bash
uv run hf auth login
```

## Configuring an AGX Cave task for LeRobot

Configure your task's observation groups to provide the features expected by
your policy. Common groups include `state`, `images`, and `environment_state`.
See the WARA Challenge task's [observation configuration](https://github.com/Algoryx/agxcave/blob/main/agxcave/agxtasks/WARA/config/wara_task_cfg.py)
for an example.


### RGB and depth images

Set `concatenate_terms=False` on the `images` group. Each term has shape
`(batch, channels, height, width)` and is recorded separately.

- **Three channels** — interpreted as RGB images, optionally stored as MP4 with `--use-videos`.
- **One channel** — interpreted as depth images, must be in **meters**. The collector stores it in
  millimeters as `float32` images, even with `--use-videos`.

The collector assumes meters without checking the camera's output unit.
When using the `mdp.camera_depth()` observation function, leave `max_depth` unset to preserve the original depth values.
Set `depth_unit: 1.0` in OpenPLX or convert to meters in your observation function.

Pixels facing empty space can report very large finite distances that skew
normalization statistics. In `mdp.camera_depth()`, setting `invalid_value`
alone replaces only NaN and infinity. If you also set `valid_depth_range`
in the camera's output units, the function replaces readings outside that
range with `invalid_value`.

## Dataset Names and Paths

LeRobot identifies datasets with a `repo_id`, for example
`agx/my_dataset`. In AGX Cave local runs, that id is stored under the
dataset root:

```text
datasets/agx/my_dataset
```

## Collect Demonstrations

Use `scripts/imitation_learning/collect_dataset.py` to record episodes from an
AGX Cave task into LeRobot format.

See all collection options with:

```bash
uv run scripts/imitation_learning/collect_dataset.py --help
```

### Collection settings

- Human control requires one environment and a visible window. Parallel collection
  (`--num-envs`) supports random or policy control.
- By default, episodes end at the task's step limit or on a teleoperation
  termination request. Use `--max-steps` to override the step limit.
  With `--keep-task-terminations`, the task keeps its own step limit and rules
  for ending episodes early, and the collector ignores `--max-steps`.
- Frames with actions rejected by inverse kinematics are filtered by default.
  `--keep-infeasible-actions` retains them and adds `annotation.action_was_accepted`
  (`-1`: not evaluated, `0`: rejected, `1`: accepted).
- New datasets default to the task's command frequency. Use `--fps` to set
  the timestamp rate without resampling actions.
- `--realtime` controls simulation pacing without changing the dataset frame rate.

Pass AGX viewer arguments after `--`.

### Collect data by teleoperating:
```bash
uv run scripts/imitation_learning/collect_dataset.py \
  --task agxcave/Wara-Challenge-Task-Space-v1 \
  --dataset-id agx/teleop_wara_challenge \
  --task-instruction "Lift the part" \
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
  --policy-run-dir agxcave_outputs/sb3/<task>/<experiment>/<timestamp> \
  --headless \
  --num-episodes 30 \
  --num-envs 4
```

## Inspect the Dataset

Before training, it may be useful to inspect the dataset to see that it looks correct.

### Dataset visualization
Open the dataset viewer and inspect the collected data:

```bash
uv run lerobot-dataset-viz \
  --mode local \
  --root datasets/agx/my_dataset \
  --repo-id agx/my_dataset \
  --episode-index 0
```
> **Note**: Currently, metrics logged under `environment_state` is not being displayed by the viz. (Hardcoded in `.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_dataset_viz.py`)

### Replay collected episodes
Replay episodes 0, 2, 5, 6, and 7:

```bash
uv run scripts/imitation_learning/replay_lerobot.py \
  --dataset-id agx/my_dataset \
  --episodes 0,2,5-7
```

> **Note:** The replay only reproduces the recorded actions. Any randomness in the environment initialization is applied again when the episode is replayed. As a result, randomized objects or initial positions may differ from the original recording, which can make a successful episode appear to fail.


## Edit Dataset
LeRobot provides the option to edit datasets with `lerobot-edit-dataset`. For all options, refer to the LeRobot documentation.

To delete episodes 0, 2, and 5 in a dataset, use:

```bash
uv run lerobot-edit-dataset \
  --root datasets/agx/<your_dataset> \
  --repo_id agx/<your_dataset> \
  --new_root datasets/agx/<your_new_dataset> \
  --operation.type delete_episodes \
  --operation.episode_indices "[0, 2, 5]"
```

To create a new dataset without some of the collected features, use:
```bash
uv run lerobot-edit-dataset \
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
  --operation ee_to_joint
```

The script copies the source dataset to `new-dataset-id`, converts its actions and metadata, and recomputes its numeric statistics while preserving image and depth statistics. The source task defaults to the original dataset's `robot_type` metadata; override it with `--task`. `--task-new-dataset` supplies the target action scale and offset and becomes the converted dataset's `robot_type`.

`--source-action-term` selects the action term on the source task to convert (default: `arm_action`). Its position is resolved from the source task's action manager, so the dataset action layout must match that task. The same term name is used to obtain the target scale and offset from `--task-new-dataset`. Use `--converted-scale` and `--converted-offset` to override those target values.

> **Note:** `joint_to_ee` and `ee_to_joint` only support absolute (positional) actions. If the source dataset uses relative actions, convert them to absolute actions first.

To convert between absolute and relative actions, use `abs_to_rel` or `rel_to_abs`:

```bash
uv run scripts/imitation_learning/convert_action_space.py \
  --dataset-id agx/<absolute_action_dataset> \
  --new-dataset-id agx/<new_dataset> \
  --operation abs_to_rel
```

For absolute/relative conversions, the task stored as `robot_type` in the source dataset metadata determines whether actions are interpreted in joint or end-effector space.
For pose actions, `abs_to_rel` matches the recorded orientation within the rotation action bounds of `--task-new-dataset`, or within the source task's bounds when no destination task is supplied. If the converter cannot find a matching command within those bounds, it reports the failing frame. Use `--drop-failed-episodes` to skip episodes with such frames.
For pose actions, `rel_to_abs` uses the source task's `tilt_frame`. `abs_to_rel` uses the target task's `tilt_frame` when `--task-new-dataset` is supplied and the source task's setting otherwise.
Only the selected action term is converted. Action dimensions belonging to other terms, such as gripper commands, are copied unchanged.

> **Note:** For conversions that use joint state, the script assumes that the first `N` entries in the feature selected by `--state-feature` correspond to the joint positions, expressed either as absolute positions or relative to the robot's initial pose. The selected feature defaults to `observation.state`. Use `--joint-position-mode absolute` when the joint positions are absolute, or `--joint-position-mode rel_init` when they are relative to the robot's initial pose.

#### Previous actions in converted datasets

The converter warns about recorded previous-action observations, which still contain values from the source action space. Before training on a converted WARA recording, remove `observation.action_history` with `lerobot-edit-dataset --operation.type remove_feature`, or omit it from `policy.input_features`. Cube-lift packs its previous actions into `observation.policy`. If you need the other values in that group, record with its previous-action term disabled.

[LeRobot temporal sampling](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) replaces `sample["action"]` with the requested window. For single-step training on a 10 FPS dataset, request both the previous converted action (`-0.1` seconds) and the current training target (`0.0` seconds).

```python
import torch
from lerobot.datasets import LeRobotDataset

dataset = LeRobotDataset(
    repo_id="agx/converted_dataset",
    root="datasets/agx/converted_dataset",
    delta_timestamps={"action": [-0.1, 0.0]},
)


def history_and_target(sample):
    history, target = sample["action"]
    if sample["action_is_pad"][0]:
        history = torch.zeros_like(history)
    return history, target
```

At the start of each episode, LeRobot repeats the first action to pad the missing history. Zeroing that entry matches AGX Cave's reset behavior and keeps the target out of the policy input. For actions A and B, the first two `(history, target)` pairs are `(zero, A)` and `(A, B)`.

LeRobot training derives the time offsets from the policy configuration. To use this example in training, the policy or processor must pass only `history` as the previous-action input and keep `target` for the loss.

## Train a policy

Use `scripts/imitation_learning/train_lerobot.py` to train or fine-tune a policy.
See the [LeRobot documentation](https://huggingface.co/docs/lerobot/main/en/index)
for details about the available policies.

### Start training

Example configurations for `act`, `diffusion`, and `gr00t` are available in
[`training_configs/lerobot`](https://github.com/Algoryx/agxcave/tree/main/training_configs/lerobot).
These provide minimal working examples. Adapt the policy and training settings
to your task and dataset.

The example configurations leave `dataset_id` unset (`???`). Supply the ID of
your local dataset when launching training. With the default `dataset_root: datasets`,
`dataset_id=agx/my_dataset` resolves to `datasets/agx/my_dataset`.

From the repository root, launch training with:

```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name act \
  dataset_id=agx/my_dataset
```

Replace `agx/my_dataset` with your dataset ID. Use `--config-name` to select
a configuration by its filename without the `.yaml` extension.

> **Note:** If you run out of GPU memory, try reducing the batch size.
> See [Adjust the configuration](#adjust-the-configuration).

### Adjust the configuration

#### Command-line overrides

Use command-line overrides to change settings without editing the YAML file.
Use dot notation to override nested settings such as `policy.horizon`.

For example, to train Diffusion Policy with a batch size of 16 and a horizon
of 32, run:

```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name diffusion \
  dataset_id=agx/my_dataset \
  batch_size=16 \
  policy.horizon=32
```

#### Select policy inputs

Training from scratch uses all observation features by default. If your policy only
supports a subset of these features, select them using `policy.input_features`
or [remove unused features from the dataset](#edit-dataset).
For example, some policies accept RGB images but do not support
single-channel depth images.


#### Create a custom configuration

Copy one of the example YAML files to `training_configs/lerobot/<your_config>.yaml`,
adapt its settings, and launch training with `--config-name <your_config>`.

The training wrapper provides defaults for task lookup and Hydra output paths.
The following example specifies the dataset, policy, and training settings.

```yaml
defaults:
  - override hydra/job_logging: disabled
  - _self_

dataset_root: datasets
dataset_id: ???

device: cuda
steps: 20_000
batch_size: 32

policy:
  type: "groot"
  push_to_hub: false
```

#### Dataset image transforms

Configure augmentation under `dataset.image_transforms`; see LeRobot's
[image transforms documentation](https://huggingface.co/docs/lerobot/v0.7.0/lerobot-dataset-v3#image-transforms)
for the available settings.

### Find training outputs

The default run directory is
`agxcave_outputs/lerobot/<policy.type>/<task>/<timestamp>/`, relative to the
launch directory.

- Training output: `<run_dir>/train`
- Latest model: `<run_dir>/train/checkpoints/last/pretrained_model`
- Saved configuration: `<run_dir>/.hydra`

Set `run_dir=/path/to/run` to choose another location; the wrapper does not read
an `output_dir` setting. New runs stop if `train/` already exists. For
single-process training, `on_exist=overwrite` replaces it.

For sweep output paths and overrides, see [Run a parameter sweep](#run-a-parameter-sweep).

### Fine-tune or resume

Fine-tuning starts a new run from saved policy weights, with fresh optimizer state
and a training step count of zero. Resuming restores the weights, optimizer state,
and training step to continue an interrupted run.

To fine-tune, use `policy.path` to load a saved policy's configuration and weights:
```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name gr00t \
  dataset_id=agx/my_dataset \
  +policy.path=<your_pretrained_path>
```

To resume, load the original run's saved configuration and point `resume_from` to the
checkpoint's `train_config.json`. Set `run_dir` to keep writing to the original
directory:
```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-path ../../<run_dir>/.hydra \
  --config-name config \
  run_dir=<run_dir> \
  ++resume_from=<run_dir>/train/checkpoints/last/pretrained_model/train_config.json
```
The `++` prefix adds `resume_from` on the first resume and overrides it on later resumes.
Here, `<run_dir>` is relative to the project root; Hydra resolves
`--config-path` relative to the training script, hence the `../../` prefix.
Resume preserves existing training output regardless of `on_exist`.


### Install and train a custom policy

AGX Cave supports custom LeRobot policies through LeRobot's plugin system.
Installed policy plugins are automatically discovered at startup for both
training and playback.

Policy plugin packages follow the naming convention `lerobot_policy_<name>`.
Make sure the plugin is compatible with the version of LeRobot used by
AGX Cave.

The examples below use `lerobot_policy_my_policy` as the package name and
`my_policy` as the registered policy type.

#### Install the plugin

From the AGX Cave repository root, install the plugin using one of the
following methods.

For a published package, install it by name:

```bash
uv add lerobot_policy_my_policy
```

For a local plugin, specify the path to the directory containing its
`pyproject.toml`:

```bash
uv add --editable ../lerobot_policy_my_policy
```

An editable installation allows you to modify the plugin's source code
without reinstalling it.

#### Configure and train the policy

Create a training configuration in `training_configs/lerobot/my_policy.yaml`.
Set `policy.type` to the registered policy type specified in the plugin's
documentation and add any policy-specific settings.

```yaml
dataset_root: datasets
dataset_id: ???
device: null

policy:
  type: my_policy
  push_to_hub: false
```

Make sure your dataset contains the observations and actions expected by
the policy.

Start training with the new configuration:

```bash
uv run --extra lerobot scripts/imitation_learning/train_lerobot.py \
  --config-name my_policy \
  dataset_id=agx/my_dataset
```

Replace `agx/my_dataset` with your dataset ID.

Once trained, the policy can be used for [inference](#inference) in the
same way as a built-in policy.

For instructions on developing and packaging your own policy, see
[LeRobot's plugin authoring guide](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/bring_your_own_policies.mdx#path-a-out-of-tree-plugin).

> **Troubleshooting**
>
> - If AGX Cave reports an **unknown policy type**, check the startup logs for
>   plugin import errors and verify that `policy.type` matches the registered type.
> - If LeRobot 0.7.0 raises a **`KeyError`** when you [fine-tune or resume training](#fine-tune-or-resume)
>   or run [asynchronous inference](#asynchronous-inference), check that the saved
>   pipeline includes the step named in the error, such as `device_processor`.


### Run a parameter sweep

Use Hydra's `--multirun` with comma-separated values to run every combination.
This example launches four sequential training jobs:

```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name diffusion \
  --multirun \
  dataset_id=agx/my_dataset \
  policy.horizon=16,32 \
  policy.n_action_steps=8,16
```

Sweep jobs use
`agxcave_outputs/lerobot/<policy.type>/<task>/sweeps/<timestamp>/<job-number>/`.
Override the location with `sweep_dir=/path/to/sweep`. When sweeping over multiple
datasets, supply a shared `task=<task-id>` or an explicit `sweep_dir`.

### Distributed training

For distributed launch, use `torchrun`. Use `--nproc_per_node` to select the number of GPU
processes; the example below starts one process.
```bash
uv run torchrun --standalone --nproc_per_node=1 \
  scripts/imitation_learning/train_lerobot.py \
  --config-name act \
  dataset_id=agx/my_dataset \
  run_dir=agxcave_outputs/lerobot/act/<my-run>
```

Multi-process training requires an explicit `run_dir` and does not support `on_exist=overwrite` or Hydra multirun. To run multiple trials, launch each with a separate `torchrun` command and a distinct `run_dir`.

See LeRobot's [multi-GPU training guide](https://huggingface.co/docs/lerobot/v0.7.0/multi_gpu_training) for FSDP2 and other distributed training options.

## Inference

Pass the saved `pretrained_model` directory to the playback commands. Playback
restores its policy configuration and pre/post-processors.

The task environment must expose the same observation and action feature names
and shapes as the checkpoint.


### Synchronous Inference

Synchronous inference runs policy evaluation and simulation in the same process:

```bash
uv run agxcave play lerobot agxcave/<task-id> <path>/pretrained_model
```

See all playback options with:

```bash
uv run agxcave play lerobot --help
```

For policies that use depth images, the task must provide depth observations
in meters, just as during collection. Playback automatically converts them
to the unit used during training.

Playback reads this unit from `dataset.depth_output_unit` in the checkpoint's
`train_config.json`. If the file or setting is missing, it assumes LeRobot's
default of millimeters.

### Asynchronous Inference

Run the policy in a server process while an AGX Cave client runs the simulation.
The client continues executing predicted actions while the policy
computes the next action chunk, reducing pauses caused by inference.

Exporting the deployment configuration and running the client require a sourced
AGX Dynamics environment. The server requires the LeRobot extra and can run
without AGX.

Use [synchronous inference](#synchronous-inference) for checkpoints that use
depth inputs. The pinned LeRobot release requires RGB for visual inputs in its
[remote policy server](https://huggingface.co/docs/lerobot/v0.7.0/en/remote_inference#schema-camera-names-and-checkpoint-requirements).

First, create `deployment.yaml` from your task and checkpoint:

```bash
uv run agxcave play-async lerobot export-contract \
  agxcave/<task-id> <path>/pretrained_model \
  --deployment my-policy
```

Start the server in one terminal:

```bash
uv run agxcave play-async lerobot server
```

Leave the server running. In a second terminal, source AGX, change to the same
directory, and start the client:

```bash
uv run agxcave play-async lerobot client \
  agxcave/<task-id> my-policy \
  --num-episodes 2
```

Use the same task ID and deployment name (`my-policy` in this example) in the
export and client commands.

The commands use `deployment.yaml` by default. For another file, use `--output`
when exporting, `--config` on the server, and `--contract` on the client.

To run the server on a separate machine:

1. Export the configuration with `--listen-endpoint tcp/0.0.0.0:7447`.
2. Copy the YAML file and checkpoint to the server machine, keeping the YAML file
   on the client machine too.
3. Start the server there with `--model <server-path>/pretrained_model` to override
   the checkpoint path stored in the YAML file.
4. Start the client with `--endpoint tcp/<server-host>:7447` to connect to the
   server.

Playback outputs are saved to
`agxcave_outputs/lerobot/<deployment>/<task>/<timestamp>/play/`.
Use `--output-dir` to choose a different output directory and `--video` to record
playback. See each command’s `--help` for additional options.

[All guides](../README.md#guides)
