# Using the LeRobot Ecosystem with AGXCave

This guide shows the usual imitation-learning workflow for AGXCave tasks with
[LeRobot](https://huggingface.co/docs/lerobot/main/en/):

1. collect demonstrations from an AGXCave environment,
2. inspect the generated LeRobot dataset,
3. fine-tune a policy,
4. run the trained policy back inside AGXCave.

## Available Policies

AGXCave installs dependencies for the policies below. Listing a policy does not
guarantee that training or playback has been verified with AGXCave.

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

## Prerequisites

Training and playing policies with the LeRobot ecosystem requires Python 3.12 or later and the `lerobot` extra (also included in `learn`):

```bash
uv sync --extra lerobot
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
`agx/my_dataset`. In AGXCave local runs, that id is stored under the
dataset root:

```text
datasets/agx/my_dataset
```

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
- `--realtime`: target simulation speed relative to wall-clock time. The default
  is `1` for visible runs and `0` for headless runs. Use `0` to disable pacing or
  `0.5` for half speed. Collection
  can run slower if simulation or recording is costly; this does not change `--fps`.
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
- `--policy-run-dir`: required for policy collection; the explicit SB3 run
  directory, such as `agxcave_outputs/sb3/<task>/<experiment>/<timestamp>`.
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
  --policy-run-dir agxcave_outputs/sb3/<task>/<experiment>/<timestamp> \
  --headless \
  --num-episodes 30 \
  --num-envs 4 \
  --on-exist overwrite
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
The wrapper supplies task lookup and Hydra output defaults. A custom recipe
only needs its dataset, policy, and training settings, for example:

```yaml
defaults:
  - override hydra/job_logging: disabled  # Suppress the creation of an (empty) log file
  - _self_

dataset_root: datasets
dataset_id: ???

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
--output_dir='agxcave_outputs/lerobot/<policy_type>/<task>/<timestamp>/train' \
--dataset.repo_id=agx/my_dataset \
--dataset.root=datasets/agx/my_dataset \
--steps=20000 \
--batch_size=32
```

The wrapper derives LeRobot's output directory as `<run_dir>/train` from
Hydra's runtime output directory; it does not read an `output_dir` setting.


### Output paths

The default save path for runs is
`agxcave_outputs/lerobot/<policy.type>/<task>/<timestamp>/`, relative to the
directory where the command is launched. LeRobot checkpoints and training state
are saved in the `train/checkpoints/` subdirectory, and Hydra metadata is saved
in `.hydra/`.

Set `run_dir=/path/to/run` to choose a different destination. By default, a new
training run stops if its `train/` directory already exists, leaving existing
files unchanged. Set `on_exist=overwrite` to delete and replace that directory.

Sweep jobs are saved under
`agxcave_outputs/lerobot/<policy.type>/<task>/sweeps/<timestamp>/<job-number>/`.
Set `sweep_dir=/path/to/sweep` to choose a different location. When sweeping over
multiple datasets, pass a shared task ID using `task=<task-id>`, or set
`sweep_dir=<path>` to choose the sweep directory directly.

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

For distributed launch, use `torchrun` and configure mixed precision through
LeRobot's `accelerator` section. Use `--nproc_per_node` to select the number of GPU
processes; the example below starts one process.
```bash
uv run torchrun --standalone --nproc_per_node=1 \
  scripts/imitation_learning/train_lerobot.py \
  --config-name gr00t \
  dataset_id=agx/my_dataset \
  +accelerator.mixed_precision=bf16
```

For FSDP2, add `+parallelism.dp_shard=-1` to shard over the available processes.
Optional sections use Hydra's `+` prefix when adding fields absent from a recipe.
For example, `+policy.dtype=bfloat16` selects parameter storage precision,
`+accelerator.gradient_accumulation.steps=2` accumulates two batches, and
`+ema.type=warmup` enables exponential moving averages. Parameter storage
precision (`policy.dtype`) and mixed precision (`accelerator.mixed_precision`)
are separate settings.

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
> **Note**: `resume_from` replaces and combines LeRobot's `--config_path` and `resume=true`. The selected Hydra run determines the destination, including when resuming from a Hub checkpoint. To continue writing into the original run, explicitly set `run_dir=<original-run-dir>`; a timestamp-based recipe otherwise selects a new run. Resume ignores `on_exist` and never deletes the existing training output.
## Inference

The unified play command requires the full path to a LeRobot `pretrained_model`
directory. For a training checkpoint, pass its nested model directory directly:

```text
<run_dir>/train/checkpoints/last/pretrained_model
```

Playback restores the policy configuration and saved pre/post-processors from that directory.

The task environment must expose the same observation and action feature names
and shapes as the checkpoint. Playback validates this before evaluating the
policy.


## Run Synchronous Inference

Synchronous inference runs policy evaluation and simulation in the same process. To run one episode of a trained policy and save it as a video, run:

```bash
uv run agxcave play lerobot agxcave/<task-id> <path>/pretrained_model
```

Additional options are available. See all with 
```bash
uv run agxcave play --help
```

## Run Asynchronous Inference

Run the policy in a server process while an AGXCave client runs the simulation.
The client continues executing predicted actions while the policy
computes the next action chunk, reducing pauses caused by inference.

Exporting the deployment configuration and running the client require a sourced
AGX Dynamics environment. The server requires the LeRobot extra and can run
without AGX.

Both the client and server use a deployment YAML file that describes the task
and policy. First, create `deployment.yaml` from your task and checkpoint:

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
  --contract deployment.yaml \
  --num-episodes 2
```

Use the same task ID and deployment name as in the export command. You can
replace `my-policy` with your own name in both commands; the client must match
the deployment name stored in `deployment.yaml`.

Each command uses `deployment.yaml` in its current directory by default. To use
another location, pass `--output` to the export command, `--config` to the server,
and `--contract` to the client.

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

## Hydra Sweep

Use `--multirun` to launch a Hydra sweep. This is useful for comparing different hyperparameter configurations. Hydra runs one training job for every combination of comma-separated override values and stores each job under:

`<sweep_dir>/<job_number>`,

The wrapper provides the default sweep directory. To choose another folder,
set `sweep_dir` in your recipe or on the command line, for example:
```yaml
sweep_dir: agxcave_outputs/lerobot/my-experiment
```
The following command launches four sequential jobs using each combination of specified overrides:
```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name diffusion \
  --multirun \
  dataset_id=agx/my_dataset \
  steps=10000 \
  policy.clip_sample=false \
  policy.horizon=16,32 \
  policy.n_action_steps=8,16 \
  trackio.enable=true
```
If the hyperparameters do not already exist in the hydra config, use a `+` in front of them:
```bash
uv run scripts/imitation_learning/train_lerobot.py \
  --config-name diffusion \
  --multirun \
  dataset_id=agx/my_dataset \
  steps=30000 \
  +policy.noise_scheduler_type="DDPM" \
  +policy.num_train_timesteps=1000
```
