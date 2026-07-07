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
- NVIDIA GR00T N1.5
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

Use the same `dataset_id` and `dataset_root` when collecting, visualizing,
training, and running inference.
## Collect Demonstrations

Use `scripts/imitation_learning/collect_dataset.py` to record episodes from an
AGXCave task into LeRobot format.

### Collect data by teleoperating:
```bash
uv run scripts/imitation_learning/collect_dataset.py \
  --task agxcave/Lift-Cube-GoFa-Vision-v0 \
  --dataset_id agx/teleop_gofa_vision \
  --task_name "lift cube" \
  --teleop_device keyboard \
  --control human \
  --num_episodes 10 \
  --on-exist append
```

### Collect data with pretrained policy:
```bash
uv run scripts/imitation_learning/collect_dataset.py \
  --task agxcave/Lift-Cube-Franka-Vision-v0 \
  --dataset_id agx/franka_lift_cube \
  --task_name "lift cube" \
  --control policy \
  --policy_task agxcave/Lift-Cube-Franka-v0 \
  --load_run 0000-00-00_00-00-00 \
  --headless \
  --num_episodes 30 \
  --num_envs 4 \
  --on-exist overwrite
```

Options:

- `--task`: AGXCave task to instantiate.
- `--dataset_id`: LeRobot dataset id. Locally this becomes a path below
  `datasets/`.
- `--task_name`: language instruction stored with each episode. Relevant for language-conditioned policies.
- `--teleop_device`: `keyboard` or `joystick`.
- `--control`: who supplies actions during collection. Use `human` for manual
  teleoperation.
- `--on-exist`: choose `append` to add more episodes to an existing dataset,
  `overwrite` to replace it, or `error` to stop if it already exists.
- `--use_videos`: stores image observations as videos instead of individual
  image files.


## Inspect the Dataset

Before training, open the dataset viewer and check that the collected data looks correct.

```bash
uv run lerobot-dataset-viz \
  --mode local \
  --root datasets/agx/teleop_gofa_vision \
  --repo-id agx/teleop_gofa_vision \
  --episode-index 0
```
> Note: Currently, metrics logged under `environment_state` is not being displayed by the viz. (Hardcoded in `.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_dataset_viz.py`)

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

### Trained model

The trained model is usually written below the output directory in a checkpoint
path similar to:

```text
<output_dir>/checkpoints/last/pretrained_model
```

Use that `pretrained_model` directory as `--ckpt_dir` or `--policy.path` during
inference.

## Run Synchronous Inference

Synchronous inference runs policy evaluation in one process. To run one episode of a trained GR00T policy and save it as a video, run:

```bash
uv run scripts/imitation_learning/play_lerobot.py \
  --task agxcave/Lift-Cube-GoFa-Vision-v0 \
  --policy gr00t \
  --dataset_id agx/teleop_gofa_vision \
  --dataset_root datasets \
  --ckpt_dir outputs/gr00t_lerobot/checkpoints/last/pretrained_model \
  --task_prompt "lift cube" \
  --num_episodes 1 \
  --video
```
The video will be saved in the parent directory of `--ckpt_dir`.

## Run Asynchronous Inference

Asynchronous inference separates the policy server from the AGXCave robot
client. This is useful for heavier policies because action chunks can be
computed on the GPU while the client continues stepping the environment.

Start the policy server in one terminal:

```bash
uv run python -m lerobot.async_inference.policy_server \
  --host=127.0.0.1 \
  --port=8080 \
  --fps=60
```

Then start an AGXCave robot client in another terminal:

```bash
uv run scripts/imitation_learning/play_lerobot_async.py \
  --server_address=127.0.0.1:8080 \
  --task agxcave/Lift-Cube-GoFa-Vision-v0 \
  --policy groot \
  --dataset_id agx/teleop_gofa_vision \
  --dataset_root datasets \
  --ckpt_dir outputs/gr00t_lerobot/checkpoints/last/pretrained_model \
  --task_prompt "lift cube" \
  --policy_device cuda \
  --client_device cpu \
  --actions_per_chunk 16 \
  --aggregate_fn_name=weighted_average \
  --chunk_size_threshold 0.5
```

Key async settings:

- `--actions_per_chunk`: number of future actions requested from the policy at
  once.
- `--chunk_size_threshold`: when the queued action count falls below this
  fraction of the chunk size, the client sends a new observation to the server.
- `--aggregate_fn_name`: how overlapping action chunks are combined.
- `--policy_device`: device used by the policy server, normally `cuda`.
- `--client_device`: device used by the robot client, normally `cpu`.

> **Note:** Currently, diffusion policy does not work with async inference. This is because of how diffusion policy predicts action chunks and might be fixed in future LeRobot releases ([issue](https://github.com/huggingface/lerobot/issues/3445)).
