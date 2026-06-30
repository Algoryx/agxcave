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

## Train Models
Detailed documentation for all available policies can be found in the LeRobot [Documentation](https://huggingface.co/docs/lerobot/main/en/index).


Select the policy to train using the `--policy.type argument`.

> **Note:** At the time of writing, the training and inference workflows have been tested
primarily with NVIDIA GR00T and Diffusion Policy.

> **Note:** If you encounter a `torch.OutOfMemoryError: CUDA out of memory error`,
  reducing the batch size may help.

### Example: Fine-Tune GR00T
Use `lerobot-train` for policy fine-tuning. The following example runs training
locally in a single process:

```bash
uv run lerobot-train \
  --policy.type=groot \
  --policy.device=cuda \
  --dataset.repo_id=agx/teleop_gofa_vision \
  --dataset.root=datasets/agx/teleop_gofa_vision \
  --batch_size=32 \
  --steps=5000 \
  --output_dir=outputs/gr00t_lerobot \
  --wandb.enable=false \
  --policy.push_to_hub=false
```

For mixed precision or distributed-launch settings, run through
`accelerate launch`:

```bash
uv run accelerate launch \
  --num_processes=1 \
  --mixed_precision=bf16 \
  $(which lerobot-train) \
  --save_checkpoint=true \
  --batch_size=32 \
  --steps=5000 \
  --save_freq=2500 \
  --log_freq=1 \
  --policy.type=groot \
  --policy.tune_diffusion_model=true \
  --dataset.root=datasets/agx/teleop_gofa_vision \
  --dataset.repo_id=agx/teleop_gofa_vision \
  --output_dir=outputs/gr00t_lerobot \
  --policy.push_to_hub=false \
  --wandb.enable=false
```

### Example: Train a Diffusion Policy
```bash
uv run lerobot-train \
  --policy.type=diffusion \
  --policy.device=cuda \
  --dataset.repo_id=agx/teleop_gofa_vision \
  --dataset.root=datasets/agx/teleop_gofa_vision \
  --batch_size=32 \
  --steps=1000 \
  --output_dir=outputs/diffusion_lerobot \
  --job_name=my_diffusion_training \
  --wandb.enable=false \
  --policy.push_to_hub=false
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
  --task agxcave/Lift-Cube-GoFa-Position-Vision-v0 \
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
uv run python -m lerobot.async_inference.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=agxcave_robot \
  --robot.task=agxcave/Lift-Cube-GoFa-Position-Vision-v0 \
  --robot.dataset_id=agx/teleop_gofa_vision \
  --robot.dataset_root=datasets \
  --task="lift cube" \
  --policy_type=groot \
  --pretrained_name_or_path=outputs/gr00t_lerobot/checkpoints/last/pretrained_model \
  --policy_device=cuda \
  --client_device=cpu \
  --actions_per_chunk=16 \
  --chunk_size_threshold=0.5 \
  --aggregate_fn_name=weighted_average \
  --debug_visualize_queue_size=True
```

The AGXCave helper wraps the same setup:
```bash
uv run scripts/imitation_learning/play_lerobot_async.py \
  --server_address=127.0.0.1:8080 \
  --task agxcave/Lift-Cube-GoFa-Position-Vision-v0 \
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
