# Using Lerobot Ecosystemf for Physical AI in AgxCave

### 1. Get access to model on Huggingface
To use Gr00t, you may need to accept the terms and conditions to acces [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B) on Huggingface, and add a user access token corresponding to your user on your machine.

## Prepare Data
### 1. Collect Data
```bash
uv run scripts/imitation_learning/collect_dataset.py \
    --task agxcave/Lift-Cube-GoFa-Position-Vision-v0 \
    --dataset_id agx/teleop_gofa_vision \
    --task_name "lift cube" \
    --teleop_device keyboard \
    --control human \
    --num_episodes 10 \
    --on-exist append \
    --use_videos
```

### 2. Visualize
```bash
uv run lerobot-dataset-viz \
    --mode local \
    --root datasets/agx/teleop_gofa_vision \
    --repo-id agx/teleop_gofa_vision \
    --episode-index 0
```


## Fine-tune GR00T with collected data

```bash
uv run lerobot-train \
  --policy.type=groot \
  --policy.device=cuda \
  --dataset.repo_id=agx/teleop_gofa_vision_v3.0 \
  --dataset.root=datasets/agx/teleop_gofa_vision_v3.0 \
  --batch_size=32 \
  --steps=20000 \
  --output_dir=outputs/train/my_groot \
  --job_name=my_groot_training \
  --wandb.enable=false \
  --policy.push_to_hub=false \
```

```bash
uv run accelerate launch \
    --num_processes=1 \
    --mixed_precision=bf16 \
    $(which lerobot-train) \
    --save_checkpoint=true \
    --batch_size=16 \
    --steps=5000 \
    --save_freq=2500 \
    --log_freq=1 \
    --policy.type=groot \
    --policy.tune_diffusion_model=true \
    --dataset.root datasets/agx/teleop_gofa_vision \
    --dataset.repo_id agx/teleop_gofa_vision \
    --output_dir=outputs/train/my_groot \
    --policy.push_to_hub=false \
    --wandb.enable=false
```

## Run Inference
```bash
uv run scripts/imitation_learning/play_lerobot.py \
--task agxcave/Lift-Cube-GoFa-Position-Vision-v0 \
--policy gr00t --dataset_id agx/teleop_gofa_image \
--dataset_root datasets \
--ckpt_dir outputs/train/my_groot/my_groot/checkpoints/last/pretrained_model \
--num_episodes 1
```

## Async Inference:

### Terminal 1:
```bash
uv run python -m lerobot.async_inference.policy_server \
--host=127.0.0.1 \
--port=8080 \
--fps=60
```

### Terminal 2:
```bash
uv run python -m lerobot.async_inference.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=agxcave_robot \
  --robot.task=agxcave/Lift-Cube-GoFa-Position-Vision-v0 \
  --robot.dataset_id=agx/teleop_gofa_image \
  --robot.dataset_root=datasets \
  --task="lift cube" \
  --policy_type=groot \
  --pretrained_name_or_path=outputs/train/my_groot/my_groot/checkpoints/last/pretrained_model \
  --policy_device=cuda \
  --client_device=cpu \
  --actions_per_chunk=16 \
  --chunk_size_threshold=0.5 \
  --aggregate_fn_name=weighted_average \
  --debug_visualize_queue_size=True
```
#### OR:
```bash
uv run scripts/imitation_learning/play_lerobot_async.py \
  --server_address=127.0.0.1:8080 \
  --task agxcave/Lift-Cube-GoFa-Position-Vision-v0 \
  --policy gr00t \
  --dataset_id agx/teleop_gofa_image \
  --dataset_root datasets \
  --ckpt_dir outputs/train/my_groot/my_groot/checkpoints/last/pretrained_model \
  --task_prompt "lift cube" \
  --policy_device=cuda \
  --actions_per_chunk=16 \
  --chunk_size_threshold=0.5 \
  --aggregate_fn_name=weighted_average \
  --debug_visualize_queue_size \
  --log_level=INFO
```