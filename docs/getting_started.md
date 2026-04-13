# AGXCave - Getting started


![AGXCave Overview](figs/agxcave3.svg)




## Prerequisites

- AGX Dynamics >= 2.41.1
- Python >= 3.10
- Anaconda/Miniconda or Python venv/virtualenv

## Quick start

#### 1) Source AGX
```bash
# Adjust the path/version to your local AGX install
source /opt/Algoryx/AGX-2.40.1.1/setup_env.bash
```

#### 2a) Create and activatate a Conda environment
```bash
# Use the same python version as AGX (check with agxViewer --version)
conda create -n env_agx python=3.xx
conda activate env_agx
```

#### 2b) Create and activate a Python venv
```bash
# From the repo root
python3 -m venv venv
source venv/bin/activate
```

#### 3. Install AGXCAVE (editable)
#####  Basic installation
```bash
pip install -e .
```

##### With RL/imitation learning extras (`stable-baselines3`, `LeRobot`):
```bash
pip install -e .[learn]
```

##### For developers:
```bash
pip install -e .[dev]
```

##### Using AGXCave from another repository
Add a Git depencency in your `pyproject.toml`:
```toml
[project]
dependencies = [
  "agxcave @ git+ssh://git@git.algoryx.se/algoryx/external/xscave/agxcave.git@main",
]
```

 **Troubleshooting (GLIBCXX\_3.4.30)**

 If you hit a `GLIBCXX_3.4.30` error on Linux with conda, try:
 `conda install -c conda-forge gcc=12.1.0`

---


## Environments and tasks

### Available enviroments

To list all tasks registered under AGXCave run:
```bash
python scripts/list_tasks.py
```

AGXCave tasks can be launched in two ways:

1. Teleoperation (interactive): control the agent with keyboard/gamepad.
2. Random agent (baseline): run episodes with a random policy. 


### Examples
Run teleoperation while capturing video:

```bash
python scripts/teleoperation_agent.py \
    --task AgxCave-Rock-Capturing-v0 \
    --device joystick \
    --num_episodes 3 \
    --video
```

Run the random agent headless:
```bash
python scripts/random_agent.py \
    --task AgxCave-Rock-Capturing-v0 \
    --num_episodes 3 \
    --headless
```

#### Special flag
- `--`: Everything after this is forwarded to AGX arguments. See `agxViewer --help` for available options.

### Reinforcement Learning

We've integrated `stable-baselines3` support into our package, enabling you to train RL agents using popular algorithms like PPO, SAC, and DQN.

#### Training a Model

Train an RL agent on the Rock-Capturing environment:

```bash
python scripts/reinforcement_learning/sb3/train.py \
  --task AgxCave-Rock-Capturing-v0 \
  --headless \
  --logger wandb \
  --num_envs 16 \
  --device cuda \
  --save_freq 1000
```


**Configuration Parameters**

**Basic Settings**

- `--task`: Environment name (e.g., `AgxCave-Rock-Capturing-v0`)
- `--headless`: Run without graphics for faster training
- `--num_envs`: Number of parallel environments (default: 1, **recommended: 16+** for optimal performance)
- `--device`: Compute device (`cpu`, `cuda`, or `auto`)
- `--save_freq`: Save checkpoints every N × num_envs steps

**Logging Options**

- `--logger`: Choose your logging backend:
    - `wandb`: Weights \& Biases (**recommended** for experiment tracking)
    - `tensorboard`: TensorBoard logging
    - `none`: Disable logging

**Advanced Options**

- `--normalize`: Normalize observation space using `VecNormalize`

> **Note**: Video logging during training is not currently supported.

#### Evaluating a Trained Model

Evaluate your trained policy:

```bash
python scripts/reinforcement_learning/sb3/play.py \
  --task AgxCave-Rock-Capturing-Easy-v0 \
  --load_run 2025-09-01_10-31-06 \
  --checkpoint 1120000 \
  --video
```


**Evaluation Parameters**

**Required**

- `--load_run`: Run directory path relative to `logs/sb3/` (e.g., `rock_capturing_sb3/2025-09-01_10-31-06`)
- `--checkpoint`: Checkpoint step number (e.g., `1120000`)
- `--task`: Environment to evaluate (if not specified, uses task from training config)

**Optional**
- `--num_episodes`: Number of episodes to run (default: 10)
- `--deterministic`: Use deterministic policy without exploration (default: False)
- `--device`: Compute device - `cpu` or `cuda` (default: `cpu`)
- `--video`: Record evaluation videos (default: False)

> **Note**: If you used the `--normalize` flag during training, the evaluation script will automatically detect and load the normalization parameters from the corresponding `.pkl` file at your checkpoint.


### Safe Reinforcement Learning

AGXCave supports Safe RL training using constrained optimization algorithms (PPO-Lagrangian and SAC-Lagrangian). See the dedicated [Safe RL guide](safe_rl.md) for full details on training and evaluation.

### Imitation Learning: Diffusion Policy

AGXCave integrates with `LeRobot` to collect demonstration, store them in the `LeRobotDataset` format, and train Diffusion Policies.

A *Diffusion Policy* is a generative model that predicts actions by iteratively denoising action trajectories.

#### Data collection and visualization
To collect a dataset using human demonstrations via gamepad control:
```bash
python scripts/imitation_learning/collect_dataset.py \
    --task AgxCave-Trenching-Vision-Easy-v0 \
    --dataset_id agx/teleop_trenching_vision \
    --teleop_device  joystick \
    --control human \
    --num_episodes 10 \
    --on-exist append
```

You can visualize an episode using the LeRobot dataset viewer:
```bash
lerobot-dataset-viz \
    --mode local \
    --root datasets/agx/teleop_trenching_vision \
    --repo-id agx/teleop_trenching_vision \
    --episode-index 0
```

#### Training
To train a Diffusion policy on the collected dataset:
```bash
python scripts/imitation_learning/train_diffusion.py \
    --dataset_id agx/teleop_trenching_vision \
    --batch_size 64 \
    --epochs 10 \
    --output_dir outputs/lerobot/trenching_diffusion
```
Training requires a GPU for reasonable speed, especially when using visual observations.

#### Inference
To evaluate or "play" a trained policy:
```bash
python scripts/imitation_learning/play_diffusion.py \
    --task AgxCave-Trenching-Vision-Easy-v0 \
    --dataset_id agx/teleop_trenching_vision \
    --ckpt_dir outputs/lerobot/trenching_diffusion \
    -- --captureVideo 1
```

which also records a video `agx_mov.mp4` in the current working directory, since the `--` forwards `--captureVideo 1` directly to the AGX application.

You may notice that the simulation slows down significantly.
This is expected because Diffusion Policies require multiple denoising steps per action, making synchronous inference slower than real time.

To alleviate this, LeRobot supports asynchronous inference, see https://huggingface.co/docs/lerobot/en/async, but AGXCave does not yet implement this mode.

#### How many demonstrations do I need?
There is no single answer because it depends on the quality of the demonstrations, task difficulty, domain randomization, etc.

As a guideline, start with 30-50 good demonstrations without domain randomization and check for "signs of life".
For more complex or long-horizon tasks, aim for at least 100-200 demos.

For further details, see the original paper [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/pdf/2303.04137).


#### Further resources
- LeRobot documentation: https://github.com/huggingface/lerobot


## Terrains
Instructions for [terrain configuration](docs/terrains.md).


## Support
- Ensure AGX is properly licensed and sourced before running
- Tested primarily on Ubuntu 22.04 LTS and 24.04 LTS.
