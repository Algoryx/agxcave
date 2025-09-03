
# AGXCave

A simulation environment for robotic manipulation tasks using the **AGX Dynamics** physics engine.

![AGXCave Overview](docs/figs/agxcave3.svg)

## Prerequisites

- AGX Dynamics >= 2.40.1.1
- Python >= 3.10
- Anaconda/Miniconda or Python venv/virtualenv

## Quick start

#### 1) Source AGX
```bash
# Adjust the peth/version to your local AGX install
source /opt/Algoryx/AGX-2.40.1.1/setup_env.bash
```

#### 2a) Activate and activate (conda)
```bash
# Create an environment (name as you like) using the same python version as AGX (check with agxViewer --version)
conda create -n env_agx python=3.xx
conda activate env_agx
```

#### 2b) Create and activate (Python venv)
```bash
# from the repo root
python3 -m venv venv
source venv/bin/activate
```

#### 3. Install package (editable)
```bash
pip install -U pip
pip install -e .
```

 **Troubleshooting (GLIBCXX\_3.4.30)**

 If you hit a `GLIBCXX_3.4.30` error on Linux with conda, try:
 `conda install -c conda-forge gcc=12.1.0`

---


## Running Environments

AGXCave environments can be launched in two ways:

1. Teleoperation (interactive): control the agent with keyboard/gamepad.
2. Random agent (baseline): run episodes with a random policy. 

#### Special flag
- `--`: Everything after this is forwarded to AGX arguments. See `agxViewer --help` for available options.

### Examples
Run teleoperation while capturing video:

```bash
python scripts/teleoperation_agent.py --task AgxCave-Rock-Capturing-v0 --num_episodes 1 -- --captureVideo 1
```

Run the random agent headless:
```bash
python scripts/random_agent.py --task AgxCave-Rock-Capturing-v0 --num_episodes 5 --headless
```

Train the agent with `saferl` package:
```bash
python scripts/reinforcement_learning/saferl/train.py
```

### Available enviroments

To list all tasks registered under AGXCave run:
```bash
python scripts/list_tasks.py
```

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


### Imitation Learning

We added `LeRobot` support to our package, so you can collect data from the env and the collected data will be saved in `LeRobot` format, so you can train your policy directly with the algorithms available in `LeRobot` like Diffusion Policy and action chunking.

To test the data collection script, you can collect data using a random policy:
```bash
python scripts/imitation_learning/data_collection/collect_random_lerobot_dataset.py \
    --task AgxCave-Rock-Capturing-v0 \
    --dataset_name agx_demo_random_1 \
    --num_episodes 5
```

To collect an expert dataset using the integrated teleoperation manager:
```bash
python scripts/imitation_learning/data_collection/collect_human_lerobot_dataset.py \
    --task Rock-Capturing-Joystick-v0 \
    --dataset_name agx_demo_expert_1 \
    --num_episodes 5
```
For more information about LeRobot, visit: https://github.com/huggingface/lerobot


## Support
- Ensure AGX is properly licensed and sourced before running
- Tested primarily on Ubuntu 22.04 LTS and 24.04 LTS.