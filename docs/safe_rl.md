# Safe Reinforcement Learning

AGXCave integrates a Safe RL framework that supports constrained optimization algorithms, including **PPO-Lagrangian** and **SAC-Lagrangian**. These algorithms jointly maximize task reward while satisfying safety cost constraints.

Installation note: the Git package is published with the distribution name `safe-rl-lib`, while the Python import path remains `safe_rl`.

## Training

Train a Safe RL agent using the `scripts/reinforcement_learning/saferl/train.py` script.

### Training with PPO

```bash
python scripts/reinforcement_learning/saferl/train.py \
    --task agxcave/Excavator-Reach-Easy-v0 \
    --algorithm ppo \
    --headless \
    --num_envs 16 \
    --device cuda \
    --max_iterations 5000
```

### Training with SAC

```bash
python scripts/reinforcement_learning/saferl/train.py \
    --task agxcave/Excavator-Reach-Easy-v0 \
    --algorithm sac \
    --headless \
    --num_envs 16 \
    --device cuda \
    --max_iterations 5000
```

### Training Parameters

**Basic Settings**

- `--task`: Environment name (e.g., `agxcave/Excavator-Reach-Easy-v0`)
- `--algorithm`: RL algorithm — `ppo` or `sac` (default: `ppo`)
- `--headless`: Run without graphics for faster training
- `--num_envs`: Number of parallel environments (default from config, **recommended: 16+**)
- `--device`: Compute device (`cpu` or `cuda`)
- `--max_iterations`: Maximum training iterations
- `--seed`: Random seed for reproducibility

**Logging Options**

- `--logger`: Logging backend — `wandb`, `tensorboard`, or `none`
- `--log_project_name`: Project name for wandb/neptune
- `--run_name`: Custom run name
- `--experiment_name`: Experiment name for grouping runs

**Resuming Training**

- `--resume`: Resume from a previous run
- `--load_run`: Run timestamp to resume from
- `--checkpoint`: Checkpoint iteration to resume from

### Log Directory Structure

Training logs and model checkpoints are saved under:

```
logs/saferl/<task>/<algorithm>/<timestamp>/
├── model_1000.pt
├── model_2000.pt
├── ...
```

---

## Evaluation

Evaluate a trained Safe RL policy using `scripts/reinforcement_learning/saferl/play.py`.

### Evaluating a PPO Policy

```bash
python scripts/reinforcement_learning/saferl/play.py \
    --task agxcave/Excavator-Reach-Easy-v0 \
    --algorithm ppo \
    --load_run 2026-03-05_13-34-25 \
    --num_episodes 5 \
    --deterministic
```

### Evaluating a SAC Policy

```bash
python scripts/reinforcement_learning/saferl/play.py \
    --task agxcave/Excavator-Reach-Easy-v0 \
    --algorithm sac \
    --load_run 2026-03-05_13-34-25 \
    --num_episodes 5 \
    --deterministic --video
```

### Evaluation Parameters

**Required**

- `--task`: Environment name (e.g., `agxcave/Excavator-Reach-Easy-v0`)
- `--algorithm`: Algorithm used during training — `ppo` or `sac` (default: `ppo`)
- `--load_run`: Run timestamp directory (e.g., `2026-03-05_13-34-25`)

**Optional**

- `--checkpoint`: Model iteration to load (e.g., `3000`). If omitted, the latest checkpoint is used automatically.
- `--num_episodes`: Number of evaluation episodes (default: 10)
- `--deterministic`: Use deterministic policy without exploration noise
- `--device`: Compute device — `cpu` or `cuda` (default: `cpu`)
- `--video`: Record evaluation video. Videos are saved to `logs/saferl/<task>/<algorithm>/<load_run>/video/`.
- `--headless`: Run without the viewer window

> **Note**: AGX arguments can be forwarded after `--`, e.g. `-- --captureVideo 1`.

---

## Configuration

Each task provides separate Safe RL config entry points for PPO and SAC. These are registered in the task's `__init__.py` under:

- `saferl_cfg_entry_point` — PPO-Lagrangian config
- `saferl_sac_cfg_entry_point` — SAC-Lagrangian config

The configs define network architecture, hyperparameters, cost limits, and environment settings. See `agxcave/agxtasks/excavator/reaching/config/agents/` for examples.
