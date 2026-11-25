# Safe Reinforcement Learning

AGXCave integrates a Safe RL framework that supports constrained optimization algorithms, including **PPO-Lagrangian** and **SAC-Lagrangian**. These algorithms jointly maximize task reward while satisfying safety cost constraints.

Installation note: install the `saferl` extra (`uv sync --extra saferl`, also included in `learn`). The Git package is published with the distribution name `safe-rl-lib`, while the Python import path remains `safe_rl`.

## Training

Train a Safe RL agent using the `scripts/reinforcement_learning/saferl/train.py` script.

### Training with PPO

```bash
uv run python scripts/reinforcement_learning/saferl/train.py \
    --task agxcave/Excavator-Reach-Easy-v0 \
    --algorithm ppo \
    --headless \
    --num-envs 16 \
    --device cuda \
    --max-iterations 5000
```

### Training with SAC

```bash
uv run python scripts/reinforcement_learning/saferl/train.py \
    --task agxcave/Excavator-Reach-Easy-v0 \
    --algorithm sac \
    --headless \
    --num-envs 16 \
    --device cuda \
    --max-iterations 5000
```

### Training Parameters

**Basic Settings**

- `--task`: Task name (e.g., `agxcave/Excavator-Reach-Easy-v0`)
- `--algorithm`: RL algorithm — `ppo` or `sac` (default: `ppo`)
- `--headless`: Run without graphics for faster training
- `--num-envs`: Number of parallel environments (default from config, **recommended: 16+**)
- `--device`: Compute device (`cpu` or `cuda`)
- `--max-iterations`: Maximum training iterations
- `--seed`: Random seed for reproducibility

**Logging Options**

- `--logger`: Logging backend — `wandb`, `tensorboard`, or `none`
- `--log-project-name`: Project name for wandb/neptune
- `--run-name`: Custom run name
- `--experiment-name`: Experiment name for grouping runs

**Resuming Training**

- `--resume`: Resume from a previous run
- `--load-run`: Run timestamp to resume from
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
uv run python scripts/reinforcement_learning/saferl/play.py \
    --task agxcave/Excavator-Reach-Easy-v0 \
    --algorithm ppo \
    --load-run 2026-03-05_13-34-25 \
    --num-episodes 5 \
    --deterministic
```

### Evaluating a SAC Policy

```bash
uv run python scripts/reinforcement_learning/saferl/play.py \
    --task agxcave/Excavator-Reach-Easy-v0 \
    --algorithm sac \
    --load-run 2026-03-05_13-34-25 \
    --num-episodes 5 \
    --deterministic --video
```

### Evaluation Parameters

**Required**

- `--task`: Task name (e.g., `agxcave/Excavator-Reach-Easy-v0`)
- `--algorithm`: Algorithm used during training — `ppo` or `sac` (default: `ppo`)
- `--load-run`: Run timestamp directory (e.g., `2026-03-05_13-34-25`)

**Optional**

- `--checkpoint`: Model iteration to load (e.g., `3000`). If omitted, the latest checkpoint is used automatically.
- `--num-episodes`: Number of evaluation episodes (default: 10)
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

[All guides](../README.md#guides)
