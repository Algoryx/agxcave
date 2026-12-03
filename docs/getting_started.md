# AGXCave - Getting started


## Prerequisites

- AGX Dynamics == 2.42.3
- Python >= 3.12
- [uv](https://github.com/astral-sh/uv), Anaconda/Miniconda, or Python venv/virtualenv
- Git LFS (required for LFS-backed assets, such as WARA assets)

## Git LFS assets

Some assets are tracked with [Git LFS](https://git-lfs.com/) rather than regular Git. With Git LFS installed, Git stores lightweight pointer files instead of the full assets, while Git LFS fetches the large files from separate storage. Without Git LFS, AGXCave's other code, tasks, and assets continue to work; only features that use LFS-tracked assets are unavailable.

First, install Git LFS using your operating system's package manager or the instructions at [git-lfs.com](https://git-lfs.com/).
Then configure Git LFS for your user account (normally required only once per user account):
```bash
git lfs install
```

For a new clone, the LFS files are normally fetched automatically.
If not, or to fetch the assets for an existing checkout, run:
```bash
git lfs pull
```


## Installation

### 1) Source AGX
```bash
# Adjust the path/version to your local AGX install
source /opt/Algoryx/AGX-2.42.3.0/setup_env.bash
```

### 2a) Create and activate a Python venv using uv (recommended - very fast!)
```bash
# Use the same python version as AGX (check with agxViewer --version)
uv python pin 3.xx
# Create venv and install learning extras and dev dependencies
uv sync --extra learn
```

The pip-based options below require [pip 25.1 or newer](https://pip.pypa.io/en/stable/user_guide/#dependency-groups) for `--group dev`.

### 2b) Create and activate a Conda environment
```bash
# Use the same python version as AGX (check with agxViewer --version)
conda create -n env_agx python=3.xx
conda activate env_agx
# Install learning extras and dev dependencies
python -m pip install -e ".[learn]" --group dev
```

### 2c) Create and activate a Python venv
```bash
# Use the same python version as AGX (check with agxViewer --version)
python3.xx -m venv .venv
source .venv/bin/activate
# Install learning extras and dev dependencies
python -m pip install -e ".[learn]" --group dev
```

### Optional extras

Running tasks, `random-agent`, `zero-agent` and `agxcave play sb3` (including the pretrained policies) work with a plain install (`uv sync` or `pip install -e .`). Training and LeRobot need extras:

Extra     | Needed for
----------|-----------------------------------------------------------------------
`sb3`     | `agxcave train` (TensorBoard/W&B logging, progress bar)
`lerobot` | LeRobot datasets, training (optional W&B logging), `agxcave play lerobot` and `play-async`
`saferl`  | Safe RL scripts (TensorBoard/W&B logging)
`learn`   | All of the above; use this for development and running the tests

Combine extras with `uv sync --extra sb3 --extra lerobot` or `pip install -e ".[sb3,lerobot]"`.

 ### Troubleshooting conda (GLIBCXX\_3.4.30)

 If you hit a `GLIBCXX_3.4.30` error on Linux with conda, try:
 `conda install -c conda-forge gcc=12.1.0`

---


## Using AGXCave from another repository
Add a Git depencency in your `pyproject.toml` (change 0.1.7 to your preferred version or main):
```toml
[project]
dependencies = [
  "agxcave @ git+ssh://git@git.algoryx.se/algoryx/external/xscave/agxcave.git@0.1.7",
]
```
or including learning extras
```toml
[project]
dependencies = [
  "agxcave[learn] @ git+ssh://git@git.algoryx.se/algoryx/external/xscave/agxcave.git@0.1.7",
]
```
If Git LFS assets are to be included, a `lfs = true` flag must be included.
This can be either enabled globally as
```bash
UV_GIT_LFS=true uv sync
```
or specified in the `pyproject.toml`
```toml
[project]
dependencies = [
  "agxcave[learn]",
]

[tool.uv.sources]
agxcave = {
  git = "ssh://git@git.algoryx.se/algoryx/external/xscave/agxcave.git",
  tag = "0.1.7",
  lfs = true,
}
```

---

## Using agxcave CLI

AGXCave also installs an `agxcave` command line tool:

**NOTE**: With uv, use `uv run agxcave` instead of `agxcave` in the commands below.

```bash
agxcave --help
```

This CLI is installed with the package and provides a single entry point for listing tasks, running a random agent, training SB3 agents, and playing back trained policies.

### Available commands

```bash
agxcave list-tasks
agxcave random-agent <task>
agxcave zero-agent <task>
agxcave train <task> ...
agxcave play {sb3|lerobot} <task> <model-path> ...
```

### List registered tasks

To print all AGXCave tasks registered with Gymnasium:

```bash
agxcave list-tasks
```

### Run a simple agent

Use the `random-agent` subcommand to sample random actions in an environment:

```bash
agxcave random-agent agxcave/Rock-Capturing-v0 --num-episodes 3
```

Run headless:

```bash
agxcave random-agent agxcave/Rock-Capturing-v0 --num-episodes 3 --headless
```

To run an agent that sends an all-zero action:
```bash
agxcave zero-agent agxcave/Rock-Capturing-v0
```


### Play pretrained policies

Pretrained policies are put in the `pretrained` directory and the path reflects which task, e.g. `pretrained/agxcave/Lift-Cube-Franka-v0/sb3/final_model.zip` is pretrained policy for the Lift-Cube-Franka-v0 task.

To run it use `agxcave play`, i.e.
```bash
uv run agxcave play sb3 \
  agxcave/Lift-Cube-Franka-v0 \
  pretrained/agxcave/Lift-Cube-Franka-v0/sb3/final_model.zip
```

### Train an SB3 agent

The `train` subcommand currently trains a Stable-Baselines3 PPO agent:

```bash
agxcave train \
  agxcave/Rock-Capturing-v0 \
  --headless \
  --logger tensorboard \
  --num-envs 8 \
  --device cpu \
  --save-freq 1000
```

Common options:

- `<task>`: Task to train on.
- `--num-envs`: Number of parallel environments.
- `--device`: Training device, either `cpu` or `cuda`.
- `--headless`: Disable the viewer during training.
- `--render-interval`: Simulation steps between rendered frames (default `1`); use
  `--headless --render-interval 0` to train without a window or graphics rendering.
- `--logger`: Logging backend, either `tensorboard` or `wandb`.
- `--checkpoint`: Resume from a saved checkpoint `.zip`.
- `--total-timesteps`: Override the total number of training timesteps.
- `--save-freq`: Save checkpoints every `N * num_envs` steps.
- `--video-freq`: Record evaluation videos every `N * num_envs` steps.
- `--video-episodes`: Number of episodes to record for each video evaluation.
- `--wandb-project-name`: Override the default W&B project name `AGXCave`.

The SB3 reward/curriculum callback preserves full metric names in saved logs.
Human-readable output widens when needed so distinct long names do not truncate
to the same label and interrupt training. Short labels retain the normal layout;
TensorBoard, CSV and JSON use the original metric names and episode averages.
Console tables with long names can therefore be wider than a terminal window.

### SB3 random seeds

`env.seed`, when set, seeds Python, NumPy and Torch before scene construction
and initial command sampling. Each worker gets an isolated copy of the
resolved environment configuration, including its construction seed.
Programmatic `create_sb3_env(..., seed=None)` also uses that seed for action-space
sampling when it is set.

`agent.seed` controls the training process. The SB3 CLI gives worker `k` the
seed `agent.seed + k` at its first reset, including when resuming from a
checkpoint. That worker seed also seeds the action space at startup. Later
episode resets continue the existing random streams.

An explicit terrain `seed` selects its own repeatable stream. When unset, the
terrain derives a private seed from the NumPy stream during scene construction.
Set `env.seed` or the terrain seed to reproduce terrain generation. Workers with
the same terrain seed can produce matching terrain sequences and different
commands on reset. Components such as log piles may need their own seed as well.
Record the code revision, dependency versions and initial state for comparisons.

### Training artifacts

New SB3 runs are stored in
`agxcave_outputs/sb3/<task>/<agent.experiment_name>/<timestamp>/`, relative to the
directory where training was launched. Each run contains its checkpoints,
matching normalization files, effective `env.yaml` and `agent.yaml`, Hydra's
`.hydra/` metadata, and `tensorboard/` events. Local W&B files and evaluation
videos also stay inside the run. General application logs remain in `logs/`.

`<task>` includes the task name and version, such as `UnitreeH1-Locomotion-v0`.
Task variants are stored in separate folders even when they share the same
experiment name. Within each task folder, `agent.experiment_name` groups runs
with different training settings.

To save a training run in a different folder:

```bash
agxcave train agxcave/UnitreeH1-Locomotion-v0 --headless \
  --hydra-override hydra.run.dir=agxcave_outputs/sb3/h1-pilot
```

Relative paths start from the folder where you run the command. You can also
use an absolute path. Choose a new output folder for each run; training stops
if the folder already contains training results. Rejected runs leave existing
files unchanged.

Multiruns default to
`agxcave_outputs/sb3/<task>/<agent.experiment_name>/sweeps/<timestamp>/<job-number>/`.
Override `hydra.sweep.dir` and `hydra.sweep.subdir` to customize that layout.
Each job keeps its own metadata and training files together.

`--checkpoint` reads an existing model and its matching normalization state;
the resumed run writes models and TensorBoard events into its newly selected
directory. Existing explicit model paths, including paths under `logs/sb3/`
and bundled `pretrained/` policies, still work. Existing artifacts are not moved.

For LeRobot's corresponding `agxcave_outputs/lerobot/` layout and overrides,
see [the LeRobot guide](lerobot_ecosystem.md#output-paths).

### Play a trained policy

Use the `play` subcommand to evaluate or visualize a trained PPO policy:

```bash
agxcave play sb3 \
  agxcave/Rock-Capturing-v0 \
  agxcave_outputs/sb3/Rock-Capturing-v0/rock_capturing_easy_sb3/2025-09-01_10-31-06/final_model.zip
```

To load an intermediate checkpoint instead of the final model:

```bash
agxcave play sb3 \
  agxcave/Rock-Capturing-v0 \
  agxcave_outputs/sb3/Rock-Capturing-v0/rock_capturing_easy_sb3/2025-09-01_10-31-06/model_checkpoint_1120000_steps.zip
```

Useful options:

- `<task>`: Task to evaluate.
- `<model-path>`: Full path to the SB3 `.zip` model file.
- `--num-episodes`: Number of evaluation episodes.
- `--deterministic`: Use deterministic actions during evaluation.
- `--device`: Inference device, either `cpu` or `cuda`.
- `--video`: Record a video into the model directory.
- `--headless`: Play without a visible window.
- `--realtime`: Target simulation speed relative to wall-clock time, such as `0.5`
  for half speed. Set `0` to run as fast as possible.
- `--render-interval`: Simulation steps between rendered frames. Overrides the saved
  configuration and Hydra settings. Use `0` with `--headless` to disable graphics;
  video recording requires a positive interval.

To evaluate without graphics:

```bash
agxcave play sb3 <task> <model-path> --headless --render-interval 0
```

`--headless` alone preserves the configured render interval, which allows cameras
to render offscreen. `--headless --video` enables rendering if the saved interval
was zero. Explicitly combining `--video` with `--render-interval 0` is rejected.

Training saves the resolved `agent.yaml` and `env.yaml` into the SB3 run directory so play can reproduce the trained
policy's configuration. During play, the CLI restores both model-directory files when present, then applies
playback-only settings such as opening a viewer unless `--headless` is supplied. Visible playback and video enable
frame rendering when the saved render interval is zero. Positive configured intervals are preserved unless
`--render-interval` overrides them. Command-device control preserves the resolved task configuration.
Saved observation, action, scene, and physics settings remain the baseline even
if task defaults later change; a task's playback profile and explicit overrides
can adjust selected fields. For legacy runs without either file, play reports the
fallback and uses the registered task configuration instead.

Task configurations can define playback-specific settings through `play_mode()`.
Playback applies this profile after restoring `env.yaml` and before explicit Hydra
overrides. The base profile is a no-op; task owners can adjust any environment
configuration fields, including terrain, observations, curricula and randomization.
See [Task-owned playback settings](playback_settings.md)
for the contract, caller scope, and checkpoint-state limitations.

Asset paths bundled with AGXCave are stored in `env.yaml` as portable `agxcave://` paths and resolve against the
installed package when playing. Paths to external user assets remain absolute.

### Hydra configuration overrides

The `train` and `play` commands also support Hydra config selection:

```bash
agxcave train \
  agxcave/Rock-Capturing-v0 \
  --hydra-config conf/sweeps/rock_capture
```

or equivalently:

```bash
agxcave train \
  agxcave/Rock-Capturing-v0 \
  --hydra-config-path conf/sweeps \
  --hydra-config-name rock_capture
```

For a model directory containing `env.yaml`, that saved environment configuration takes precedence over selected Hydra
configuration values. Explicit `--hydra-override` values are applied afterwards, so they can safely modify a saved
run for playback:

```bash
agxcave play sb3 \
  agxcave/Rock-Capturing-v0 \
  agxcave_outputs/sb3/Rock-Capturing-v0/rock_capturing_easy_sb3/<run>/final_model.zip \
  --hydra-override env.sim.render_interval=4
```

Repeat `--hydra-override` for multiple values. Playback overrides must use the `env.` or `agent.` namespace; for
example, `--hydra-override agent.normalize_obs=false`. Hydra's own `hydra.*` overrides are also forwarded normally.

Available Hydra-related options:

- `--hydra-config`: Config path or name.
- `--hydra-config-path`: Config directory.
- `--hydra-config-name`: Config file name.
- `--hydra-multirun`: Enable Hydra multirun mode.
- `--hydra-override KEY=VALUE`: Apply a Hydra override; repeat for multiple values.

### Forwarding AGX arguments

The CLI forwards extra agxViewer or simulator arguments after `--`.

Example:

```bash
agxcave play sb3 \
  agxcave/Rock-Capturing-v0 \
  agxcave_outputs/sb3/Rock-Capturing-v0/rock_capturing_easy_sb3/2025-09-01_10-31-06/final_model.zip \
  -- --captureVideo 1
```

---

## Example scripts for developers
As an alternative to `agxcave` you can invoke scripts directly.
There is some overlap with the `agxcave` cli documented above, but these scripts include other functionality as well.

**NOTE**: With uv use `uv run python` instead of `python`

### Available enviroments

To list all tasks registered under AGXCave run:
```bash
python scripts/list_tasks.py
```

### Examples
Run teleoperation while capturing video:

```bash
python scripts/teleoperation_agent.py \
    --task agxcave/Rock-Capturing-v0 \
    --device joystick \
    --num-episodes 3 \
    --video
```

#### Special flag
- `--`: Everything after this is forwarded to AGX arguments. See `agxViewer --help` for available options.

## Reinforcement Learning

We've integrated `stable-baselines3` support into our package, enabling you to train RL agents using popular algorithms like PPO, SAC, and DQN.

### Training a Model

Train an RL agent on the Rock-Capturing environment:

```bash
python scripts/reinforcement_learning/sb3/train.py \
  --task agxcave/Rock-Capturing-v0 \
  --headless \
  --logger tensorboard \
  --num-envs 16 \
  --device cuda \
  --save-freq 1000
```

#### Basic Settings

- `--task`: Task name (e.g., `agxcave/Rock-Capturing-v0`)
- `--headless`: Run without graphics for faster training
- `--num-envs`: Number of parallel environments (default: 1, **recommended: 16+** for optimal performance)
- `--device`: Compute device (`cpu`, `cuda`, or `auto`)
- `--save-freq`: Save checkpoints every N × num_envs steps

#### Logging Options

- `--logger`: Choose your logging backend:
    - `wandb`: Weights \& Biases (**recommended** for experiment tracking)
    - `tensorboard`: TensorBoard logging
    - `none`: Disable logging

### Advanced options

#### Choose observations and a policy

In the task’s SB3 agent YAML, set `policy` to the desired policy and `obs_groups.policy` to the observation groups it should use. If `obs_groups` is omitted, the policy uses the `policy` observation group.

Choose a policy that matches the selected observations:

| Policy | Required observations |
|---|---|
| `MlpPolicy` | A single vector `Box` observation, from either a concatenated group or a non-concatenated group containing one vector term. |
| `CnnPolicy` | A single image `Box` observation from a non-concatenated group containing one image term. |
| `MultiInputPolicy` | A dictionary of observations assembled from one or more groups. |

For dictionary observations, terms in non-concatenated groups become keys such as `images__rgb`, even when the group contains only one term.

For example, to use `CnnPolicy`, configure a dedicated `images` group with `concatenate_terms=False` and a single camera term, then select it in the agent config:

```yaml
policy: CnnPolicy
obs_groups:
  policy: [images]
```

If the desired term shares a non-concatenated group with other terms, place it in a dedicated group before using it with `MlpPolicy` or `CnnPolicy`.

#### Configure the policy network

Use the optional `policy_kwargs` mapping to pass additional settings to SB3. For example, to configure an MLP with two hidden layers of 256 units and Tanh activation:

```yaml
policy_kwargs:
  net_arch: [256, 256]
  activation_fn: nn.Tanh
```

#### Configure image observations

Images must be at least **36 × 36 pixels**. Supported formats are:

| Format | Bounds | Scaling |
|---|---|---|
| Channel-first float images | `[0, 1]` or `[-1, 1]` | The adapter disables SB3 image scaling. |
| Raw `uint8` images | `[0, 255]` | SB3 scales the images. |

Mixing float and `uint8` images in the same dictionary policy is not currently supported.

With SB3's default feature extractor, float images cannot be combined with non-image 3D observation tensors: SB3 treats every 3D tensor as an image. Vector observations can be combined with float images.

**RGB images**

Float camera terms must declare their bounds using `clip`. For example, `camera_rgb` returns values in `[0, 1]`, but its observation space remains unbounded unless you set `clip=(0.0, 1.0)`:

```python
rgb = ObservationTermCfg(
    func=mdp.camera_rgb,
    params={"camera_cfg": SceneEntityCfg(name="camera")},
    clip=(0.0, 1.0),
)
```

Raw `camera_rgb_raw` terms do not need `clip`: their bounds are inferred from the `uint8` dtype.

**Depth images**

For depth observations, configure `max_depth` and an appropriate `invalid_value` before clipping. These settings normalize metric depths and handle non-finite values.

**Observation and reward normalization**

Set `normalize_obs` in the SB3 agent config to enable `VecNormalize`. For a single image observation, it leaves the image unchanged but can still normalize rewards.
For dictionary observations, image and boolean keys are excluded from observation normalization by default. Set `norm_obs_keys` to explicitly choose which keys to normalize.

> **Note**: Boolean values concatenated into another observation are normalized with that observation.

Training and playback with camera observations require a working rendering environment.

Training-video evaluation uses the task's playback profile on an independent copy
of the run configuration. See [task-owned playback settings](playback_settings.md)
for the evaluation behavior and workflow boundaries.

### Evaluating a Trained Model

Evaluate your trained policy:

```bash
python scripts/reinforcement_learning/sb3/play.py \
  --task agxcave/Rock-Capturing-Easy-v0 \
  --load-run 2025-09-01_10-31-06 \
  --checkpoint 1120000 \
  --video
```

This script restores `env.yaml` when available, applies the task's `play_mode()`
settings, then reapplies explicit Hydra overrides before constructing the
environment. Append overrides as positional arguments, such as
`env.scene.terrain.num_elements_x=101`; Hydra's `+env...` and `++env...` forms
retain their precedence too. See [task-owned playback settings](playback_settings.md).


**Evaluation Parameters**

**Required**

- `--load-run`: Run timestamp under `agxcave_outputs/sb3/<task>/<agent.experiment_name>/`, or an explicit run directory (including an existing legacy run).
- `--checkpoint`: Checkpoint step number (e.g., `1120000`)
- `--task`: Environment to evaluate (if not specified, uses task from training config)

**Optional**
- `--num-episodes`: Number of episodes to run (default: 10)
- `--deterministic`: Use deterministic policy without exploration (default: False)
- `--device`: Compute device - `cpu` or `cuda` (default: `cpu`)
- `--video`: Record evaluation videos (default: False)

> **Note**: For the `agxcave` CLI, normalization is controlled by `agent.normalize_obs` in the SB3 agent config, and training saves the resolved config in the run directory.


## Safe Reinforcement Learning

AGXCave supports Safe RL training using constrained optimization algorithms (PPO-Lagrangian and SAC-Lagrangian). See the dedicated [Safe RL guide](safe_rl.md) for full details on training and evaluation.

### Imitation Learning: Diffusion Policy

AGXCave integrates with `LeRobot` to collect demonstration, store them in the `LeRobotDataset` format, and train Diffusion Policies.

A *Diffusion Policy* is a generative model that predicts actions by iteratively denoising action trajectories.

#### Data collection and visualization
To collect a dataset using human demonstrations via gamepad control:
```bash
python scripts/imitation_learning/collect_dataset.py \
    --task agxcave/Trenching-Vision-Easy-v0 \
    --dataset-id agx/teleop_trenching_vision \
    --teleop-device  joystick \
    --control human \
    --num-episodes 10 \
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
    --dataset-id agx/teleop_trenching_vision \
    --batch-size 64 \
    --epochs 10 \
    --output-dir outputs/lerobot/trenching_diffusion
```
Training requires a GPU for reasonable speed, especially when using visual observations.

#### Inference
To evaluate or "play" a trained policy:
```bash
python scripts/imitation_learning/play_diffusion.py \
    --task agxcave/Trenching-Vision-Easy-v0 \
    --dataset-id agx/teleop_trenching_vision \
    --ckpt-dir outputs/lerobot/trenching_diffusion \
    -- --captureVideo 1
```

which also records a video `agx_mov.mp4` in the current working directory, since the `--` forwards `--captureVideo 1` directly to the AGX application.

You may notice that the simulation slows down significantly.
This is expected because Diffusion Policies require multiple denoising steps per action, making synchronous inference slower than real time.

To alleviate this, AGXCave supports LeRobot asynchronous inference with a separate policy server and simulation client. See [Run Asynchronous Inference](lerobot_ecosystem.md#run-asynchronous-inference) for setup and checkpoint playback options.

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
