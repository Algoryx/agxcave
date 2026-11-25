# Command-line interface

Run `uv run agxcave` from a project environment, or `agxcave` from an activated
installation. [Getting started](../guides/getting_started.md) covers setup.
The help from your installed version is the complete option listing:

```bash
uv run agxcave --help
uv run agxcave train --help
uv run agxcave play sb3 --help
uv run agxcave play lerobot --help
uv run agxcave play-async lerobot --help
```

## Command map

| Command | Purpose | Workflow guide |
| --- | --- | --- |
| `agxcave list-tasks` | Print registered Gymnasium task IDs | [Task catalogue](../tasks/catalogue.md) |
| `agxcave random-agent TASK` | Run sampled actions | [Getting started](../guides/getting_started.md#run-the-first-example) |
| `agxcave zero-agent TASK` | Run all-zero actions | [Task catalogue](../tasks/catalogue.md) |
| `agxcave train TASK` | Train an SB3 PPO or SAC agent | [SB3 training](../guides/stable_baselines3.md) |
| `agxcave play sb3 TASK MODEL` | Run an SB3 policy | [Playback](../guides/playback.md) |
| `agxcave play lerobot TASK MODEL_DIR` | Run a LeRobot policy | [LeRobot inference](../guides/lerobot_ecosystem.md#inference) |
| `agxcave play-async lerobot server` | Serve a LeRobot policy | [Async inference](../guides/lerobot_ecosystem.md#run-asynchronous-inference) |
| `agxcave play-async lerobot client ...` | Run the simulation client | [Async inference](../guides/lerobot_ecosystem.md#run-asynchronous-inference) |

LeRobot training uses `scripts/imitation_learning/train_lerobot.py` or
`lerobot-train`, rather than `agxcave train`. Safe RL uses its own repository
scripts. See the [LeRobot](../guides/lerobot_ecosystem.md#train-models) and
[Safe RL](../guides/safe_rl.md) guides for those entry points.
The separate `create-agxcave-project` command creates task projects; see the
[project setup tutorial](../tutorials/robotic_arm/01_project_setup.md).

## Task discovery and simple agents

`list-tasks` prints the IDs available from installed task packages. Pass one of
those IDs as `TASK`; importing a project package registers its additional tasks.

`random-agent` and `zero-agent` accept `--num-episodes` (default 10),
`--headless`, and `--render-interval` (default 1). Use interval 0 with headless
execution to disable graphics. Inspect each command's help for pacing and RCS options.

## SB3 training

| Option | Meaning / default |
| --- | --- |
| `--algorithm {PPO,SAC}` | PPO by default; task must register the selected configuration |
| `--num-envs N` | Override environment count from task configuration |
| `--device {cpu,cuda}` | Override learning device from task configuration |
| `--headless` | Disable the visible viewer |
| `--render-interval N` | Render every N physics steps; default 1, 0 disables graphics |
| `--logger {tensorboard,wandb}` | TensorBoard by default |
| `--checkpoint PATH` | Resume a saved model with matching normalization state |
| `--total-timesteps N` | Override training budget |
| `--save-freq N` | Save every N vector steps (N × environment count transitions) |
| `--video-freq N` | Record evaluation every N vector steps |
| `--video-episodes N` | Episodes per video evaluation; default 1 |
| `--wandb-project-name NAME` | W&B project; default `AGXCave` |
| `--profile-envs` | Profile environment processes |

Output layout, resume semantics and policy input requirements are documented in
[the SB3 guide](../guides/stable_baselines3.md).

## Policy playback

SB3 playback accepts a task and optional model path. Supply an explicit `.zip`
path for reproducible selection. Its `--algorithm` choices are PPO (default)
and SAC. `--deterministic` defaults to true; `--no-deterministic` enables sampling.
`--command-device keyboard` or `joystick` enables supported task command control.

For SB3 playback, `--num-episodes` defaults to 10 and `--device` to `cpu`.
`--headless` hides the window, `--video` records evaluation, and
`--render-interval N` overrides the saved/configured render interval.
Interval 0 requires headless execution without video. Otherwise visible playback
and video ensure rendering is enabled. See [playback](../guides/playback.md) for recipes.

LeRobot playback has its own policy, feature-mapping, termination and rendering
options. Use `agxcave play lerobot --help`; do not assume SB3 options or saved-run
restoration apply to it. Async server and client options are listed by their
respective `--help` commands.

## Hydra configuration

SB3 training and playback support `--hydra-config`, or the paired
`--hydra-config-path` and `--hydra-config-name`. Repeat
`--hydra-override KEY=VALUE` to supply explicit values. Training also supports
`--hydra-multirun`; SB3 playback does not expose that flag.
See [Customize a task configuration](../guides/configuration.md) for examples,
and [playback precedence](playback_settings.md#configuration-precedence) for exact ordering.

## Forwarding AGX arguments

Arguments after `--` are forwarded to AGX by the main CLI. For example:

```bash
uv run agxcave play sb3 \
  agxcave/Lift-Cube-Franka-v0 \
  pretrained/agxcave/Lift-Cube-Franka-v0/sb3/final_model.zip \
  -- --captureVideo 1
```

Use `agxViewer --help` for AGX arguments. These arguments are separate from
AGXCave's own `--video` option and Hydra overrides.

[All reference](index.md)
