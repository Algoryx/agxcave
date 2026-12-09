# Run and evaluate a trained policy

Run these commands with AGX sourced and the package installed. Repository-relative
policy paths assume the AGX Cave checkout; see [external projects](external_projects.md#paths-outside-an-agx-cave-checkout)
for installed-package paths.

## Play an SB3 policy

```bash
uv run agxcave play sb3 \
  agxcave/Lift-Cube-Franka-v0 \
  pretrained/agxcave/Lift-Cube-Franka-v0/sb3/final_model.zip
```

For your own model, replace the task ID and model path with the matching task and
`final_model.zip` or intermediate checkpoint. Keep normalization statistics beside
the model. Add `--algorithm SAC` when loading a SAC policy; PPO is the default.
Playback restores saved configuration where available, then applies task playback
defaults and explicit overrides. See [playback profiles](../reference/playback_settings.md)
for exact ordering and checkpoint-state limitations.

## Viewer controls

- `e`: pause or resume stepping.
- `PageUp`: advance a single step while paused.
- `n`: reset the episode.

For command-controlled H1 playback, see the [H1 controls](../tasks/unitree_h1_locomotion.md).
Close the viewer to finish the session.

## Evaluate without a window

```bash
uv run agxcave play sb3 \
  agxcave/Lift-Cube-Franka-v0 \
  pretrained/agxcave/Lift-Cube-Franka-v0/sb3/final_model.zip \
  --headless --render-interval 0 --num-episodes 3
```

`--headless` alone keeps camera rendering available. Adding `--render-interval 0`
disables graphics and suits state-based policies. Camera policies require rendering.
For headless SB3 playback, real-time pacing is off by default; `--realtime 1`
enables it. `--realtime` sets the target simulation speed relative to wall-clock
time: use `0.5` for half speed or `0` to run as fast as possible.
Keyboard command control needs a visible window.

## Record a video

Add `--video` to an SB3 playback command. The CLI writes the video into the model
directory. `--headless --video` supports offscreen rendering; it enables rendering
if the saved interval was zero. Combining `--video` with explicit
`--render-interval 0` is rejected. Rendering availability still depends on your system.

## Change evaluation conditions

For a task with a configured command range, an explicit override can select a
narrower range. See the [H1 playback example](../tasks/unitree_h1_locomotion.md)
and [configuration guide](configuration.md). A playback profile selects evaluation
conditions; it does not recover an intermediate checkpoint's live curriculum state.

## Play a LeRobot policy

Install the `lerobot` extra, then use the matching task and trained policy directory:

```bash
uv run agxcave play lerobot agxcave/<task-id> <path>/pretrained_model
```

See the [LeRobot inference guide](lerobot.md#inference) for dataset/model
setup and asynchronous server/client playback. SB3's saved `env.yaml` restoration
is specific to SB3; do not assume the same behavior for LeRobot.

## Define playback defaults for your task

Override `play_mode()` on the environment config to choose evaluation defaults.
Modify the loaded fields in place, call `super().play_mode()`, and preserve fields
that should retain saved training settings. The method runs before environment
construction; it cannot inspect live manager state.
See [Implementing a task profile](../reference/playback_settings.md#implementing-a-task-profile)
for the example and complete contract.

[All documentation](../README.md)
