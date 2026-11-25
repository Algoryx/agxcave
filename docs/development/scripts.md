# Example scripts

Use the [CLI](../reference/cli.md) for common workflows. Repository scripts expose
additional workflows and must be run from the checkout with AGX sourced.

| Workflow | Entry point and instructions |
| --- | --- |
| List tasks | `uv run python scripts/list_tasks.py` |
| Generate the task catalogue | `uv run python scripts/generate_task_catalogue.py` (use `--screenshots` to capture missing task images or `--check` to detect stale output) |
| Teleoperation and video | [Teleoperation guide](../guides/teleoperation.md) |
| SB3 standalone training/playback | [SB3 guide](../guides/stable_baselines3.md#standalone-scripts) |
| Demonstrations and LeRobot training | [LeRobot guide](../guides/lerobot.md) |
| Safe RL | [Safe RL guide](../guides/safe_rl.md) |

Append `--help` to an entry point to inspect its options. Script flags can differ
from the main CLI. For scripts supporting AGX argument forwarding, place simulator
arguments after `--`; inspect `agxViewer --help` for those arguments.

[Development](../README.md#development)
