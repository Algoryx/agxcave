# Releases

0.1.9:
  - Added a Franka Panda cube-lift task, registered as `agxcave/Lift-Cube-Franka-v0`, with Panda asset configs, lift-task observations, rewards, terminations, and SB3/SafeRL PPO configs.
  - Added the `create-agxcave-project` CLI wizard for generating standalone AGXCave task projects, including package scaffolding, Gymnasium task registration, environment config templates, and optional SB3 PPO config.
  - Added a robotic arm tutorial that walks through project setup, scene/action/command/observation/reward/termination/curriculum config, training, and play.
  - Improved headless workflows:
    - `SimulationCfg.render_mode` was removed; use `SimulationCfg.render_interval = 0` to disable rendering and avoid creating a graphics context.
    - `agxcave train` and `agxcave random-agent` now support `--render-interval`.
    - Viewer and track visuals are skipped when no graphics context is available, and the init/close smoke test runs without rendering.
  - Added reusable MDP utilities for robotic-arm style tasks, including binary joint actions, pose command configuration, extra observations, and reset/event helpers.
  - Import `pygame` only when joystick/gamepad support is used
  - filter known NumPy 2.2.x warnings in pytest on macOS, and fix small CLI/doc typos.
  - Added generic code-agent instructions in `AGENTS.md` and `CLAUDE.md`.

0.1.8:
  - tasks now uses namespace `agxcave` instead of prefix "AgxCave-" to make it easier to find all agxcave tasks. This means:
    - **You have to rename your external tasks**:
    - All agxcave task id:s should be defined using `agxcave.agxtasks.registry.agxcave_task_id()`, see [__init__.py](agxcave/agxtasks/excavator/__init__.py) for examples, e.g.
      ```python
        import gymnasium as gym
        from agxcave.agxtasks.registry import agxcave_task_id
        gym.register(
          id=agxcave_task_id("Rock-Capturing", version=0),
          ...
      ```
    - You must use the namespace syntax when referring to tasks, See [Getting started](docs/getting_started.md) for info, e.g.
      ```bash
      uv run agxcave random-agent agxcave/Rock-Capturing-v0 --num_episodes 3
      ```
  - linting and formatting is now done with ruff, see [Developer Guidelines](docs/developer_guidelines.md) for info
  - Support for using uv - the much faster pip alternative. See [Getting started](docs/getting_started.md) for info.
