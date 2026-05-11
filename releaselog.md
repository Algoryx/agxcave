# Releases

0.1.8-SNAPSHOT:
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
