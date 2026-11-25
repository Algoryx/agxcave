# AGXCave documentation

AGXCave combines AGX Dynamics and OpenPLX with configurable robot-learning tasks.
Start with a working simulation, then choose a learning workflow or build a task.

## Start here

- [Getting started](guides/getting_started.md): install AGXCave and run your first simulation.
- [Use AGXCave in your own project](guides/external_projects.md): add it as a dependency.
- [Robotic arm tutorial](tutorials/robotic_arm.md): build a complete task step by step.
- [Task catalogue](tasks/catalogue.md): choose an environment and find its requirements.

## Documentation sections

| Section | What you will find |
| --- | --- |
| [Guides](guides/index.md) | Procedures for training, playback, teleoperation, and configuration |
| [Tutorials](tutorials/index.md) | Guided projects with a defined starting point and outcome |
| [Tasks](tasks/index.md) | Task descriptions, requirements, and runnable examples |
| [Concepts](concepts/index.md) | Architecture and the configuration model |
| [Reference](reference/index.md) | CLI syntax, configuration contracts, and exact runtime behavior |
| [Development](development/index.md) | Contribution rules, tests, asset authoring, and maintenance |

## Choose a workflow

- **Learn from rewards:** [Reinforcement learning with Stable-Baselines3](guides/stable_baselines3.md).
- **Learn from demonstrations:** [Imitation learning with LeRobot](guides/lerobot_ecosystem.md).
- **Run an existing policy:** [Policy playback](guides/playback.md).
- **Change the framework:** read [Architecture](concepts/architecture.md), the relevant
  [reference](reference/index.md), and the [developer guidelines](development/developer_guidelines.md).

See [troubleshooting](guides/troubleshooting.md) for setup problems and the
[release history](../releaselog.md) for changes between versions.

```{toctree}
:hidden:
:maxdepth: 2

guides/index
tutorials/index
tasks/index
concepts/index
reference/index
development/index
```
