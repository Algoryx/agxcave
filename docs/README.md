# AGX Cave documentation

Start with [Getting started](guides/getting_started.md) to install AGX Cave and run
your first simulation. Then choose a workflow or task below.

## Guides

| Page | Description |
| --- | --- |
| [Getting started](guides/getting_started.md) | Installation and first simulation |
| [Use AGX Cave in your own project](guides/external_projects.md) | Add AGX Cave as a dependency |
| [Use the CLI](guides/cli.md) | Run common commands |
| [Reinforcement learning with Stable-Baselines3](guides/stable_baselines3.md) | Train a policy from rewards |
| [Imitation learning with LeRobot](guides/lerobot.md) | Collect demonstrations and train a policy |
| [Safe reinforcement learning](guides/safe_rl.md) | Train with safety constraints |
| [Policy playback](guides/playback.md) | Run an existing policy |
| [Teleoperation](guides/teleoperation.md) | Control a robot interactively |
| [Customize a task configuration](guides/configuration.md) | Override task settings |
| [Terrain configuration](guides/terrains.md) | Configure terrain sources |
| [Troubleshooting](guides/troubleshooting.md) | Diagnose errors |

## Tutorials

| Page | Description |
| --- | --- |
| [Robotic arm tutorial](tutorials/robotic_arm.md) | Build a task from project setup through training and playback |

## Tasks

| Page | Description |
| --- | --- |
| [Task catalogue](tasks/catalogue.md) | Bundled tasks, screenshots, configuration, and policy commands |
| [Unitree H1 locomotion](tasks/unitree_h1_locomotion.md) | Playback profile and interactive command controls |
| [Unitree H1 deformable-terrain locomotion](tasks/unitree_h1_locomotion_deformable_terrain.md) | Fine-tuning and playback on deformable terrain |

## Concepts

| Page | Description |
| --- | --- |
| [Architecture](concepts/architecture.md) | Environments, tasks, scenes, assets, managers, and lifecycle |
| [Configuration model](concepts/configuration.md) | Configuration classes and their runtime owners |

## Reference

| Page | Description |
| --- | --- |
| [Command-line interface](reference/cli.md) | Command syntax and supported options |
| [Python API entry points](reference/python_api.md) | Main configuration and runtime interfaces |
| [Playback profiles](reference/playback_settings.md) | Playback settings and behavior |
| [Episode reset](reference/reset.md) | Reset ordering and relaxation |
| [Resource teardown](reference/teardown.md) | Cleanup ownership and close behavior |
| [Task-space actions](reference/task_space_actions.md) | Cartesian action configuration and semantics |
| [Scene frames](reference/scene_frames.md) | Configured coordinate frames |
| [Observation history](reference/observation_history.md) | Observation stacking and history settings |
| [Teleoperation mappings](reference/teleoperation.md) | Input mappings and control contracts |

## Development

| Page | Description |
| --- | --- |
| [Contributing](../CONTRIBUTING.md) | Contribution workflow |
| [Developer guidelines](development/developer_guidelines.md) | Coding rules, tests, asset authoring, and AGX upgrades |
| [Documentation maintenance](development/developer_guidelines.md#documentation-maintenance) | Link checks and task catalogue generation |
| [Example scripts](development/scripts.md) | Repository workflows beyond the CLI |
| [Memory investigation](development/memory-report-2026-09-02.md) | Historical measurements from September 2026 |
| [Git LFS migration](development/migrate-to-lfs.md) | Migration and recovery procedures |
| [Decision log](../decision-log.md) | Architectural decisions |
| [Release procedure](../AGENTS.md#releases) | Prepare and finalize a release |
| [Release history](../releaselog.md) | Changes between versions |
