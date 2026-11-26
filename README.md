![AGXCave overview](docs/figs/tasks_overview_landscape.svg)
<!-- ![AGXCave overview](docs/figs/agxcave_architecture.svg) -->
---

# AGXCave

Robot learning built on [AGX Dynamics](https://www.algoryx.se/technology/), for training physical AI with high-fidelity simulation.

AGXCave is designed for complex machines interacting with terrain, materials, and
objects—from excavators and forestry machines to planetary rovers, manipulators,
and legged robots.

Define physical systems in [OpenPLX](https://openplx.org/), configure learning tasks
in Python, and train and evaluate policies through reinforcement and imitation
learning workflows. The configuration model follows patterns familiar to Isaac Lab
users.

[Getting started](docs/guides/getting_started.md) · [Documentation](docs/README.md) ·
[Create a task](docs/tutorials/robotic_arm.md) · [Examples](docs/tasks/catalogue.md)


## Capabilities

- **Physics:** Model closed-loop mechanisms, frictional contact with stick-slip
  behavior, and deformable terrain using AGX Dynamics.
- **Environments:** Reusable OpenPLX assets and configurable scenes, actions,
  observations, and rewards.
- **Sensors:** Cameras, lidar, IMUs, contact sensors, and terrain height scanners.
- **Learning:** Reinforcement learning with
  [Stable-Baselines3 (SB3)](https://stable-baselines3.readthedocs.io/) and imitation
  learning with [LeRobot](https://github.com/huggingface/lerobot).
- **Tools:** Teleoperation, policy playback, and video recording.


## How it works

The diagram below shows how assets, task configuration, and learning workflows fit
together in AGXCave.

![AGXCave architecture](docs/figs/agxcave_architecture.svg)

## Requirements

AGXCave requires a compatible, licensed AGX Dynamics installation. See [Getting started](docs/guides/getting_started.md) for installation
and a first run, or [Use AGXCave in your own project](docs/guides/external_projects.md)
to add it as a dependency. Setup workarounds are documented under
[troubleshooting](docs/guides/troubleshooting.md).

## AGX compatibility

AGXCave Version | Recommended AGX Versions
----------------|-------------------------
0.1.26 - 0.1.27 | 2.42.3.1

<details>
<summary>Previous versions</summary>

AGXCave Version | Recommended AGX Versions
----------------|-------------------------
0.1.23 - 0.1.25 | 2.42.3.0
0.1.18 - 0.1.22 | 2.42.2.0
0.1.16 - 0.1.17 | 2.42.1.1
0.1.13 - 0.1.15 | 2.42.1.0
0.1.11 - 0.1.12 | 2.42.0.2
0.1.2 - 0.1.10  | 2.41.3.2

</details>

<br> 

> **Note**: AGXCave 0.1.20+ does not support the AGX Ubuntu 22.04 installer due to incompatible Python 3.10 bindings.

## Contributing and support

See [Contributing](CONTRIBUTING.md) for the contribution process. Use repository
issues for bug reports and feature requests. Changes between releases are listed
in the [release history](releaselog.md).

## License

AGXCave is distributed under the [BSD-3-Clause license](LICENSE).
AGX Dynamics requires a separate license. Third-party notices are listed in [NOTICE](NOTICE).
